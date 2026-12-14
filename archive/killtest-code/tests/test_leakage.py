"""防泄漏测试：改动 x_t（或第 ℓ 层的 h_t）后，两个 Shifted 组在位置 t 选出的 top-k 索引必须完全不变，
严格版取回的记忆向量也必须不变；Oracle 的索引必须会变（作为正确性对照）。

三个层级：
  1. 记忆模块层：直接只改 h_t。
  2. 随机初始化的小 Qwen3（按 config 构造，不用下载）：改 token x_t。
  3. 真实 Qwen3-0.6B-Base（本地有缓存时，CPU fp32）：改 token x_t。
每层还检查：所有模式在 t 之前的位置都不变（因果性）；Shifted 在位置 t+1 的索引必须会变
（否则 "shift" 可能是个不用过去信息的常数查询，测试会平凡通过）。
"""

import pytest
import torch

from slm.memory import MODES, ProductKeyMemory
from slm.model import QWEN, QWEN_REVISION, MemoryLM, load_qwen, register_attention

SHIFTED = [m for m in MODES if m != "oracle"]


def check(mode, a, b, t):
    """a、b 是两次前向（batch 1）后的 mem.last。"""
    ia, ib = a["idx"][0], b["idx"][0]
    assert torch.equal(ia[:t], ib[:t]), f"{mode}: indices at positions < t changed (causality broken)"
    assert torch.equal(a["m"][0, :t], b["m"][0, :t]), f"{mode}: memory at positions < t changed"
    if mode == "oracle":
        assert not torch.equal(ia[t], ib[t]), "oracle: changing x_t did not change position t's indices (control failed)"
    else:
        assert torch.equal(ia[t], ib[t]), f"{mode}: changing x_t changed position t's top-k indices (leak)"
        assert not torch.equal(ia[t + 1], ib[t + 1]), f"{mode}: position t+1's indices did not change (shift is a no-op)"
    if mode == "shift_strict":
        assert torch.equal(a["m"][0, t], b["m"][0, t]), "shift_strict: changing x_t changed position t's memory vector (leak)"
        assert torch.equal(a["weights"][0, t], b["weights"][0, t])
    if mode in ("shift_rescore", "shift_rescore_sum"):
        # 重打分用 q_t，权重应该会变：确认重打分真的用了当前位置。
        assert not torch.equal(a["weights"][0, t], b["weights"][0, t])


def nontrivial_stats(mem):
    """给查询标准化一组非平凡的 μ、σ，确保测试走过标准化那条路径。"""
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        mem.q_mu.copy_(torch.randn(mem.d_model, generator=g) * 0.5)
        mem.q_sigma.copy_(torch.rand(mem.d_model, generator=g) + 0.2)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("t", [1, 4, 10])
@pytest.mark.parametrize("balance", [False, True])
@pytest.mark.parametrize("gate", ["scalar", "channel"])
def test_hidden_level(mode, t, balance, gate):
    """balance=True：训练模式下顺带算负载均衡辅助损失（和训练时完全一样的前向路径）。"""
    torch.manual_seed(0)
    mem = ProductKeyMemory(64, mode, n_sub=16, d_q=32, topk=6, gate=gate)
    if gate == "channel":   # 非零的门控参数，确保门控路径真的参与
        with torch.no_grad():
            mem.gate_w.normal_()
            mem.gate_b.normal_()
    nontrivial_stats(mem)
    mem.record = True
    mem.balance = balance
    h = torch.randn(1, 16, 64)
    h2 = h.clone()
    h2[0, t] = torch.randn(64)
    mem(h)
    a = mem.last
    mem(h2)
    check(mode, a, mem.last, t)


def tiny_qwen(attn="causal_sdpa"):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    register_attention()
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
                      tie_word_embeddings=True)
    model = Qwen3ForCausalLM(cfg).float()
    model.set_attn_implementation(attn)
    return model


def test_causal_sdpa_matches_eager():
    x = torch.randint(0, 97, (3, 21))
    with torch.no_grad():
        a = tiny_qwen("causal_sdpa")(x).logits
        b = tiny_qwen("eager")(x).logits
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def run_pair(model, x, x2):
    with torch.no_grad():
        model.memory.record = True
        model.token_nll(x)
        a = model.memory.last
        model.token_nll(x2)
        return a, model.memory.last


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("t", [2, 7, 13])
@pytest.mark.parametrize("gate", ["scalar", "channel"])
def test_token_level_tiny_qwen(mode, t, gate):
    model = MemoryLM(tiny_qwen(), mode, layer=2, n_sub=16, d_q=32, topk=6, gate=gate)
    g = torch.Generator().manual_seed(1)
    model.calibrate([torch.randint(0, 97, (4, 20), generator=g)])   # 与正式流程相同：先校准再用
    assert not torch.equal(model.memory.q_mu, torch.zeros_like(model.memory.q_mu))
    x = torch.randint(0, 97, (1, 20), generator=g)
    x2 = x.clone()
    x2[0, t] = (x[0, t] + 31) % 97
    a, b = run_pair(model, x, x2)
    check(mode, a, b, t)


def test_injection_and_lora_start_as_base():
    base = tiny_qwen()
    x = torch.randint(0, 97, (2, 12))
    with torch.no_grad():
        ref = MemoryLM(tiny_qwen(), "frozen").token_nll(x)
        for mode in MODES:
            m = MemoryLM(tiny_qwen(), mode, layer=2, n_sub=8, d_q=16, topk=4)
            m.memory.values.zero_()
            assert torch.equal(m.token_nll(x), ref), mode
        c = MemoryLM(tiny_qwen(), "const_bias", layer=2)
        c.const.value.zero_()
        assert torch.equal(c.token_nll(x), ref), "const_bias"
        c.const.value.normal_()
        assert not torch.equal(c.token_nll(x), ref), "const_bias 注入没生效"
        lora = MemoryLM(base, "lora", lora_r=4, lora_alpha=8)
        torch.testing.assert_close(lora.token_nll(x), ref)


def test_chunked_loss_matches_full():
    model = MemoryLM(tiny_qwen(), "oracle", layer=1, n_sub=8, d_q=16, topk=4)
    x = torch.randint(0, 97, (2, 15))
    full = torch.nn.functional.cross_entropy(model.base(x).logits[:, :-1].reshape(-1, 97), x[:, 1:].reshape(-1),
                                             reduction="none").view(2, 14)
    torch.testing.assert_close(model.token_nll(x, chunk=5), full)
    # In training (with grad), the checkpointed chunked loss should equal the no-grad version.
    loss = model.token_nll(x, chunk=5)
    torch.testing.assert_close(loss.detach(), full.detach())
    loss.mean().backward()
    assert model.memory.keys.grad.abs().sum() > 0


def cached_qwen():
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    path = try_to_load_from_cache(QWEN, "model.safetensors", revision=QWEN_REVISION)
    return isinstance(path, str)


@pytest.mark.skipif(not cached_qwen(), reason="本地 HF 缓存里没有 Qwen3-0.6B-Base")
def test_token_level_real_qwen():
    """真实 Qwen3-0.6B-Base，记忆插在第 14 层（与正式实验相同），CPU fp32，相等比较是精确的。"""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REVISION)
    base = load_qwen(dtype=torch.float32, device="cpu")   # 与正式实验相同的注意力实现
    text = ("Metformin reduces hepatic gluconeogenesis and improves insulin sensitivity in patients "
            "with type 2 diabetes mellitus, according to a randomized controlled trial.")
    x = torch.tensor([tok(text)["input_ids"]])
    from transformers import AutoModelForCausalLM

    ref = AutoModelForCausalLM.from_pretrained(QWEN, revision=QWEN_REVISION, dtype=torch.float32,
                                               attn_implementation="eager")
    with torch.no_grad():   # 自定义注意力在真实模型上必须与 HF eager 一致
        torch.testing.assert_close(base(x).logits, ref(x).logits, rtol=1e-4, atol=1e-4)
    del ref
    t = 9
    x2 = x.clone()
    x2[0, t] = tok(" kidney")["input_ids"][0]
    assert x2[0, t] != x[0, t]
    calib = torch.randint(0, 150000, (2, 48), generator=torch.Generator().manual_seed(3))
    for mode in MODES:
        torch.manual_seed(0)
        model = MemoryLM(base, mode, layer=14, n_sub=64, d_q=512, topk=32)
        model.calibrate([calib])
        a, b = run_pair(model, x, x2)
        model.hook.remove()   # 换下一个模式前先拿掉这一轮的 hook
        check(mode, a, b, t)


def test_calibration_standardizes_layer_input():
    """calibrate 算出的 μ、σ 让校准数据上 (RMSNorm(h) − μ)/σ 逐维均值≈0、标准差≈1；h 取的是注入前的第 ℓ 层输入。"""
    model = MemoryLM(tiny_qwen(), "oracle", layer=2, n_sub=8, d_q=16, topk=4)
    x = torch.randint(0, 97, (6, 30), generator=torch.Generator().manual_seed(2))
    n = model.calibrate([x[:3], x[3:]])
    assert n == 6 * 30
    cap = {}
    def grab(module, args, kwargs):
        cap["h"] = args[0] if args else kwargs["hidden_states"]
    handle = model.base.model.layers[2].register_forward_pre_hook(grab, with_kwargs=True, prepend=True)
    with torch.no_grad():
        model.hidden(x)
        z = model.memory.standardize(cap["h"]).reshape(-1, 64)
    handle.remove()
    torch.testing.assert_close(z.mean(0), torch.zeros(64), atol=1e-4, rtol=0)
    torch.testing.assert_close(z.std(0, unbiased=False), torch.ones(64), atol=1e-3, rtol=0)
    # 校准之后注入照常工作（hook 被正确装回）
    model.memory.values.data.normal_()
    with torch.no_grad():
        assert not torch.equal(model.token_nll(x), MemoryLM(tiny_qwen(), "frozen").token_nll(x))


def test_all_memory_arms_share_init():
    """同一个 seed ⇒ 所有记忆组的 W_q（冻结）和初始子键 / value 完全相同，不管构造前随机数状态如何。"""
    mems = []
    for i, mode in enumerate(MODES):
        base = tiny_qwen()
        torch.manual_seed(100 + i)      # 打乱构造前的随机数状态
        torch.randn(i + 1)
        mems.append(MemoryLM(base, mode, layer=2, n_sub=8, d_q=16, topk=4, seed=42).memory)
    for m in mems[1:]:
        for name in ("w_q.weight", "keys", "values"):
            assert torch.equal(dict(m.named_parameters())[name], dict(mems[0].named_parameters())[name]), name
