"""记忆模块本身的正确性：product-key top-k 精确、重打分、梯度路径、零记忆等价。"""

import pytest
import torch

from slm.memory import MODES, ConstBias, ProductKeyMemory, routing_stats, shift_right


def make(mode, d=32, n_sub=12, d_q=16, topk=5, seed=0):
    torch.manual_seed(seed)
    return ProductKeyMemory(d, mode, n_sub=n_sub, d_q=d_q, topk=topk)


def brute_scores(mem, h):
    """直接给全部 N = n_sub² 条打分：(B,T,N)。"""
    s1, s2 = mem.half_scores(h.float())
    return (s1.unsqueeze(-1) + s2.unsqueeze(-2)).flatten(-2)


def test_product_topk_is_exact():
    mem = make("oracle")
    h = torch.randn(3, 9, 32)
    s1, s2 = mem.half_scores(h)
    best, ii, jj = mem.topk_product(s1, s2)
    full = brute_scores(mem, h)
    ref_val, ref_idx = full.topk(mem.topk, dim=-1)
    torch.testing.assert_close(best, ref_val)
    assert torch.equal((ii * mem.n_sub + jj).sort(-1).values, ref_idx.sort(-1).values)


@pytest.mark.parametrize("mode", MODES)
def test_weights_match_definition(mode):
    """四种模式的 softmax logits 与暴力打分逐一核对。"""
    mem = make(mode)
    mem.record = True
    h = torch.randn(2, 7, 32)
    mem(h)
    idx, w = mem.last["idx"], mem.last["weights"]
    full = brute_scores(mem, h)                  # 第 t 行 = q_t 的打分
    prev = shift_right(full)                     # 第 t 行 = q_{t-1} 的打分
    src = full if mode == "oracle" else prev
    ref_idx = src.topk(mem.topk, dim=-1).indices
    assert torch.equal(idx[:, 1:].sort(-1).values, ref_idx[:, 1:].sort(-1).values)
    logits = {
        "oracle": full.gather(-1, idx),
        "shift_strict": prev.gather(-1, idx),
        "shift_rescore": full.gather(-1, idx),
        "shift_rescore_sum": full.gather(-1, idx) + prev.gather(-1, idx),
    }[mode]
    torch.testing.assert_close(w[:, 1:], logits.softmax(-1)[:, 1:])


@pytest.mark.parametrize("mode", MODES)
def test_memory_read_matches_gather(mode):
    mem = make(mode)
    mem.record = True
    h = torch.randn(2, 6, 32)
    mem(h)
    idx, w, m = mem.last["idx"], mem.last["weights"], mem.last["m"]
    ref = (mem.values[idx] * w.unsqueeze(-1)).sum(-2)
    if mode != "oracle":
        ref[:, 0] = 0
    torch.testing.assert_close(m, ref)


@pytest.mark.parametrize("mode", MODES)
def test_gradients_reach_query_keys_values(mode):
    mem = make(mode)
    h = torch.randn(2, 8, 32)
    out = mem(h)
    (out.pow(2).sum()).backward()
    for name in ("keys", "values", "log_temp", "gate_norm_h.weight", "gate_norm_m.weight"):
        g = dict(mem.named_parameters())[name].grad
        assert g is not None and g.abs().sum() > 0, name
    assert mem.w_q.weight.grad is None   # W_q 默认冻结


def test_shift_rescore_gets_no_prev_gradient_but_sum_does():
    """shift_rescore 里 W_q 的梯度只来自 q_t（索引不可导）；shift_rescore_sum 还会经过 q_{t-1}。
    做法：只对最后一个位置的输出求梯度，看 h_{T-2}（只通过 q_{T-2} 起作用）有没有梯度。"""
    h = torch.randn(1, 5, 32)
    grads = {}
    for mode in ("shift_strict", "shift_rescore", "shift_rescore_sum"):
        mem = make(mode)
        hh = h.clone().requires_grad_(True)
        out = mem(hh)
        out[:, -1].sum().backward()   # 只看最后一个位置的输出
        grads[mode] = hh.grad[0]
    # strict：最后一个位置的记忆只取决于 h_{T-2}（q）和 h_{T-1}（门控、残差）
    assert grads["shift_strict"][-2].abs().sum() > 0
    # rescore：权重用 q_{T-1}；h_{T-2} 只负责选索引，不可导 ⇒ 梯度为 0
    assert grads["shift_rescore"][-2].abs().sum() == 0
    # rescore_sum：logits 里有 q_{t-1} 的打分项 ⇒ h_{T-2} 有梯度
    assert grads["shift_rescore_sum"][-2].abs().sum() > 0


def test_zero_values_is_identity():
    for mode in MODES:
        mem = make(mode)
        with torch.no_grad():
            mem.values.zero_()
        h = torch.randn(2, 6, 32)
        assert torch.equal(mem(h), h)


def test_query_is_standardized_and_norm_weight_frozen():
    """q = W_q · ((RMSNorm(h) − μ)/σ)；查询路径的 RMSNorm 权重不可训练（μ、σ 是对无权重的 RMSNorm 算的）。"""
    mem = make("oracle")
    assert not mem.query_norm.weight.requires_grad
    assert "query_norm.weight" not in {n for n, p in mem.named_parameters() if p.requires_grad}
    with torch.no_grad():
        mem.q_mu.normal_()
        mem.q_sigma.uniform_(0.5, 2.0)
    h = torch.randn(2, 5, 32)
    x = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
    q = mem.w_q((x - mem.q_mu) / mem.q_sigma)
    s1, s2 = mem.half_scores(h)
    tau = mem.log_temp.exp()
    cos = lambda a, k: torch.nn.functional.cosine_similarity(a.unsqueeze(-2), k, dim=-1)
    torch.testing.assert_close(s1, tau * cos(q[..., :8], mem.keys[0]))
    torch.testing.assert_close(s2, tau * cos(q[..., 8:], mem.keys[1]))
    assert set(dict(mem.named_buffers())) >= {"q_mu", "q_sigma"}


@pytest.mark.parametrize("mode", MODES)
def test_adjacent_overlap_definition(mode):
    """overlap = |topk(q_{t-1}) ∩ topk(q_t)| / k，与模式无关（oracle 和 shift 模型里定义相同）。"""
    mem = make(mode)
    mem.record = True
    h = torch.randn(2, 7, 32)
    mem(h)
    full = brute_scores(mem, h)
    now = full.topk(mem.topk, -1).indices
    prev = shift_right(full).topk(mem.topk, -1).indices
    ref = (prev.unsqueeze(-1) == now.unsqueeze(-2)).any(-1).float().mean(-1)
    torch.testing.assert_close(mem.last["overlap"][:, 1:], ref[:, 1:])


def test_usage_tracking_and_routing_stats():
    for mode in ("oracle", "shift_strict"):
        mem = make(mode)
        mem.track_usage = True
        mem(torch.randn(3, 9, 32))
        expected = 3 * (9 if mode == "oracle" else 8) * mem.topk   # shift 组不计位置 0
        assert mem.usage.sum().item() == expected
    u = torch.zeros(1000)
    u[:10] = 9.0          # 前 1% = 10 个条目，各读 9 次
    u[10:20] = 1.0
    r = routing_stats(u)
    assert abs(r["coverage"] - 0.02) < 1e-9 and abs(r["top1pct_share"] - 0.9) < 1e-9 and r["reads"] == 100
    flat = routing_stats(torch.ones(1000))
    assert abs(flat["entropy"] - 1.0) < 1e-9 and abs(flat["top1pct_share"] - 0.01) < 1e-9


def test_cosine_scores_ignore_key_norm_and_topk_ignores_temperature():
    """余弦打分：子键模长变大不再占便宜；温度只改 softmax 锐度，不改 top-k。"""
    mem = make("oracle")
    mem.record = True
    h = torch.randn(2, 6, 32)
    mem(h)
    idx, w = mem.last["idx"].clone(), mem.last["weights"].clone()
    with torch.no_grad():
        mem.keys[0, :3] *= 50.0          # 少数子键模长暴涨
        mem.log_temp += 1.0              # 温度变大
    mem(h)
    assert torch.equal(mem.last["idx"], idx)
    assert not torch.allclose(mem.last["weights"], w)   # 温度确实改变了权重锐度
    s1, _ = mem.half_scores(h)
    assert s1.abs().max() <= mem.log_temp.exp() + 1e-5


def test_wq_frozen_by_default_and_trainable_set():
    mem = make("shift_rescore")
    trainable = {n for n, p in mem.named_parameters() if p.requires_grad}
    assert trainable == {"keys", "values", "log_temp", "gate_norm_h.weight", "gate_norm_m.weight"}
    torch.manual_seed(0)
    learn = ProductKeyMemory(32, "oracle", n_sub=12, d_q=16, topk=5, learn_wq=True)
    assert learn.w_q.weight.requires_grad


@pytest.mark.parametrize("mode", MODES)
def test_balance_loss_matches_definition_and_leaves_forward_unchanged(mode):
    """负载均衡辅助损失：每一半 n_sub·Σ f_i·P_i 再平均；f 是真正读取的条目用到的子键比例，P 是做选择的打分的 softmax。
    shift 组：位置 t 的读取由位置 t-1 的打分选出，位置 0 不计。打开它不改变前向输出；评测模式下不算。"""
    mem = make(mode)
    mem.record = True
    h = torch.randn(2, 7, 32)
    out0 = mem(h)
    assert mem.aux_loss is None
    mem.balance = True
    out1 = mem(h)
    assert torch.equal(out0, out1)
    n = mem.n_sub
    ii, jj = mem.last["idx"] // n, mem.last["idx"] % n
    s1, s2 = mem.half_scores(h)
    ref = 0.0
    for s, sel in ((s1, ii), (s2, jj)):
        if mode != "oracle":
            s, sel = s[:, :-1], sel[:, 1:]
        p = s.softmax(-1).reshape(-1, n).mean(0)
        f = torch.bincount(sel.reshape(-1), minlength=n).float() / sel.numel()
        ref = ref + n * (f * p).sum()
    torch.testing.assert_close(mem.aux_loss, ref / 2)
    mem.eval()
    mem(h)
    assert mem.aux_loss is None


@pytest.mark.parametrize("mode", MODES)
def test_balance_loss_gradient_only_moves_subkeys(mode):
    """辅助损失只推子键（W_q 冻结时）；不推 τ、value、门控。"""
    mem = make(mode)
    mem.balance = True
    mem(torch.randn(2, 7, 32))
    mem.aux_loss.backward()
    assert mem.keys.grad is not None and mem.keys.grad.abs().sum() > 0
    for p in (mem.log_temp, mem.values, mem.w_q.weight, mem.gate_norm_h.weight, mem.gate_norm_m.weight):
        assert p.grad is None


def test_balance_loss_spreads_collapsed_routing():
    """查询有一个公共方向时读取集中在少数子键；只最小化辅助损失（动子键），读取应明显分散开。"""
    torch.manual_seed(0)
    mem = ProductKeyMemory(32, "oracle", n_sub=16, d_q=16, topk=4)
    mem.balance = True
    h = torch.randn(8, 32, 32) + 2.0 * torch.randn(32)

    def top_share():
        with torch.no_grad():
            mem.usage.zero_()
            mem.track_usage = True
            mem(h)
            mem.track_usage = False
        return routing_stats(mem.usage)["top1pct_share"], routing_stats(mem.usage)["entropy"]

    share0, ent0 = top_share()
    opt = torch.optim.Adam([mem.keys], lr=0.02)
    for _ in range(200):
        mem(h)
        opt.zero_grad()
        mem.aux_loss.backward()
        opt.step()
    share1, ent1 = top_share()
    assert share1 < 0.6 * share0 and ent1 > ent0 + 0.05, (share0, ent0, share1, ent1)


def test_const_bias_definition_params_and_no_cross_position():
    """const_bias：out_t = h_t + α_t·v，α_t 只看 h_t；参数只有 v 和门控的两个 RMSNorm 权重（3·d）。"""
    torch.manual_seed(0)
    d = 32
    c = ConstBias(d)
    assert sum(p.numel() for p in c.parameters() if p.requires_grad) == 3 * d
    h = torch.randn(2, 9, d)
    out = c(h)
    rms = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    alpha = torch.sigmoid((rms(h) * rms(c.value.expand_as(h))).sum(-1, keepdim=True) / d ** 0.5)
    torch.testing.assert_close(out, h + alpha * c.value)
    h2 = h.clone()
    h2[:, 4] = torch.randn(2, d)
    out2 = c(h2)
    mask = torch.ones(9, dtype=torch.bool)
    mask[4] = False
    assert torch.equal(out[:, mask], out2[:, mask])     # 改 h_4 只影响位置 4
    out.sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in c.parameters())


@pytest.mark.parametrize("mode", MODES)
def test_channel_gate_init_params_and_gradients(mode):
    """channel 门控：α = σ(W_g·RMSNorm(h)+b) 逐通道、不看 m；初始化时 α ≡ 0.5；
    W_q / 子键 / value 的初始化与 scalar 相同（新参数不消耗随机数）；梯度到达 W_g、b，RMSNorm 权重固定。"""
    d = 32
    sc, ch = make(mode, d=d), None
    torch.manual_seed(0)
    ch = ProductKeyMemory(d, mode, n_sub=12, d_q=16, topk=5, gate="channel")
    for name in ("w_q.weight", "keys", "values", "log_temp"):
        assert torch.equal(dict(sc.named_parameters())[name], dict(ch.named_parameters())[name]), name
    n_sc = sum(p.numel() for p in sc.parameters() if p.requires_grad)
    n_ch = sum(p.numel() for p in ch.parameters() if p.requires_grad)
    assert n_ch == n_sc - 2 * d + d * d + d        # 去掉两个 RMSNorm 权重，加 W_g 和 b
    assert not ch.gate_norm_h.weight.requires_grad and not hasattr(ch, "gate_norm_m")
    h = torch.randn(2, 7, d)
    ch.record = True
    out = ch(h)
    torch.testing.assert_close(out, h + 0.5 * ch.last["m"])
    with torch.no_grad():
        ch.gate_w.normal_()
        ch.gate_b.normal_()
    out = ch(h)
    rms = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
    alpha = torch.sigmoid(rms @ ch.gate_w.t() + ch.gate_b)
    torch.testing.assert_close(out, h + alpha * ch.last["m"])
    out.sum().backward()
    assert ch.gate_w.grad.abs().sum() > 0 and ch.gate_b.grad.abs().sum() > 0


def test_const_bias_channel_gate():
    torch.manual_seed(0)
    d = 16
    c = ConstBias(d, gate="channel")
    assert sum(p.numel() for p in c.parameters() if p.requires_grad) == d * d + 2 * d
    h = torch.randn(1, 5, d)
    torch.testing.assert_close(c(h), h + 0.5 * c.value)
