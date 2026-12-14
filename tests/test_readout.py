"""注意力 + 零值 sink 读出（readout="attn_sink"，见 slm/memory.py attn_sink_read）与不加门（use_gate=False）。"""

import pytest
import torch

from slm.memory import MODES, ProductKeyMemory
from slm.sparse_optim import RowwiseAdagrad

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def make(mode, **kw):
    torch.manual_seed(0)
    return ProductKeyMemory(32, mode, n_sub=12, d_q=16, topk=5, attn_heads=4, attn_kv_heads=2, attn_dim=8, **kw)


@pytest.mark.parametrize("mode", MODES)
def test_init_equals_softmax_readout_scaled_by_sink(mode):
    """W_qa 零初始化 ⇒ 注意力项为 0：各条目权重 = softmax(选择打分) × (1 − sink 占比)，sink 初值 0 时
    sink 占比 = 1 / (1 + Σ exp(s_j − max s))。其他参数（W_q、子键、value）与 softmax 读出完全相同。"""
    soft, att = make(mode), make(mode, readout="attn_sink")
    for name in ("w_q.weight", "keys", "values", "log_temp"):
        assert torch.equal(dict(soft.named_parameters())[name], dict(att.named_parameters())[name])
    soft.record = att.record = True
    h = torch.randn(2, 9, 32)
    soft(h), att(h)
    torch.testing.assert_close(att.last["idx"], soft.last["idx"])
    w_soft = soft.last["weights"]
    # 由 softmax 权重反推 Σ exp(s_j − max s) = 1 / max_j w_j
    sink = 1 / (1 + 1 / w_soft.max(-1, keepdim=True).values)
    torch.testing.assert_close(att.last["weights"], w_soft * (1 - sink), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(att.last["m"], soft.last["m"] * (1 - sink), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_gate", [True, False])
@pytest.mark.parametrize("value_dtype", [torch.float32, torch.bfloat16])
def test_gradients_and_sparse_training_step(device, use_gate, value_dtype):
    """全部参数拿到梯度（W_ka 在 W_qa=0 时梯度为 0，走一步之后才有）；value 是稀疏梯度，RowwiseAdagrad 只动被读到的行。"""
    mem = make("shift_strict", readout="attn_sink", use_gate=use_gate, sparse_values=True,
               value_dtype=value_dtype).to(device)
    mem.record = True
    v0 = mem.values.detach().clone()
    dense = [p for n, p in mem.named_parameters() if n != "values" and p.requires_grad]
    opts = [torch.optim.SGD(dense, lr=0.5), RowwiseAdagrad([mem.values], lr=0.05)]
    for _ in range(2):
        for o in opts:
            o.zero_grad()
        mem(torch.randn(2, 9, 32, device=device)).pow(2).sum().backward()
        assert mem.values.grad.is_sparse
        for o in opts:
            o.step()
    grads = {n: p.grad for n, p in mem.named_parameters() if p.requires_grad and n != "values"}
    for name in ("w_qa", "w_ka", "sink_logit", "w_q.weight", "keys", "log_temp"):
        assert grads[name] is not None and grads[name].abs().sum() > 0, name
    if use_gate:
        assert grads["gate_w"].abs().sum() > 0
    else:
        assert not hasattr(mem, "gate_w")
    changed = (mem.values.detach() != v0).any(1).nonzero().flatten().tolist()
    assert len(changed) > 0


@pytest.mark.parametrize("use_gate", [True, False])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("t", [1, 5])
def test_no_leakage_attn_sink(mode, t, use_gate):
    """改 h_t 不能影响位置 < t 的输出；shift 组位置 t 取哪些行只由 q_{t-1} 决定（h_t 只在取回之后参与加权）。"""
    mem = make(mode, readout="attn_sink", use_gate=use_gate, sparse_values=True, value_dtype=torch.bfloat16)
    with torch.no_grad():
        mem.w_qa.normal_()
        mem.sink_logit.normal_()
        if use_gate:
            mem.gate_w.normal_()
            mem.gate_b.normal_()
    mem.record = True
    h = torch.randn(1, 12, 32)
    h2 = h.clone()
    h2[0, t] = torch.randn(32)
    out, idx = mem(h), mem.last["idx"].clone()
    out2, idx2 = mem(h2), mem.last["idx"].clone()
    assert torch.equal(out[0, :t], out2[0, :t])
    if mode != "oracle":
        assert torch.equal(idx[0, t], idx2[0, t])
        assert not torch.equal(out[0, t], out2[0, t])   # h_t 确实参与了位置 t 的读出 / 残差


def test_no_gate_is_plain_residual():
    mem = make("shift_strict", readout="attn_sink", use_gate=False)
    mem.record = True
    h = torch.randn(2, 9, 32)
    out = mem(h)
    torch.testing.assert_close(out, h + mem.last["m"])
