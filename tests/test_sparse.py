"""value 表的稀疏更新与 bf16 存储：前向/梯度与稠密版一致；RowwiseAdagrad 只动被读到的行且符合公式；随机舍入无偏。"""

import pytest
import torch

from slm.memory import MODES, ProductKeyMemory
from slm.sparse_optim import MultiOptimizer, RowwiseAdagrad, stochastic_round_bf16


def make(mode, **kw):
    torch.manual_seed(0)
    return ProductKeyMemory(32, mode, n_sub=12, d_q=16, topk=5, **kw)


@pytest.mark.parametrize("mode", MODES)
def test_sparse_forward_and_grad_match_dense(mode):
    dense, sparse = make(mode), make(mode, sparse_values=True)
    h = torch.randn(2, 9, 32)
    out_d, out_s = dense(h), sparse(h)
    torch.testing.assert_close(out_d, out_s)
    out_d.pow(2).sum().backward()
    out_s.pow(2).sum().backward()
    assert sparse.values.grad.is_sparse
    torch.testing.assert_close(sparse.values.grad.to_dense(), dense.values.grad)
    for name in ("w_q.weight", "keys", "log_temp", "gate_w", "gate_b"):
        torch.testing.assert_close(dict(sparse.named_parameters())[name].grad,
                                   dict(dense.named_parameters())[name].grad)


def test_bf16_values_init_and_validation():
    fp = make("oracle", sparse_values=True)
    bf = make("oracle", sparse_values=True, value_dtype=torch.bfloat16)
    assert bf.values.dtype == torch.bfloat16
    torch.testing.assert_close(bf.values.float(), fp.values.to(torch.bfloat16).float())
    for name in ("w_q.weight", "keys"):   # 其他参数的初始化不受影响
        assert torch.equal(dict(bf.named_parameters())[name], dict(fp.named_parameters())[name])
    h = torch.randn(2, 9, 32)
    out = bf(h)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, fp(h), atol=2e-2, rtol=2e-2)
    with pytest.raises(ValueError):
        make("oracle", value_dtype=torch.bfloat16)   # bf16 必须配稀疏更新


@pytest.mark.filterwarnings("ignore:Sparse invariant checks")
def test_rowwise_adagrad_formula_and_untouched_rows():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(10, 4))
    w0 = w.detach().clone()
    opt = RowwiseAdagrad([w], lr=0.1, eps=1e-8)
    rows = torch.tensor([[1, 3, 3]])   # 第 3 行读了两次 → 梯度合并
    g_vals = torch.randn(3, 4)
    w.grad = torch.sparse_coo_tensor(rows, g_vals, (10, 4))
    opt.step()
    g = torch.zeros(10, 4).index_add_(0, rows[0], g_vals)
    acc = g.pow(2).mean(1)
    ref = w0 - 0.1 * g / (acc.sqrt() + 1e-8).unsqueeze(1)
    touched = torch.tensor([1, 3])
    torch.testing.assert_close(w.detach()[touched], ref[touched])
    untouched = torch.tensor([i for i in range(10) if i not in (1, 3)])
    assert torch.equal(w.detach()[untouched], w0[untouched])
    torch.testing.assert_close(opt.state[w]["sum"], acc)
    # 第二步：累计量继续累加，步长变小
    w.grad = torch.sparse_coo_tensor(torch.tensor([[1]]), g[1:2], (10, 4))
    before = w.detach()[1].clone()
    opt.step()
    torch.testing.assert_close(w.detach()[1], before - 0.1 * g[1] / ((2 * acc[1]).sqrt() + 1e-8))


def test_stochastic_rounding_unbiased_and_keeps_tiny_updates():
    torch.manual_seed(0)
    x = torch.full((200_000,), 1.0 + 2 ** -10)   # 介于两个相邻 bf16 值（1 与 1+2^-7）之间
    r = stochastic_round_bf16(x).float()
    assert set(r.unique().tolist()) <= {1.0, 1.0 + 2 ** -7}
    assert abs(r.mean().item() - x[0].item()) < 2e-5
    neg = stochastic_round_bf16(-x).float()
    assert abs(neg.mean().item() + x[0].item()) < 2e-5
    # 就地舍入会把小于半个 ulp 的更新全部丢掉；随机舍入在期望上保留
    w = torch.ones(100_000, dtype=torch.bfloat16)
    for _ in range(20):
        w = stochastic_round_bf16(w.float() - 1e-4)
    assert abs(w.float().mean().item() - (1 - 20e-4)) < 3e-4
    assert (torch.ones(1, dtype=torch.bfloat16).float() - 1e-4).to(torch.bfloat16).item() == 1.0


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
def test_bf16_read_matches_fp32_reference(mode, device):
    """bf16 表的读取（Bf16BagRead）与「同样的 bf16 值放进 fp32 表、走 embedding_bag」的前向和全部梯度一致。
    CUDA 上 embedding_bag 不支持 bf16 表的 per_sample_weights 反向，必须在 GPU 上也跑一遍训练步。"""
    bf = make(mode, sparse_values=True, value_dtype=torch.bfloat16).to(device)
    ref = make(mode, sparse_values=True).to(device)
    with torch.no_grad():
        ref.values.copy_(bf.values.float())
    h = torch.randn(2, 9, 32, device=device)
    out_b, out_r = bf(h), ref(h)
    torch.testing.assert_close(out_b, out_r, atol=1e-5, rtol=1e-5)
    out_b.pow(2).sum().backward()
    out_r.pow(2).sum().backward()
    assert bf.values.grad.is_sparse and bf.values.grad.dtype == torch.bfloat16
    torch.testing.assert_close(bf.values.grad.to_dense().float(), ref.values.grad.to_dense(), atol=1e-2, rtol=1e-2)
    for name in ("w_q.weight", "keys", "log_temp", "gate_w", "gate_b"):
        torch.testing.assert_close(dict(bf.named_parameters())[name].grad,
                                   dict(ref.named_parameters())[name].grad, atol=1e-5, rtol=1e-4)
    RowwiseAdagrad([bf.values], lr=0.01).step()   # 优化器在该设备上能吃这个梯度


def test_bf16_sparse_training_step_moves_only_read_rows():
    mem = make("shift_strict", sparse_values=True, value_dtype=torch.bfloat16)
    mem.record = True
    v0 = mem.values.detach().clone()
    opt = MultiOptimizer([torch.optim.AdamW([p for n, p in mem.named_parameters() if n != "values" and p.requires_grad],
                                            lr=1e-3), RowwiseAdagrad([mem.values], lr=0.05)])
    mem(torch.randn(2, 9, 32)).pow(2).sum().backward()
    read = mem.last["idx"][:, 1:].unique()   # shift 组位置 0 不读
    opt.step()
    changed = (mem.values.detach() != v0).any(1).nonzero().flatten()
    assert set(changed.tolist()) <= set(read.tolist()) and len(changed) > 0.8 * len(read)
    sd = opt.state_dict()
    opt2 = MultiOptimizer([torch.optim.AdamW([p for n, p in mem.named_parameters() if n != "values" and p.requires_grad],
                                             lr=1e-3), RowwiseAdagrad([mem.values], lr=0.05)])
    opt2.load_state_dict(sd)
    s2, s1 = opt2.optimizers[1].state[mem.values]["sum"], opt.optimizers[1].state[mem.values]["sum"]
    assert s2.dtype == torch.float32 and torch.equal(s2, s1)   # 续跑时累计量不能被截成 bf16
    assert all("base_lr" in g for g in opt.param_groups)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("t", [1, 5])
def test_no_leakage_with_sparse_bf16_values(mode, t):
    """改 h_t 不能影响位置 < t 的输出（shift 组：位置 t 本身也不能经检索受 h_t 影响，只能经门控）。"""
    mem = make(mode, sparse_values=True, value_dtype=torch.bfloat16)
    with torch.no_grad():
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
        assert torch.equal(idx[0, t], idx2[0, t])   # 位置 t 的读取只由 q_{t-1} 决定
