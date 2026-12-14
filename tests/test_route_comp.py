"""预取梯度补偿（route_grad_beta）与训练期探索（explore_k）的验收测试，对应 HANDOFF_EXPLORE.md §3。"""

import json
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from slm.memory import ProductKeyMemory, RouteCompLogits, new_route_stats, shift_right
from slm.sparse_optim import RowwiseAdagrad

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
D, NSUB, K = 32, 12, 5


def make(beta=0.0, explore_k=0, pool=20, mode="shift_strict", readout="attn_sink", **kw):
    torch.manual_seed(0)
    mem = ProductKeyMemory(D, mode, n_sub=NSUB, d_q=16, topk=K, attn_heads=4, attn_kv_heads=2, attn_dim=8,
                           readout=readout, route_grad_beta=beta, explore_k=explore_k, explore_pool=pool, **kw)
    return mem


def randomize(mem, seed=1):
    """w_qa 原本零初始化：随机化后不同头的权重才真的不同；门、sink 也随机化。"""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        mem.w_qa.copy_(torch.randn(mem.w_qa.shape, generator=g))
        mem.sink_logit.copy_(torch.randn(mem.sink_logit.shape, generator=g))
        if mem.use_gate:
            mem.gate_w.copy_(torch.randn(mem.gate_w.shape, generator=g) * 0.05)
    return mem


def grads(mem, h, proj, aux=False):
    mem.zero_grad(set_to_none=True)
    out = mem(h)
    loss = (out * proj).sum()
    if aux:
        loss = mem.aux_loss + mem.spec_loss
    loss.backward()
    return {n: (p.grad.to_dense() if p.grad.is_sparse else p.grad).clone()
            for n, p in mem.named_parameters() if p.grad is not None}, out.detach()


# ---------- 参数检查 ----------

@pytest.mark.parametrize("kw", [dict(beta=0.5, mode="oracle"), dict(beta=0.5, readout="softmax"),
                                dict(explore_k=2, mode="shift_rescore"), dict(explore_k=5), dict(beta=-1.0),
                                dict(explore_k=2, pool=NSUB * NSUB + 1), dict(explore_k=2, pool=4)])
def test_unsupported_combinations_raise(kw):
    with pytest.raises(ValueError):
        make(**kw)


def test_fingerprint_omits_new_defaults(tmp_path):
    """新开关取默认值时不进续跑指纹：旧存档照样能接上。"""
    from slm.train import parse, run_fingerprint
    (tmp_path / "metadata.json").write_text(json.dumps({"splits": {"train": {"tokens_sha256": "x"}}}))
    base = ["--arm", "shift_strict", "--data", str(tmp_path), "--out", str(tmp_path / "o")]
    fp = json.loads(run_fingerprint(parse(base)))
    for key in ("readout", "no_gate", "route_grad_beta", "route_grad_cap", "explore_k", "explore_pool", "probe_step"):
        assert key not in fp
    fp = json.loads(run_fingerprint(parse(base + ["--readout", "attn_sink", "--route-grad-beta", "0.5",
                                                  "--explore-k", "4"])))
    assert fp["route_grad_beta"] == 0.5 and fp["explore_k"] == 4 and fp["probe_step"] == 100
    with pytest.raises(ValueError):
        parse(base + ["--route-grad-beta", "0.5"])   # softmax 读出不支持


# ---------- 1. 同权重同输入：前向一致 ----------

@pytest.mark.parametrize("device", DEVICES)
def test_forward_identical_with_and_without_compensation(device):
    a, c = randomize(make()).to(device), randomize(make(beta=0.5)).to(device)
    a.record = c.record = True
    h = torch.randn(2, 9, D, device=device)
    oa, oc = a(h), c(h)     # 训练状态、开着梯度：C 走 RouteCompLogits
    assert torch.equal(oa, oc)
    assert torch.equal(a.last["idx"], c.last["idx"]) and torch.equal(a.last["weights"], c.last["weights"])


@pytest.mark.parametrize("device", DEVICES)
def test_forward_identical_explore_with_fixed_stream(device):
    b, d = randomize(make(explore_k=2)).to(device), randomize(make(beta=0.5, explore_k=2)).to(device)
    b.explore_seed = d.explore_seed = 123
    h = torch.randn(2, 9, D, device=device)
    assert torch.equal(b(h), d(h))


def test_beta_zero_through_custom_function_matches_autograd():
    """β=0 时自定义反向退化为原反向：强制走 RouteCompLogits（β 设成 0），全部参数梯度与原实现一致。"""
    a, c = randomize(make()), randomize(make(beta=0.5))
    h, proj = torch.randn(2, 9, D), torch.randn(2, 9, D)
    ga, _ = grads(a, h, proj)
    c.route_grad_beta = 0.0
    # route_grad_beta=0 时 forward 不走补偿路径；手动打开：
    c_forward = c.forward

    def forced(hh):
        c.route_grad_beta = 1e-12   # 进入补偿路径；增益 = p^(−1e-12) ≈ 1
        try:
            return c_forward(hh)
        finally:
            c.route_grad_beta = 0.0
    c.forward = forced
    gc, _ = grads(c, h, proj)
    for n in ga:
        torch.testing.assert_close(gc[n], ga[n], atol=1e-6, rtol=1e-5, msg=n)


# ---------- 2. 梯度隔离 ----------

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value_dtype", [torch.float32, torch.bfloat16])
def test_only_prefetch_params_change(device, value_dtype):
    """补偿只改 W_q 和子键的梯度；value、w_qa、w_ka、sink、门、τ 与原反向一致（τ 拿原始 u）。"""
    kw = dict(sparse_values=True, value_dtype=value_dtype)
    a, c = randomize(make(**kw)).to(device), randomize(make(beta=0.5, **kw)).to(device)
    h, proj = torch.randn(2, 9, D, device=device), torch.randn(2, 9, D, device=device)
    ga, _ = grads(a, h, proj)
    gc, _ = grads(c, h, proj)
    assert set(ga) == set(gc)
    for n in ga:
        assert torch.isfinite(gc[n]).all(), n
        if n in ("w_q.weight", "keys"):
            assert not torch.allclose(gc[n], ga[n]), n
        elif gc[n].dtype == torch.bfloat16:   # CUDA 上 bf16 稀疏梯度按不确定顺序累加：只能按 bf16 精度比
            scale = ga[n].float().abs().max().item()
            torch.testing.assert_close(gc[n].float(), ga[n].float(), atol=2e-2 * scale, rtol=2e-2, msg=n)
        else:
            torch.testing.assert_close(gc[n], ga[n], atol=1e-6, rtol=1e-5, msg=n)


def test_aux_loss_gradients_not_scaled():
    """负载均衡、谱熵两项不经过补偿：只对它们求导时两组梯度相同；总梯度 = LM 部分 + 辅助部分。"""
    a, c = randomize(make()), randomize(make(beta=0.5))
    for m in (a, c):
        m.balance = m.spectral = True
    h, proj = torch.randn(2, 9, D), torch.randn(2, 9, D)
    ga, _ = grads(a, h, proj, aux=True)
    gc, _ = grads(c, h, proj, aux=True)
    for n in ga:
        torch.testing.assert_close(gc[n], ga[n], msg=n)


def run_function(att, sel, c, log_temp, sink, V, gvec, beta, cap=32.0, stats=None):
    """独立复现 attn_sink 读出的下游：w = softmax(logits)，m_a = Σ_j w_{a,j} V_{j,a}，loss = Σ_a ⟨g_a, m_a⟩。"""
    B, T, H, k = att.shape
    if beta is None:
        s = log_temp.exp() * c
        s = s - s.detach().amax(-1, keepdim=True)
        logits = torch.cat([att + s.unsqueeze(2), sink.view(1, 1, H, 1).expand(B, T, H, 1)], -1)
    else:
        logits = RouteCompLogits.apply(att, (log_temp.exp() * c).detach(), c, log_temp, sink, beta, cap, stats)
    w = logits.softmax(-1)[..., :k]
    m = torch.einsum("bthj,btjhc->bthc", w, V)
    return (m * gvec).sum(), logits


def explicit(att, sel_c, log_temp, sink, V, gvec, beta, cap=32.0):
    """按交接文档的公式逐项算期望的 c 梯度。"""
    with torch.no_grad():
        tau = log_temp.exp()
        s = tau * sel_c
        s = s - s.amax(-1, keepdim=True)
        H = att.shape[2]
        logits = torch.cat([att + s.unsqueeze(2), sink.view(1, 1, H, 1).expand(*att.shape[:3], 1)], -1)
        p = logits.softmax(-1)[..., :-1]                                  # (B,T,H,k)
        m = torch.einsum("bthj,btjhc->bthc", p, V)
        G = p * (torch.einsum("bthc,btjhc->bthj", gvec, V) - (gvec * m).sum(-1, keepdim=True))
        u = G.sum(2)
        gain = (p + 1e-8).pow(-beta).clamp(max=cap)
        v = (gain * G).sum(2)
        v_adj = v * u.norm(dim=-1, keepdim=True) / v.norm(dim=-1, keepdim=True)
        return tau * v_adj, (u * tau * sel_c).sum(), G


def synth(seed=0, B=2, T=3, H=4, k=6, dh=5, sink=0.0, spread=1.0):
    g = torch.Generator().manual_seed(seed)
    att = torch.randn(B, T, H, k, generator=g, dtype=torch.float64)
    c = (torch.randn(B, T, k, generator=g, dtype=torch.float64) * spread).requires_grad_()
    log_temp = torch.tensor(math.log(3.0), dtype=torch.float64, requires_grad=True)
    sink_t = torch.full((H,), sink, dtype=torch.float64, requires_grad=True)
    V = torch.randn(B, T, k, H, dh, generator=g, dtype=torch.float64)
    gvec = torch.randn(B, T, H, dh, generator=g, dtype=torch.float64)
    return att.requires_grad_(), c, log_temp, sink_t, V, gvec


@pytest.mark.parametrize("beta", [0.25, 0.5, 1.0])
def test_compensation_matches_explicit_formula(beta):
    att, c, lt, sink, V, gvec = synth()
    loss, _ = run_function(att, None, c, lt, sink, V, gvec, beta)
    loss.backward()
    exp_c, exp_lt, _ = explicit(att, c.detach(), lt, sink, V, gvec, beta)
    torch.testing.assert_close(c.grad, exp_c)
    torch.testing.assert_close(lt.grad, exp_lt)
    # att、sink 的梯度与未补偿的原实现相同
    att2, c2, lt2, sink2, _, _ = synth()
    run_function(att2, None, c2, lt2, sink2, V, gvec, None)[0].backward()
    torch.testing.assert_close(att.grad, att2.grad)
    torch.testing.assert_close(sink.grad, sink2.grad)
    torch.testing.assert_close(lt.grad, lt2.grad)
    # 等范数：每个 token 的 c 梯度范数与原实现相同
    torch.testing.assert_close(c.grad.norm(dim=-1), c2.grad.norm(dim=-1))


@pytest.mark.parametrize("case", ["tiny_p", "zero_grad", "sink_dominant"])
def test_edge_cases_finite(case):
    kw = {"tiny_p": dict(spread=40.0), "zero_grad": {}, "sink_dominant": dict(sink=30.0)}[case]
    att, c, lt, sink, V, gvec = synth(**kw)
    if case == "zero_grad":
        gvec = torch.zeros_like(gvec)
    stats = new_route_stats("cpu", skip_first=False)
    loss, _ = run_function(att, None, c, lt, sink, V, gvec, 0.5, stats=stats)
    loss.backward()
    for t in (c.grad, lt.grad, att.grad, sink.grad, stats["bins"]):
        assert torch.isfinite(t).all()
    if case == "zero_grad":
        assert c.grad.abs().sum() == 0 and stats["tokens"] == 0
    if case == "tiny_p":
        assert stats["bins"][0, 3] > 0   # 极小概率的条目增益触顶


# ---------- 3. 可解释的小例子 ----------

def toy(helpful):
    """一个 token、2 个头、4 行；D（第 3 行）选择打分最低、权重很小。helpful=True 时 D 的 value 沿降低损失的方向优于均值。"""
    H, k, dh = 2, 4, 3
    att = torch.zeros(1, 1, H, k, dtype=torch.float64, requires_grad=True)
    c = torch.tensor([[[1.0, 0.9, 0.8, -0.5]]], dtype=torch.float64, requires_grad=True)
    lt = torch.tensor(math.log(4.0), dtype=torch.float64, requires_grad=True)
    sink = torch.zeros(H, dtype=torch.float64, requires_grad=True)
    V = torch.zeros(1, 1, k, H, dh, dtype=torch.float64)
    V[..., 0] = torch.tensor([1.0, 0.5, -0.5, 0.0]).view(1, 1, k, 1)
    V[0, 0, 3, :, 0] = -3.0 if helpful else 3.0     # loss = ⟨g, m⟩，g = +1 ⇒ value 越小越好
    gvec = torch.zeros(1, 1, H, dh, dtype=torch.float64)
    gvec[..., 0] = 1.0
    return att, c, lt, sink, V, gvec


@pytest.mark.parametrize("helpful", [True, False])
def test_low_weight_row_share_rises_and_direction_kept(helpful):
    out = {}
    for beta in (0.0, 0.5):
        att, c, lt, sink, V, gvec = toy(helpful)
        run_function(att, None, c, lt, sink, V, gvec, beta if beta else None)[0].backward()
        out[beta] = c.grad[0, 0]
    share = {b: g[3].abs() / g.abs().sum() for b, g in out.items()}
    assert share[0.5] > share[0.0]
    sign = -1 if helpful else 1      # 有益 ⇒ 梯度为负（梯度下降会提高 D 的打分）；有害 ⇒ 反转
    assert torch.sign(out[0.0][3]) == sign and torch.sign(out[0.5][3]) == sign


def test_unselected_rows_get_no_value_gradient():
    mem = randomize(make(beta=0.5, sparse_values=True))
    mem.record = True
    out = mem(torch.randn(2, 9, D))
    (out * torch.randn_like(out)).sum().backward()
    g = mem.values.grad.coalesce()
    nonzero = set(g.indices()[0][g.values().abs().sum(1) > 0].tolist())
    assert nonzero <= set(mem.last["idx"][:, 1:].flatten().tolist())


# ---------- 4. 抽样与时序 ----------

def brute_rank(mem, h):
    """全枚举：右移后的 q_{t-1} 打分对全部 n_sub² 行排序。"""
    with torch.no_grad():
        s1, s2 = mem.half_scores(h)
        s1, s2 = shift_right(s1), shift_right(s2)
        full = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).flatten(-2)
        return full.sort(-1, descending=True).indices


def test_explore_pool_matches_full_enumeration():
    mem = make(explore_k=2, pool=20)
    mem.explore_seed, mem.probe_capture = 7, True
    mem.record = True
    h = torch.randn(2, 9, D)
    mem(h)
    top, picked = mem.probe_data["top"], mem.probe_data["picked"]
    ref = brute_rank(mem, h)[..., :20]
    assert torch.equal(top[:, 1:], ref[:, 1:])        # 位置 0 的打分全为 0（并列），不比
    idx = mem.last["idx"]
    keep = K - 2
    assert torch.equal(idx[..., :keep], top[..., :keep])
    assert ((picked >= keep) & (picked < 20)).all()
    assert torch.equal(idx[..., keep:], top.gather(-1, picked))
    assert all(len(set(row.tolist())) == K for row in idx.reshape(-1, K))
    assert ((idx >= 0) & (idx < NSUB * NSUB)).all()


def test_explore_reproducible_and_independent_of_global_rng():
    mem = make(explore_k=2)
    mem.record = True
    h = torch.randn(2, 9, D)
    state = torch.get_rng_state()
    mem.explore_seed = 11
    mem(h)
    i1 = mem.last["idx"].clone()
    assert torch.equal(torch.get_rng_state(), state)
    mem(h)
    assert torch.equal(mem.last["idx"], i1)
    mem.explore_seed = 12
    mem(h)
    assert not torch.equal(mem.last["idx"], i1)


@pytest.mark.parametrize("beta", [0.0, 0.5])
@pytest.mark.parametrize("t", [1, 5])
def test_explore_no_leakage(beta, t):
    """固定随机流，改 h_t：位置 ≤ t 的预取索引不变，位置 < t 的输出不变。"""
    mem = randomize(make(beta=beta, explore_k=2))
    mem.explore_seed = 5
    mem.record = True
    h = torch.randn(1, 12, D)
    h2 = h.clone()
    h2[0, t] = torch.randn(D)
    out, idx = mem(h), mem.last["idx"].clone()
    out2, idx2 = mem(h2), mem.last["idx"].clone()
    assert torch.equal(idx[0, :t + 1], idx2[0, :t + 1])
    assert torch.equal(out[0, :t], out2[0, :t])


def test_eval_identical_across_four_groups():
    """评测一律确定性 top-k：同参数的 A/B/C/D 输出完全一致，且不需要 explore_seed。"""
    h = torch.randn(2, 9, D)
    outs = []
    for beta, ek in ((0.0, 0), (0.5, 0), (0.0, 2), (0.5, 2)):
        mem = randomize(make(beta=beta, explore_k=ek)).eval()
        with torch.no_grad():
            outs.append(mem(h))
    for o in outs[1:]:
        assert torch.equal(o, outs[0])


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_bf16_training_step_with_both(device):
    mem = randomize(make(beta=0.5, explore_k=2, sparse_values=True, value_dtype=torch.bfloat16)).to(device)
    mem.route_stats = new_route_stats(device)
    dense = [p for n, p in mem.named_parameters() if n != "values" and p.requires_grad]
    opts = [torch.optim.SGD(dense, lr=0.1), RowwiseAdagrad([mem.values], lr=0.05)]
    for step in range(2):
        mem.explore_seed = step
        for o in opts:
            o.zero_grad()
        mem(torch.randn(2, 9, D, device=device)).pow(2).sum().backward()
        for o in opts:
            o.step()
    for n, p in mem.named_parameters():
        assert torch.isfinite(p.float()).all(), n
    assert mem.route_stats["tokens"] > 0 and torch.isfinite(mem.route_stats["bins"]).all()
    assert mem.explore_mass is not None and 0 <= mem.explore_mass <= 1
