"""提速开关：融合 CE（FusedLinearCE）和逐层 torch.compile。要求和原实现在数值上一致（只差浮点舍入）。"""

import json

import pytest
import torch

from slm.model import FusedLinearCE, MemoryLM, _token_ce
from test_leakage import tiny_qwen   # 不写 tests.test_leakage：Colab 上 site-packages 里有别的 tests 包

CUDA = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if CUDA else [])


def reference_ce(h, w, y, chunk):
    return torch.cat([_token_ce(h[s:s + chunk], w, y[s:s + chunk], False) for s in range(0, len(y), chunk)])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunk", [7, 64])
def test_fused_ce_matches_reference(device, dtype, chunk):
    torch.manual_seed(0)
    n, d, v = 50, 32, 211
    w = (torch.randn(v, d, device=device) * 0.3).to(dtype)
    y = torch.randint(0, v, (n,), device=device)
    h0 = torch.randn(n, d, device=device).to(dtype)
    up = torch.rand(n, device=device)   # 逐 token 的上游梯度不同，检查链式法则
    h1 = h0.clone().requires_grad_(True)
    ref = reference_ce(h1, w, y, chunk)
    (ref * up).sum().backward()
    h2 = h0.clone().requires_grad_(True)
    got = FusedLinearCE.apply(h2, w, y, chunk)
    (got * up).sum().backward()
    assert got.dtype == torch.float32
    tol = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(got, ref, **tol)
    torch.testing.assert_close(h2.grad.float(), h1.grad.float(), **tol)


def tiny_lm(device, fused):
    torch.manual_seed(0)
    base = tiny_qwen().to(device)
    model = MemoryLM(base, "shift_strict", layer=2, n_sub=8, d_q=16, topk=4, seed=0, readout="attn_sink").to(device)
    model.fused_ce = fused
    model.train()
    return model


@pytest.mark.parametrize("device", DEVICES)
def test_token_nll_fused_matches_unfused(device):
    x = torch.randint(0, 97, (3, 21), device=device)
    out = {}
    for fused in (False, True):
        model = tiny_lm(device, fused)
        nll = model.token_nll(x, chunk=16)
        nll.mean().backward()
        out[fused] = (nll.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    torch.testing.assert_close(out[True][0], out[False][0], rtol=1e-5, atol=1e-5)
    assert out[True][1].keys() == out[False][1].keys() and out[True][1]
    for n in out[False][1]:
        torch.testing.assert_close(out[True][1][n], out[False][1][n], rtol=1e-4, atol=1e-6, msg=n)


def test_eval_path_unchanged_by_fused_flag():
    x = torch.randint(0, 97, (2, 21))
    a, b = tiny_lm("cpu", False), tiny_lm("cpu", True)
    with torch.no_grad():
        torch.testing.assert_close(a.token_nll(x, chunk=16, fp32_logits=True), b.token_nll(x, chunk=16, fp32_logits=True),
                                   rtol=0, atol=0)


@pytest.mark.skipif(not CUDA, reason="torch.compile 只在 CUDA 上测（CPU inductor 在 Windows 上要 MSVC）")
def test_compiled_layers_match_eager_and_keep_memory_hook():
    x = torch.randint(0, 97, (3, 21), device="cuda")
    out = {}
    for comp in (False, True):
        model = tiny_lm("cuda", True)
        if comp:
            model.compile_layers()
        nll = model.token_nll(x, chunk=16)
        nll.mean().backward()
        out[comp] = (nll.detach(), model.memory.values.grad.clone(), model.memory.w_q.weight.grad.clone()
                     if hasattr(model.memory, "w_q") else None)
    torch.testing.assert_close(out[True][0], out[False][0], rtol=1e-4, atol=1e-5)
    # 记忆模块的梯度还在（hook 没被编译吞掉），而且一致
    torch.testing.assert_close(out[True][1].to_dense() if out[True][1].is_sparse else out[True][1],
                               out[False][1].to_dense() if out[False][1].is_sparse else out[False][1],
                               rtol=1e-3, atol=1e-5)


def test_fingerprint_fast_flags(tmp_path):
    """默认关闭时不进续跑指纹（旧存档能接上）；打开时进指纹（数值不同，不能和关闭的存档混着续跑）。"""
    from slm.train import parse, run_fingerprint
    (tmp_path / "metadata.json").write_text(json.dumps({"splits": {"train": {"tokens_sha256": "x"}}}))
    base = ["--arm", "shift_strict", "--data", str(tmp_path), "--out", str(tmp_path / "o")]
    fp = json.loads(run_fingerprint(parse(base)))
    assert "fused_ce" not in fp and "compile" not in fp
    fp = json.loads(run_fingerprint(parse(base + ["--fused-ce", "--compile"])))
    assert fp["fused_ce"] is True and fp["compile"] is True
