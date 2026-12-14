"""分级 value 表的逐层消融：载入训练好的 trainable.pt，把指定层置零后重评 NLL。

用法：
  python -m slm.ablate_eval --run runs/fixedE/strict-hier64-hlr1-s381 --drop 1 --drop 8,16,32,64 --windows 512

--drop 每次给一组要置零的层（边长，逗号分隔；64 = 最细的 self.values），可重复。另外总是先评一次不置零。
全局层（边长 1）置零 ≈ 去掉不查表的共享偏置；但 attn_sink 读出里它的贡献按 (1 − sink 权重) 缩放，
并且会改变每条候选的 key（K = RMSNorm(E) W_ka），所以这只是近似拆分。
结果写到 <run>/ablation.json（每个窗口的 NLL 和，可与完整评测配对）。
"""
import argparse
import json
from pathlib import Path

import torch

from slm.data import TokenStream
from slm.model import MemoryLM, load_qwen
from slm.train import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--drop", action="append", default=[], help="要置零的层（边长，逗号分隔）")
    p.add_argument("--windows", type=int, default=None, help="评测窗口数；默认全部")
    p.add_argument("--max-gpu-gb", type=float, default=6.5)
    a = p.parse_args()
    cfg = json.loads((a.run / "config.json").read_text(encoding="utf-8"))
    args = argparse.Namespace(**cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and a.max_gpu_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gpu_gb * 2**30 / total), 0)
    base = load_qwen(args.model, args.revision, device=device)
    sides = [int(x) for x in str(getattr(args, "hier_sides", "")).split(",") if x.strip()]
    model = MemoryLM(base, args.arm, layer=args.layer, n_sub=args.n_sub, d_q=args.d_q, topk=args.topk,
                     seed=args.seed, sparse_values=args.value_optim != "adam",
                     value_dtype=torch.bfloat16 if args.value_dtype == "bf16" else torch.float32,
                     readout=args.readout, use_gate=not args.no_gate, hier_sides=sides)
    state = torch.load(a.run / "trainable.pt", map_location=device)
    missing = model.load_state_dict(state, strict=False)
    want = {n for n, q in model.named_parameters() if q.requires_grad}
    assert not (want - set(state)), f"trainable.pt is missing {sorted(want - set(state))}"
    assert not missing.unexpected_keys, missing.unexpected_keys
    model.eval()
    mem = model.memory
    tables = {s: v for s, v in zip(mem.hier_sides, mem.values_hier)}
    tables[mem.n_sub] = mem.values
    evals = TokenStream(Path(args.data) / "eval.bin", args.seq)
    out = {}
    for drop in ["", *a.drop]:
        ds = [int(x) for x in drop.split(",") if x.strip()]
        saved = {s: tables[s].detach().clone() for s in ds}
        with torch.no_grad():
            for s in ds:
                tables[s].zero_()
        res, (windows, _) = evaluate(model, evals, args, device, max_windows=a.windows, full=True)
        with torch.no_grad():
            for s in ds:
                tables[s].copy_(saved[s])
        key = "none" if not ds else "drop " + ",".join(map(str, ds))
        out[key] = {"nll": res["nll"], "window_sums": windows[:, 0].tolist(), "window_tokens": windows[:, 1].tolist(),
                    "alpha_mean": (res.get("memory") or {}).get("alpha_mean"),
                    "sink_mean": (res.get("memory") or {}).get("sink_mean")}
        print(f"{key:24s} nll {res['nll']:.5f}", flush=True)
    (a.run / "ablation.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
