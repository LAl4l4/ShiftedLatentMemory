"""每组量一次吞吐和峰值显存（各开一个子进程，组与组之间显存完全释放），并估算每组耗时。

  python -m slm.bench --data data/prepared --out runs/bench [--steps 20] [-- 传给 slm.train 的额外参数]
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from slm.model import ARMS

LORA_MICRO = 4   # LoRA 要存全部 28 层激活：L4 上用 micro 4 × 累积 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    args, extra = p.parse_known_args()
    extra = [a for a in extra if a != "--"]
    rows = []
    for arm in args.arms:
        out = args.out / arm
        cmd = [sys.executable, "-m", "slm.train", "--arm", arm, "--data", str(args.data), "--out", str(out),
               "--bench", str(args.steps), *extra]
        if arm == "lora" and "--micro" not in extra:
            cmd += ["--micro", str(LORA_MICRO)]
        print(">>", " ".join(cmd), flush=True)
        code = subprocess.call(cmd)
        if code == 0 and (out / "bench.json").exists():
            rows.append(json.loads((out / "bench.json").read_text(encoding="utf-8")))
        else:
            rows.append({"arm": arm, "error": f"exit {code}"})
    (args.out / "bench_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n{'arm':20s} {'tok/s':>8s} {'s/step':>7s} {'peak GB':>8s} {'h/epoch':>8s}")
    for r in rows:
        if "error" in r:
            print(f"{r['arm']:20s} {r['error']}")
        else:
            print(f"{r['arm']:20s} {r['tok_per_s']:8.0f} {r['s_per_step']:7.3f} {r['peak_gb']:8.1f} "
                  f"{r['est_hours_one_epoch']:8.2f}")
    if any("error" in r for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
