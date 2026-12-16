"""Collect evaluation summaries. Run at the source checkout with NumPy, no GPU."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs"
A = RUNS / "hier-scale"
B = RUNS / "fixedE"
data = {}
rows = []
def collect(path, key):
    f = json.loads((path / "final.json").read_text())
    cfg, ev = f["config"], f["eval"]
    w = np.load(path / "eval_windows.npy")
    assert w.shape == (1955, 2) and np.all(w[:, 1] == 1023)
    assert abs(w[:, 0].sum() / w[:, 1].sum() - ev["nll"]) < 1e-10
    x = np.load(path / "eval_token_nll.npy")
    assert x.shape == (1955, 1023) and np.isfinite(x).all()
    data[key] = w[:, 0] / 1023
    data[key + "_tail"] = x[:, 32:].mean(1, dtype="f8")
    rows.append(dict(run=key, steps=f["steps"], inputs=f["train_tokens"], nll=ev["nll"],
                     params=f["trainable_params"], train_s=f["train_seconds"],
                     peak_gib=f["peak_gb"], sink=(ev.get("memory") or {}).get("sink_mean"),
                     gate=(ev.get("memory") or {}).get("alpha_mean")))
    return cfg

fixed = []
for p in sorted(A.glob("*/final.json")):
    key = p.parent.name
    cfg = collect(p.parent, key)
    if key != "frozen":
        assert cfg["topk"] == 32 and cfg["seed"] == 42 and cfg["device_name"] == "NVIDIA L4"
        if cfg["steps_run"] == 381:
            fixed.append(cfg)
assert len(fixed) == 24 and len(rows) == 30
for field in set().union(*fixed) - {"arm","out","n_sub","hier_sides","ckpt_dir","trainable_params"}:
    assert len({str(c.get(field)) for c in fixed}) == 1, field
for k in ("frozen","strict-n64-s381","strict-hier64-hlr0.2-s381","strict-hier64-hlr1-s381"):
    collect(B/k, "local-" + k)
abl = json.loads((B/"strict-hier64-hlr1-s381"/"ablation.json").read_text())
for k, v in abl.items():
    name = "abl-" + k.replace(" ", "-").replace(",", "_")
    data[name] = np.array(v["window_sums"]) / np.array(v["window_tokens"])
    assert abs(data[name].mean() - v["nll"]) < 1e-10
np.savez_compressed(HERE / "windows.npz", **data)
with (HERE/"runs.csv").open("w", newline="", encoding="utf-8") as out:
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("Validated",len(rows),"runs and",len(abl),"masks.")

