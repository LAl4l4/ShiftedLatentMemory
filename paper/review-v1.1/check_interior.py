"""Post hoc document bootstrap for the matched timing comparisons in §5.2.

Requires the original local evaluation files. Reads only, prints millinats/token.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/prepared-pile"
RUNS = ROOT / "runs/hier-scale"


def contributions():
    """Decompose the full-stream interaction using the released token aggregates."""
    with (ROOT / "paper/v1.1/regions.csv").open(encoding="utf8") as f:
        g = {(r["region"], r["selection"], r["type"], int(r["side"])):
             float(r["weighted_gain_mnat"]) for r in csv.DictReader(f)}

    def reduction(region, n):
        return (g[region, "strict", "hier", n] - g[region, "strict", "flat", n]
                - g[region, "oracle", "hier", n] + g[region, "oracle", "flat", n])

    parts = {region: reduction(region, 256) - reduction(region, 8)
             for region in ("separator", "chunk", "window", "interior")}
    print("Full-stream interaction by region", parts)
    share = (parts["separator"] + parts["chunk"]) / sum(parts.values())
    print(f"Total {sum(parts.values()):.5f}, separator and chunk start share {share:.2%}")


def main():
    raw = (DATA / "eval.bin").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "228bfaebebb58794971490b647d9ac07f5a55bc5d526717070d6a09062563821"
    )
    tokens = np.frombuffer(raw, dtype="<u4")
    offsets = np.load(DATA / "eval.offsets.npy")
    docs = [json.loads(line)["doc"] for line in
            (DATA / "eval.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(docs) == len(offsets) - 1
    # Same target offsets and boundary exclusions as v1.1/interior.py.
    pos = np.arange(1955 * 1024).reshape(1955, 1024)[:, 1:].ravel()
    chunk = np.searchsorted(offsets, pos, side="right") - 1
    keep = (tokens[pos] != 151643) & (pos - offsets[chunk] >= 32) & (pos % 1024 > 32)
    _, doc_id = np.unique(docs, return_inverse=True)
    ids = doc_id[chunk[keep]]
    counts = np.bincount(ids)
    active = counts > 0
    counts = counts[active]
    assert (len(counts), counts.sum()) == (1555, 1887387)

    def totals(timing, values, side):
        path = RUNS / f"{timing}-{values}{side}-s381" / "eval_token_nll.npy"
        nll = np.load(path, allow_pickle=False)
        assert nll.shape == (1955, 1023) and np.isfinite(nll).all()
        return np.bincount(ids, weights=nll.ravel()[keep].astype("f8"))[active]

    rng = np.random.default_rng(2026)
    ix = rng.integers(0, len(counts), (4000, len(counts)), dtype=np.int32)
    denominators = counts[ix].sum(axis=1)

    def report(label, sums):
        draws = 1000 * sums[ix].sum(axis=1) / denominators
        lo, hi = np.quantile(draws, [0.025, 0.975])
        print(f"{label:36} {1000*sums.sum()/counts.sum():8.4f} [{lo:8.4f}, {hi:8.4f}]")

    effects, large = {}, {}
    for timing in ("strict", "oracle"):
        for values in ("flat", "hier"):
            key = timing, values
            large[key] = totals(*key, 256)
            effects[key] = totals(*key, 8) - large[key]
            report(f"{timing} {values} expansion", effects[key])
    original = np.load(ROOT / "paper/v1.1/clusters.npy", allow_pickle=False)
    np.testing.assert_allclose(
        [counts, effects["strict", "flat"], effects["strict", "hier"]], original,
        rtol=0, atol=1e-9,
    )
    early = effects["strict", "hier"] - effects["strict", "flat"]
    current = effects["oracle", "hier"] - effects["oracle", "flat"]
    report("early expansion difference", early)
    report("current expansion difference", current)
    report("three-way interaction", early - current)
    flat = large["strict", "flat"] - large["oracle", "flat"]
    hier = large["strict", "hier"] - large["oracle", "hier"]
    report("flat timing penalty at 65536", flat)
    report("hier timing penalty at 65536", hier)
    report("timing penalty reduction at 65536", flat - hier)


if __name__ == "__main__":
    contributions()
    main()
