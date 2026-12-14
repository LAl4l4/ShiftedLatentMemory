"""复查已有的两个预算 × 多个 N 的扫表结果。只用 CPU，不读权重。

python -m slm.scale_probe --root runs/scale-attn-fast --data data/prepared-pile
"""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import random

import numpy as np

from slm.data import TokenStream


def contexts(x, eos):
    """对预测 x[t+1]，取分别结束于 t-1 和 t 的三元组。排除跨文档、跨窗口的样本。"""
    if x.min() < 0 or x.max() >= 2**18:
        raise ValueError("token id exceeds 18 bits")
    a, b, c, d, y = (x[:, i:i+x.shape[1]-4] for i in range(5))
    # 只看输入，不能根据评测标签是否为 EOS 来决定是否查表。
    valid = (a != eos) & (b != eos) & (c != eos) & (d != eos)
    def pack(u, v, w):
        return ((u[valid].astype(np.uint64) << 36) | (v[valid].astype(np.uint64) << 18)
                | w[valid].astype(np.uint64))
    return (pack(a, b, c), pack(b, c, d), y[valid]), valid


def frequency(keys, query):
    ordered = np.sort(keys)
    return np.searchsorted(ordered, query, "right") - np.searchsorted(ordered, query, "left")


def address(key, n):
    # SplitMix64 的终混，容量为 2 的幂时各档低位嵌套。
    z = (key ^ (key >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    z = (z ^ (z >> 27)) * np.uint64(0x94d049bb133111eb)
    return ((z ^ (z >> 31)) % n).astype(np.int32)


def cache(train, test, n, side):
    """每槽只存最后一个四元组及其后继。读一槽，核对完整四元组，相同才使用。"""
    slots = np.full(n, -1, dtype=np.int32)
    for i in range(0, len(train[0]), 1_000_000):
        rows = address(train[side][i:i+1_000_000], n)
        np.maximum.at(slots, rows, np.arange(i, i+len(rows), dtype=np.int32))
    last = slots[address(test[side], n)]
    hit = (last >= 0) & (train[0][last] == test[0]) & (train[1][last] == test[1])
    return hit, hit & (train[2][last] == test[2])


def mix_gain(nll, hit, correct, weight=0.01):
    # p' = (1-w)p_frozen + w·onehot(后继)，未命中时 w=0。只需目标 token 的概率。
    return np.where(hit, np.log1p(weight * (correct * np.exp(nll.astype(float)) - 1)), 0.)


def estimate(sums, counts, idx):
    boot_counts = counts[idx].sum(1)
    values = sums[idx].sum(1)[boot_counts > 0] / boot_counts[boot_counts > 0]
    lo, hi = np.percentile(values, [2.5, 97.5])
    return f"{sums.sum()/counts.sum():+.6f} [{lo:+.6f}, {hi:+.6f}]"


def read_run(d):
    f = json.loads((d / "final.json").read_text(encoding="utf-8"))
    token = np.load(d / "eval_token_nll.npy")
    win = np.load(d / "eval_windows.npy")
    if (token.shape != (f["eval"]["windows"], f["config"]["seq"] - 1)
            or win.shape != (len(token), 2) or not np.all(win[:, 1] == token.shape[1])
            or not np.allclose(token.sum(1, dtype=float), win[:, 0], atol=0.25, rtol=0)
            or abs(win[:, 0].sum()/win[:, 1].sum() - f["eval"]["nll"]) > 1e-8):
        raise ValueError(f"mismatched evaluation: {d}")
    return f, win[:, 0], token


def analyze(root, data):
    meta = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    for split in ("train", "eval"):
        with (data / f"{split}.bin").open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != meta["splits"][split]["tokens_sha256"]:
                raise ValueError(f"bad {split} hash")
    base, frozen, ftok = read_run(root / "frozen")
    cfg = base["config"]
    if cfg["data_tokens_sha256"] != meta["splits"]["train"]["tokens_sha256"]:
        raise ValueError("wrong corpus")
    seq, w = cfg["seq"], len(frozen)
    groups = {}
    common = None
    for d in sorted(root.glob("strict-n*")):
        f, sums, token = read_run(d)
        c = f["config"]
        signature = [c[k] for k in ("layer", "readout", "topk", "gate", "learn_wq", "batch",
                                     "lr", "value_lr", "value_optim", "d_q", "balance_weight", "entropy_weight")]
        if (f["arm"] != "shift_strict" or token.shape != ftok.shape
                or any(c[k] != cfg[k] for k in ("data_tokens_sha256", "model", "revision", "seq", "seed"))
                or f["train_tokens"] != c["steps_resolved"] * c["batch"] * seq
                or (common is not None and common != signature)):
            raise ValueError(f"incompatible run: {d}")
        common = signature
        by_size = groups.setdefault(f["train_tokens"], {})
        if c["n_sub"] in by_size:
            raise ValueError(f"duplicate size: {d}")
        by_size[c["n_sub"]] = (sums, token)
    budgets = sorted(groups)
    if len(budgets) != 2 or groups[budgets[0]].keys() != groups[budgets[1]].keys() or len(groups[budgets[0]]) < 2:
        raise ValueError("expected two matched sweeps")
    sizes = sorted(groups[budgets[0]])
    small, big = sizes[0], sizes[-1]
    train = TokenStream(data / "train.bin", seq)
    test = TokenStream(data / "eval.bin", seq)
    windows = test.tokens[:w*seq].reshape(w, seq)
    ev, valid = contexts(windows, meta["eos_id"])
    interior = valid & (windows[:, 4:] != meta["eos_id"])
    row = np.nonzero(interior)[0]
    boundary = ~np.pad(interior, ((0, 0), (3, 0)))
    idx = np.random.default_rng(0).integers(w, size=(2000, w))
    total = np.full(w, seq - 1)
    lines = ["# 容量复查", "", f"比较 {small}² → {big}²，正数代表大表更好。单位为 nat/token。"
             f"按同一批 {w} 个窗口配对 bootstrap 2000 次，区间只含评测抽样误差。", ""]
    gaps = []
    for budget in budgets:
        run = groups[budget]
        gaps.append(run[small][0] - run[big][0])
        lines += [f"- {budget:,} token 的大表优势为 {estimate(gaps[-1], total, idx)}"]
    lines += [f"- 训练量增加后的大表优势变化为 {estimate(gaps[1]-gaps[0], total, idx)}", "",
              "全量比较使用原始窗口和。以下分桶使用 float16 逐 token 损失。"
              "预测 x[t+1] 时，早、晚分别指结束于 t−1、t 的三元组。仅统计同一窗口和文档内的四个输入及其后继。"
              "分桶只按各自训练预算中出现的次数，两个预算的桶内样本不同。各桶为探索性比较，未做多重检验校正。"]
    lines += ["", "## 边界贡献", "",
              "边界包括窗口前 3 个预测及四元组或后继中有 EOS 的位置。贡献以全部 token 为分母，分桶只用于事后分析。"
              "首个预测没有 strict 注入。应核对各组与 frozen 的数值路径。", "",
              "| 预算 | n_sub | 边界占比 | 边界贡献 | 占总收益 | 首个预测相对 frozen 的平均收益 |",
              "|---|---|---|---|---|---|"]
    for budget, run in sorted(groups.items()):
        for n in sizes:
            delta = ftok.astype(float) - run[n][1]
            contrib = delta[boundary].sum()
            fraction = f"{contrib/delta.sum():.2%}" if delta.sum() else "—"
            lines.append(f"| {budget:,} | {n} | {boundary.mean():.3%} | {contrib/delta.size:+.6f} | "
                         f"{fraction} | {delta[:, 0].mean():+.6f} |")
    for budget in budgets:
        run = groups[budget]
        starts = train.epoch_starts(random.Random(cfg["seed"]))
        x = np.stack([train.tokens[i:i+seq] for i in islice(starts, budget//seq)])
        tr, _ = contexts(x, meta["eos_id"])
        del x
        train_body = tr[2] != meta["eos_id"]
        early, late = [frequency(tr[j][train_body], ev[j][interior[valid]]) for j in (0, 1)]
        gains = [ftok[:, 3:][interior].astype(float) - run[n][1][:, 3:][interior] for n in sizes]
        lines += ["", f"## {budget:,} token", "", "| 子集 | token | " +
                  " | ".join(f"{n}² 相对 frozen" for n in sizes) + " | 大表优势及 95% CI |",
                  "|" + "---|" * (len(sizes)+3)]
        masks = {"全部有效": early >= 0, "早 0": early == 0, "早 1–3": (early > 0) & (early < 4),
                 "早 4–31": (early >= 4) & (early < 32), "早 ≥32": early >= 32,
                 "仅早 ≥4": (early >= 4) & (late < 4), "仅晚 ≥4": (early < 4) & (late >= 4),
                 "两者 ≥4": (early >= 4) & (late >= 4), "两者 <4": (early < 4) & (late < 4)}
        for name, mask in masks.items():
            if not mask.any():
                continue
            counts = np.bincount(row[mask], minlength=w)
            diff = np.bincount(row[mask], weights=(gains[-1]-gains[0])[mask], minlength=w)
            lines.append(f"| {name} | {mask.sum():,} | " + " | ".join(f"{g[mask].mean():+.6f}" for g in gains)
                         + f" | {estimate(diff, counts, idx)} |")
        lines += ["", "### 固定哈希对照", "",
                  "用早或晚三元组寻址，每槽存训练流中最后一次写入的四元组和后继。核对四元组后才把 1% 概率分给存储的后继。"
                  "只要求四个输入不含 EOS，允许后继为 EOS。未命中保留 frozen。命中率、正确召回率和 NLL 收益分母均含全部评测位置。它只检验局部重复能否利用容量，"
                  "不等同于 Engram、Oracle 或 strict。", "",
                  f"最后一列固定 strict {small}²，只增加缓存容量。用原模型逐 token NLL 还原目标概率，"
                  "分别计算与 frozen 或 strict 插值后的额外收益。", "",
                  f"| 寻址 | 容量 | 命中率 | 正确召回率 | 加到 frozen 及 95% CI | 加到 strict {small}² 及 95% CI |",
                  "|---|---|---|---|---|---|"]
        cache_row = np.nonzero(valid)[0]
        bases = [base_nll[:, 3:][valid] for base_nll in (ftok, run[small][1])]
        for side in (0, 1):
            first = None
            for n in sizes:
                hit, correct = cache(tr, ev, n*n, side)
                sums = np.stack([np.bincount(cache_row, weights=mix_gain(loss, hit, correct), minlength=w)
                                 for loss in bases])
                if first is None:
                    first = sums
                lines.append(f"| {'早晚'[side]} | {n}² | {hit.sum()/ftok.size:.3%} | "
                             f"{correct.sum()/ftok.size:.3%} | " + " | ".join(estimate(s, total, idx) for s in sums) + " |")
            lines.append(f"| {'早晚'[side]} | 大减小（收益） | — | — | "
                         + " | ".join(estimate(s, total, idx) for s in sums-first) + " |")
        del tr
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.root, args.data)
    (args.root / "scale_probe.md").write_text(report, encoding="utf-8")
