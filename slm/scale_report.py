"""扫 N 报告：shift_strict 在不同记忆表大小 N = n_sub² 下相对 frozen 的收益。

收益 = NLL_frozen − NLL_strict(N)（正 = 记忆有用）。相邻两档的差 = 表放大 4 倍多拿到的收益。
95% CI：评测窗口上的配对 bootstrap（所有组用同一组重采样的窗口），只含评测抽样噪声，单 seed。

可以有多个训练量（按 config 的 steps_resolved 分组，例如 1 epoch 和 1/4 epoch）：每个训练量内部是"固定总 token"的
N 曲线；另外单列"每行平均读取次数相同"的对角比较——训练量少 4 倍的 n_sub 组 vs 训练量多 4 倍的 2·n_sub 组
（N 大 4 倍、token 多 4 倍，每行读取次数 = 训练 token × topk / N 相同）。

路由：诊断窗口的读取次数固定（--diag-windows × seq × topk），N 大了以后就算完全均匀也读不满整张表
（N=2048² 时最多约 22%），所以覆盖率要和"均匀读取下的期望覆盖率" 1 − exp(−读取次数 / N) 比，
健康 = 覆盖率 / 均匀期望 ≥ 0.8 且前 1% 条目读取占比 ≤ 0.10（与 THRESHOLDS.json 的数值一致）。

  python -m slm.scale_report --root work/scale
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

RESAMPLES = 2000
MIN_COV_RATIO, MAX_TOP1 = 0.8, 0.10


def load(d):
    if not ((d / "final.json").exists() and (d / "eval_windows.npy").exists()):
        return None
    return {"final": json.loads((d / "final.json").read_text(encoding="utf-8")), "windows": np.load(d / "eval_windows.npy")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="里面有 frozen/ 和 strict-n*/")
    p.add_argument("--require", nargs="*", default=[], help="这些子目录缺任何一个就报错退出")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    runs = {d.name: r for d in sorted(args.root.iterdir()) if d.is_dir() and (r := load(d)) is not None}
    missing = [a for a in args.require if a not in runs]
    if missing:
        raise SystemExit(f"缺少结果：{missing}")
    if "frozen" not in runs:
        raise SystemExit("缺少 frozen")
    def steps_of(a):
        return runs[a]["final"]["config"]["steps_resolved"]

    def n_of(a):
        return runs[a]["final"]["config"]["n_sub"]

    mem = sorted((a for a in runs if a != "frozen"), key=lambda a: (-steps_of(a), n_of(a)))
    ref = runs["frozen"]["windows"]
    for a in mem:
        if runs[a]["windows"].shape != ref.shape or not np.array_equal(runs[a]["windows"][:, 1], ref[:, 1]):
            raise SystemExit(f"{a} 的评测窗口与 frozen 不同，不能配对比较")

    counts = ref[:, 1]
    sums = {a: r["windows"][:, 0] for a, r in runs.items()}
    nll = {a: s.sum() / counts.sum() for a, s in sums.items()}
    idx = np.random.default_rng(0).integers(0, len(counts), size=(RESAMPLES, len(counts)))
    boot = {a: s[idx].sum(1) / counts[idx].sum(1) for a, s in sums.items()}

    def ci(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return f"[{lo:+.4f}, {hi:+.4f}]"

    lines = [f"# 扫 N 报告：`{args.root}`", "",
             f"评测：{len(counts)} 个窗口，{int(counts.sum()):,} 个预测 token；frozen NLL {nll['frozen']:.4f}。"
             f"收益 = NLL_frozen − NLL（正 = 更好）；95% CI 为配对 bootstrap {RESAMPLES} 次（只含评测抽样噪声，单 seed）。", "",
             ]

    def reads_per_row(a):
        f = runs[a]["final"]
        return f["train_tokens"] * f["config"]["topk"] / n_of(a) ** 2

    for steps in sorted({steps_of(a) for a in mem}, reverse=True):
        group = [a for a in mem if steps_of(a) == steps]
        tokens = runs[group[0]]["final"]["train_tokens"]
        lines += [f"## 训练量 {steps} 步（{tokens / 1e6:.1f}M token）：固定总 token", "",
                  "| 组 | N | 每行读取次数 | 评测 NLL | 收益 | 95% CI | 比上一档多 | 95% CI | α 均值 | 训练 tok/s | 峰值显存 GB |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        prev = None
        for a in group:
            f = runs[a]["final"]
            n_sub = n_of(a)
            gain = boot["frozen"] - boot[a]
            step = f"{nll[prev] - nll[a]:+.4f} | {ci(boot[prev] - boot[a])}" if prev else "– | –"
            alpha = (f["eval"].get("memory") or {}).get("alpha_mean")
            lines.append(f"| {a} | {n_sub}² = {n_sub * n_sub:,} | {reads_per_row(a):,.0f} | {nll[a]:.4f} | "
                         f"{nll['frozen'] - nll[a]:+.4f} | {ci(gain)} | {step} | {'' if alpha is None else f'{alpha:.3f}'} | "
                         f"{f.get('train_tok_per_s', 0):,.0f} | {f.get('peak_gb', 0):.1f} |")
            prev = a
        lines.append("")

    # 对角：每行读取次数相同（训练量差 4 倍、n_sub 差 2 倍）
    pairs = []
    for small in mem:
        for big in mem:
            if n_of(big) == 2 * n_of(small) and steps_of(small) > 0 and abs(steps_of(big) / steps_of(small) - 4) < 0.01:
                pairs.append((small, big))
    pairs.sort(key=lambda p: n_of(p[0]))
    if pairs:
        lines += ["## 每行平均读取次数相同（对角比较）", "",
                  "大表组：N 大 4 倍、训练 token 也多 4 倍。差 = NLL(小表) − NLL(大表)，正 = 大表更好。"
                  "注意：W_q、子键、门、注意力读出这些不随 N 变的部分，在大表组里也多训练了 4 倍，混在这个差里。", "",
                  "| 小表组 | 大表组 | 每行读取次数（小 / 大） | NLL 小 | NLL 大 | 差 | 95% CI |",
                  "|---|---|---|---|---|---|---|"]
        for small, big in pairs:
            lines.append(f"| {small} | {big} | {reads_per_row(small):,.0f} / {reads_per_row(big):,.0f} | "
                         f"{nll[small]:.4f} | {nll[big]:.4f} | {nll[small] - nll[big]:+.4f} | {ci(boot[small] - boot[big])} |")
        lines.append("")

    lines += ["## 路由", "",
              f"健康 = 覆盖率 / 均匀期望 ≥ {MIN_COV_RATIO} 且前 1% 条目读取占比 ≤ {MAX_TOP1}（诊断窗口读取次数固定，"
              "N 大时均匀读取也读不满整张表）。", "",
              "| 组 | 健康 | 读取次数 | 覆盖率 | 均匀期望 | 比值 | 前 1% 占比 | 熵 | 查询有效秩（每半） |",
              "|---|---|---|---|---|---|---|---|---|"]
    for a in mem:
        f = runs[a]["final"]
        m = f["eval"].get("memory") or {}
        r = m.get("routing")
        if not r:
            continue
        n = f["config"]["n_sub"] ** 2
        expect = 1 - math.exp(-r["reads"] / n)
        ratio = r["coverage"] / expect
        ok = ratio >= MIN_COV_RATIO and r["top1pct_share"] <= MAX_TOP1
        erank = " / ".join(f"{e:.0f}" for e in m.get("query_erank", []))
        lines.append(f"| {a} | {'✓' if ok else '✗'} | {r['reads']:,} | {r['coverage']:.3f} | {expect:.3f} | {ratio:.2f} | "
                     f"{r['top1pct_share']:.3f} | {r['entropy']:.3f} | {erank} |")
    report = "\n".join(lines) + "\n"
    (args.root / "scale_report.md").write_text(report, encoding="utf-8")
    (args.root / "scale_report.json").write_text(json.dumps(
        {"nll": {a: float(v) for a, v in nll.items()},
         "n_sub": {a: n_of(a) for a in mem},
         "steps": {a: steps_of(a) for a in mem},
         "reads_per_row": {a: reads_per_row(a) for a in mem},
         "diagonal_pairs": pairs}, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
