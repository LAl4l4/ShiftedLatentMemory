"""汇总各组留出集 NLL，计算保留率。

保留率(S, Base) = (NLL_Base − NLL_S) / (NLL_Base − NLL_Oracle)，Base ∈ {frozen, const_bias, lora}，S ∈ 各 shift 组。
Base = const_bias（N=1 零检索对照，跑了才有）时，分子分母都扣掉了"不查表、只加一个领域偏置向量"能拿到的收益。
"重排追回" = 保留率(rescore) − 保留率(strict)：取回后用 h_t 重排能追回的那部分代价。
Oracle 相邻重合率 = Oracle 模型里 topk(q_{t-1}) 与 topk(q_t) 的重合比例，和保留率并列报告：
它高的时候，错开一步本来就选到差不多的条目，保留率没有意义。
路由诊断（覆盖率 / 前 1% 条目读取占比 / 熵）：初始化时测一次（含不做标准化的对照），训练中持续监控，最终再测一次。
95% CI：在评测窗口上做配对 bootstrap（所有组用同一组重采样的窗口）。它只反映评测抽样噪声，
不包括训练 seed 的方差（只跑了一个 seed）。

  python -m slm.report --root work/killtest [--thresholds THRESHOLDS.json]
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ORDER = ("frozen", "lora", "const_bias", "oracle", "shift_strict", "shift_rescore", "shift_rescore_sum")
SHIFTS = ("shift_strict", "shift_rescore", "shift_rescore_sum")
# const_bias（C，N=1 零检索对照）当 Base：(C − S)/(C − Oracle) = 扣掉"只加一个领域偏置向量"就能拿到的收益之后，
# 真正来自查表的那部分收益的保留率
BASES = ("frozen", "const_bias", "lora")
RESAMPLES = 2000
BUCKET_NAME = {"go": "继续推进", "mid": "中间结局", "stop": "停下或改设计", "n/a": "n/a",
               "invalid_routing": "路由不健康，不算数"}


def load(root):
    runs = {}
    for arm in ORDER:
        d = root / arm
        if (d / "final.json").exists() and (d / "eval_windows.npy").exists():
            metrics = []
            if (d / "metrics.jsonl").exists():
                metrics = [json.loads(line) for line in (d / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
            runs[arm] = {"final": json.loads((d / "final.json").read_text(encoding="utf-8")),
                         "windows": np.load(d / "eval_windows.npy"), "metrics": metrics}
    return runs


def fmt(r):
    return f"{r['coverage']:.3f} / {r['top1pct_share']:.3f} / {r['entropy']:.3f}" if r else "–"


def healthy(final_json, th):
    """路由过关：训练结束时（固定评测窗口上）覆盖率 ≥ routing_min_coverage 且前 1% 条目读取占比 ≤ routing_max_top1pct。"""
    r = (final_json["eval"].get("memory") or {}).get("routing")
    return bool(r) and r["coverage"] >= th["routing_min_coverage"] and r["top1pct_share"] <= th["routing_max_top1pct"]


def routing_section(runs, th):
    """路由诊断：同一批 diag 评测窗口上的覆盖率 / 前 1% 条目读取占比 / 熵（初始化、训练中评测、最终），
    以及训练批次上的监控（读取量与评测不同，只看趋势）。"""
    lines = ["## 路由诊断", "",
             "格式：覆盖率 / 前 1% 条目读取占比 / 熵（1 = 均匀）。初始化、训练中评测、最终三列在同一批评测窗口上统计，可以直接比较。",
             f"过关标准：训练结束时覆盖率 ≥ {th['routing_min_coverage']:.0%} 且前 1% 条目读取占比 ≤ "
             f"{th['routing_max_top1pct']:.0%}；Oracle 或某 Shifted 组不过关，涉及它的保留率一律不算数。", "",
             "| 组 | 过关 | 初始化·未标准化 | 初始化·标准化 | 训练中评测·最差 | 训练批次·最后 | 最终 | 相邻重合率 初始→最终 | τ |",
             "|---|---|---|---|---|---|---|---|---|"]
    for arm in ORDER:
        r = runs.get(arm)
        if r is None or not (r["final"]["eval"].get("memory")):
            continue
        init = r["final"].get("routing_init") or {}
        evals = [m["eval_routing"] for m in r["metrics"] if "eval_routing" in m]
        worst = max(evals, key=lambda e: e["top1pct_share"]) if evals else None
        trains = [m["train_routing"] for m in r["metrics"] if "train_routing" in m]
        mem = r["final"]["eval"]["memory"]
        ov0 = (init.get("standardized") or {}).get("adjacent_overlap")
        tau = r["final"].get("temperature")
        lines.append(f"| {arm} | {'✓' if healthy(r['final'], th) else '✗'} | {fmt(init.get('raw'))} | "
                     f"{fmt(init.get('standardized'))} | {fmt(worst)} | "
                     f"{fmt(trains[-1] if trains else None)} | {fmt(mem['routing'])} | "
                     f"{'' if ov0 is None else f'{ov0:.3f} → '}{mem['adjacent_overlap']:.3f} | "
                     f"{'' if tau is None else f'{tau:.2f}'} |")
    hashes = {a: r["final"].get("w_q_sha256") for a, r in runs.items() if r["final"].get("w_q_sha256")}
    if len(set(hashes.values())) > 1:
        lines += ["", f"**警告：各记忆组的 W_q 不一致**：{hashes}"]
    elif hashes:
        lines += ["", f"所有记忆组的 W_q 一致（sha256 {next(iter(hashes.values()))[:12]}…）。"]
    # 负载均衡辅助损失的权重：所有记忆组必须相同（旧运行没有这个字段，按 0 记）
    weights = {a: r["final"]["config"].get("balance_weight", 0.0) for a, r in runs.items()
               if r["final"]["eval"].get("memory")}
    if len(set(weights.values())) > 1:
        lines += ["", f"**警告：各记忆组的负载均衡辅助损失权重不一致**：{weights}"]
    elif weights:
        w = next(iter(weights.values()))
        last_bal = {a: next((m["balance_loss"] for m in reversed(r["metrics"]) if "balance_loss" in m), None)
                    for a, r in runs.items() if a in weights}
        vals = "，".join(f"{a} {v:.3f}" for a, v in last_bal.items() if v is not None)
        lines += ["", f"负载均衡辅助损失权重：所有记忆组都是 {w}" + (f"；训练结束时的辅助损失值（均匀 = 1）：{vals}。" if vals else "。")]
    return lines + [""]


def domain_section(root, runs, data):
    """按领域拆分评测 NLL（多领域语料：eval.jsonl 每行有 domain）。只做描述，不参与保留率的主结果。
    eval_token_nll.npy[w, j] 是窗口 w（起点 w·seq）里预测第 w·seq + j + 1 个 token 的 NLL。"""
    records = [json.loads(line) for line in (data / "eval.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if not records or "domain" not in records[0]:
        return []
    offsets = np.load(data / "eval.offsets.npy")
    names = sorted({r["domain"] for r in records})
    doc_domain = np.array([names.index(r["domain"]) for r in records])
    per = {}
    for arm in runs:
        path = root / arm / "eval_token_nll.npy"
        if path.exists():
            per[arm] = np.load(path).astype(np.float64)
    if not per:
        return []
    shape = next(iter(per.values())).shape
    if any(v.shape != shape for v in per.values()):
        return ["## 按领域", "", "（各组 eval_token_nll 形状不同，跳过）", ""]
    W, T1 = shape
    pos = (np.arange(W)[:, None] * (T1 + 1) + np.arange(T1)[None, :] + 1).reshape(-1)
    dom = doc_domain[np.searchsorted(offsets, pos, side="right") - 1]
    arms = [a for a in ORDER if a in per]
    lines = ["## 按领域（只做描述）", "",
             "每个领域在留出集上的平均 NLL；保留率列 = (Base − strict)/(Base − Oracle)，Oracle 没赢过 Base 时为 –。"
             "小领域 token 少，噪声大。", "",
             "| 领域 | token | " + " | ".join(arms) + " | Oracle−frozen | C 占 Oracle 收益 | strict 保留率 (frozen) | strict 保留率 (C) |",
             "|---|---|" + "---|" * len(arms) + "---|---|---|---|"]
    order = np.argsort(-np.bincount(dom, minlength=len(names)))
    for d in order:
        mask = dom == d
        n = int(mask.sum())
        if n == 0:
            continue
        v = {a: per[a].reshape(-1)[mask].mean() for a in arms}

        def ret(base, arm="shift_strict"):
            if base not in v or arm not in v or "oracle" not in v or v[base] - v["oracle"] <= 0:
                return "–"
            return f"{(v[base] - v[arm]) / (v[base] - v['oracle']):.0%}"

        gain = f"{v['oracle'] - v['frozen']:+.4f}" if "oracle" in v and "frozen" in v else ""
        c_share = ret("frozen", "const_bias") if "const_bias" in v else "–"
        lines.append(f"| {names[d]} | {n:,} | " + " | ".join(f"{v[a]:.4f}" for a in arms) +
                     f" | {gain} | {c_share} | {ret('frozen')} | {ret('const_bias')} |")
    return lines + [""]


def bucket(r, th):
    if r is None or not np.isfinite(r):
        return "n/a"
    return "go" if r >= th["go"] else ("mid" if r >= th["mid"] else "stop")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--thresholds", type=Path, default=Path(__file__).resolve().parents[1] / "THRESHOLDS.json")
    p.add_argument("--require", nargs="*", default=[], help="这些组缺任何一个就报错退出")
    p.add_argument("--data", type=Path, default=None, help="数据目录；eval.jsonl 带 domain 时报告按领域拆分")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows 控制台默认 GBK，报告里有 ⇒ 等字符
    th_bytes = args.thresholds.read_bytes()
    th = json.loads(th_bytes)
    runs = load(args.root)
    missing = [a for a in args.require if a not in runs]
    if missing:
        raise SystemExit(f"缺少结果：{missing}")
    ref = next(iter(runs.values()))["windows"]
    for arm, r in runs.items():
        if r["windows"].shape != ref.shape or not np.array_equal(r["windows"][:, 1], ref[:, 1]):
            raise SystemExit(f"{arm} 的评测窗口与其他组不同，不能配对比较")

    sums = {a: r["windows"][:, 0] for a, r in runs.items()}
    counts = ref[:, 1]
    nll = {a: s.sum() / counts.sum() for a, s in sums.items()}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(counts), size=(RESAMPLES, len(counts)))
    boot = {a: s[idx].sum(1) / counts[idx].sum(1) for a, s in sums.items()}

    def retention(arm, base, values):
        num = values[base] - values[arm]
        den = values[base] - values["oracle"]
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

    lines = [f"# Kill-test 报告：`{args.root}`", "",
             f"评测：{len(counts)} 个窗口 × {int(counts[0])} 个预测 token = {int(counts.sum()):,} token；"
             f"配对 bootstrap {RESAMPLES} 次（只含评测抽样噪声；单 seed）。", "",
             "| 组 | 评测 NLL | 相对 frozen | 相对 LoRA | PPL | 可训练参数 | 训练 tok/s | 峰值显存 GB | α 均值 | 相邻重合率 | 条目覆盖率 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ORDER:
        if arm not in runs:
            lines.append(f"| {arm} | （未跑） |||||||||")
            continue
        f = runs[arm]["final"]
        mem = f["eval"].get("memory") or {}
        d_frozen = f"{nll[arm] - nll['frozen']:+.4f}" if "frozen" in nll else ""
        d_lora = f"{nll[arm] - nll['lora']:+.4f}" if "lora" in nll else ""
        tps = f"{f['train_tok_per_s']:.0f}" if f.get("train_tok_per_s") else "–"
        hit = mem.get("adjacent_overlap")
        alpha_src = mem or f["eval"].get("const") or {}
        alpha = f"{alpha_src['alpha_mean']:.3f}" if "alpha_mean" in alpha_src else ""
        cover = f"{mem['routing']['coverage']:.3f}" if "routing" in mem else ""
        n_par = f["trainable_params"]
        n_par = f"{n_par / 1e6:.1f}M" if n_par >= 1e5 else f"{n_par:,}"   # const_bias 只有 3,072 个
        lines.append(
            f"| {arm} | {nll[arm]:.4f} | {d_frozen} | {d_lora} | {np.exp(nll[arm]):.3f} | "
            f"{n_par} | {tps} | {f['peak_gb']:.1f} | {alpha} | "
            f"{'' if hit is None else f'{hit:.3f}'} | {cover} |")
    lines += ["", "记忆组的可训练参数主要是 value 表（N×d），但每个 token 只激活 k=32 行，没法和 LoRA 按参数量对齐；"
              "这里只并列报告。相邻重合率 = 该模型里 topk(q_{t-1}) 与 topk(q_t) 共有条目的比例（shift 模型里就是预取命中率）。"
              "const_bias = N=1 零检索对照：所有位置注入同一个可训练向量，门控与记忆组相同（双看逐通道门下它相当于一个依赖 h_t 的小 adapter）。", ""]
    # 注入门控必须所有注入组相同（旧运行没有这个字段，按 scalar 记）
    gates = {a: r["final"]["config"].get("gate", "scalar") for a, r in runs.items() if a not in ("frozen", "lora")}
    if len(set(gates.values())) > 1:
        lines += [f"**警告：各组的注入门控不一致**：{gates}", ""]
    elif gates:
        lines += [f"注入门控：所有注入组都是 {next(iter(gates.values()))}。", ""]
    lines += routing_section(runs, th)

    result = {"nll": {a: float(v) for a, v in nll.items()}, "retention": {}, "rescore_recovery": {},
              "thresholds": th, "thresholds_sha256": hashlib.sha256(th_bytes).hexdigest()}
    if "oracle" in runs:
        oracle_overlap = runs["oracle"]["final"]["eval"]["memory"]["adjacent_overlap"]
        result["oracle_adjacent_overlap"] = oracle_overlap
        lines += [f"## 保留率（参考线：≥{th['go']:.0%} 继续推进，≥{th['mid']:.0%} 中间结局）", "",
                  f"Oracle 相邻重合率 = **{oracle_overlap:.3f}**（高 ⇒ 错开一步本来就选到差不多的条目，保留率没有意义）。", "",
                  "| Shifted 组 | Base | 保留率 | 95% CI | 判定 | Oracle 相邻重合率 |", "|---|---|---|---|---|---|"]
        for base in BASES:
            if base not in runs:
                continue
            if nll[base] - nll["oracle"] <= 0:
                lines.append(f"| – | {base} | n/a：Oracle 没有赢过 {base}（NLL {nll['oracle']:.4f} ≥ {nll[base]:.4f}） |||")
                continue
            for arm in SHIFTS:
                if arm not in runs:
                    continue
                point = float(retention(arm, base, nll))
                lo, hi = np.nanpercentile(retention(arm, base, boot), [2.5, 97.5])
                b = bucket(point, th)
                if not (healthy(runs["oracle"]["final"], th) and healthy(runs[arm]["final"], th)):
                    b = "invalid_routing"
                result["retention"][f"{arm}|{base}"] = {"point": point, "ci95": [float(lo), float(hi)], "bucket": b}
                lines.append(f"| {arm} | {base} | {point:.1%} | [{lo:.1%}, {hi:.1%}] | {BUCKET_NAME[b]} | {oracle_overlap:.3f} |")
            if "shift_strict" in runs and "shift_rescore" in runs:
                gap = float(retention("shift_rescore", base, nll) - retention("shift_strict", base, nll))
                g = retention("shift_rescore", base, boot) - retention("shift_strict", base, boot)
                lo, hi = np.nanpercentile(g, [2.5, 97.5])
                result["rescore_recovery"][base] = {"point": gap, "ci95": [float(lo), float(hi)],
                                                    "nll_gap": float(nll["shift_strict"] - nll["shift_rescore"])}
                lines.append(f"| 重排追回（rescore − strict） | {base} | {gap:+.1%} | [{lo:+.1%}, {hi:+.1%}] | "
                             f"ΔNLL {nll['shift_strict'] - nll['shift_rescore']:+.5f} | {oracle_overlap:.3f} |")
        # 三个 shift 组并列报告；THRESHOLDS.json 填了 primary_arm / primary_base 时才额外给单一判定
        primary = (th.get("primary_arm"), th.get("primary_base"))
        key = f"{primary[0]}|{primary[1]}"
        if all(primary) and key in result["retention"]:
            v = result["retention"][key]
            result["verdict"] = v["bucket"]
            lines += ["", f"**判定（{primary[0]}，Base={primary[1]}）：{BUCKET_NAME[v['bucket']]}**，保留率 {v['point']:.1%}"]
    if args.data is not None:
        lines += ["", *domain_section(args.root, runs, args.data)]
    text = "\n".join(lines) + "\n"
    (args.root / "report.md").write_text(text, encoding="utf-8")
    (args.root / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
