"""短程路由闸门：完整长度开跑之前，先确认短程运行里路由在训练中稳住了。

对每个短程运行检查：结束时的评测，以及最后一次中途评测（都在固定的 32 个评测窗口上），
覆盖率 ≥ routing_min_coverage 且前 1% 条目读取占比 ≤ routing_max_top1pct（THRESHOLDS.json）。
任何一个不过关就以非零退出，队列里依赖这个闸门的完整运行不会启动（run_queue 把它们标成 blocked）。

  python -m slm.gate --runs work/killtest/short/oracle work/killtest/short/shift_strict --out gate.json
"""

import argparse
import json
from pathlib import Path
import sys


def check(r, th):
    return r is not None and r["coverage"] >= th["routing_min_coverage"] and r["top1pct_share"] <= th["routing_max_top1pct"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--thresholds", type=Path, default=Path(__file__).resolve().parents[1] / "THRESHOLDS.json")
    p.add_argument("--report-only", action="store_true", help="只报告、不拦（本地冒烟用）")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    th = json.loads(args.thresholds.read_text(encoding="utf-8"))
    rows, ok_all = [], True
    print(f"路由闸门：覆盖率 ≥ {th['routing_min_coverage']}，前 1% 占比 ≤ {th['routing_max_top1pct']}")
    for run in args.runs:
        final = json.loads((run / "final.json").read_text(encoding="utf-8"))
        metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
        trend = [(m["step"], m["eval_routing"]) for m in metrics if "eval_routing" in m]
        end = final["eval"]["memory"]["routing"]
        last_mid = trend[-1][1] if trend else None
        ok = check(end, th) and (last_mid is None or check(last_mid, th))
        ok_all &= ok
        bal_w = final["config"].get("balance_weight", 0.0)
        bal = next((m["balance_loss"] for m in reversed(metrics) if "balance_loss" in m), None)
        rows.append({"run": str(run), "arm": final["arm"], "steps": final["steps"], "ok": ok, "end": end,
                     "balance_weight": bal_w, "balance_loss_last": bal,
                     "trend": [{"step": s, **r} for s, r in trend], "init": final.get("routing_init"),
                     "adjacent_overlap": final["eval"]["memory"]["adjacent_overlap"],
                     "learn_wq": final["config"].get("learn_wq", False),
                     "query_erank": final["eval"]["memory"].get("query_erank"),
                     "query_erank_init": ((final.get("routing_init") or {}).get("standardized") or {}).get("query_erank"),
                     "nll": final["eval"]["nll"]})
        path = " → ".join(f"{s}:{r['coverage']:.2f}/{r['top1pct_share']:.2f}" for s, r in trend)
        print(f"  {'通过' if ok else '不过关'}  {final['arm']:18s} 结束(第 {final['steps']} 步) 覆盖率 {end['coverage']:.3f} "
              f"前1% {end['top1pct_share']:.3f} 熵 {end['entropy']:.3f}"
              + (f"（子键边际前1% {end['half1_top1pct_share']:.3f}/{end['half2_top1pct_share']:.3f}）"
                 if "half1_top1pct_share" in end else "") + f"；中途 {path}；"
              f"相邻重合率 {rows[-1]['adjacent_overlap']:.3f}；均衡损失权重 {bal_w}"
              + ("" if bal is None else f"、最后的值 {bal:.3f}（均匀 = 1）")
              + (f"；W_q {'可学习' if rows[-1]['learn_wq'] else '冻结'}，查询有效秩（每一半）"
                 f"{rows[-1]['query_erank_init'][0]:.1f}/{rows[-1]['query_erank_init'][1]:.1f} → "
                 f"{rows[-1]['query_erank'][0]:.1f}/{rows[-1]['query_erank'][1]:.1f}"
                 if rows[-1]["query_erank"] and rows[-1]["query_erank_init"] else "")
              + f"；评测 NLL {rows[-1]['nll']:.4f}")
    if len({r["balance_weight"] for r in rows}) > 1:
        ok_all = False
        print("  不过关：各组的负载均衡辅助损失权重不一致，比较不公平")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"ok": ok_all, "thresholds": th, "runs": rows}, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    if not ok_all and not args.report_only:
        sys.exit("路由没有稳住：完整长度的记忆组不会启动。按约定的顺序处理（加大负载均衡辅助损失权重 → 死键复活）后再跑。")


if __name__ == "__main__":
    main()
