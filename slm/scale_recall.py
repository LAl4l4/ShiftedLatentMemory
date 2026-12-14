"""CPU 容量探针。冻结的模拟底座给出带噪线索，随机标签只能靠记忆学到。

python -m slm.scale_recall --out runs/scale-recall
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from slm.memory import ProductKeyMemory


def examples(keys, ids, scenario, generator):
    # 输出通道留空，固定读出。另 64 维为线索。两种模式下 h_t 完全一样。
    cue = keys[ids]
    prev = cue if scenario == "early" else torch.zeros_like(cue)
    x = torch.stack([prev, cue], dim=1)
    noise = torch.randn(x.shape, generator=generator)
    return F.pad(x + 0.15 * noise, (32, 0))


def run(n_sub, mode, scenario, seed, facts, epochs, fixed):
    torch.manual_seed(seed)
    data = torch.Generator().manual_seed(seed + 100)
    keys = torch.randn(facts, 64, generator=data)
    labels = torch.randint(32, (facts,), generator=data)
    probe = examples(keys, torch.arange(facts), scenario, torch.Generator().manual_seed(seed + 200))
    mem = ProductKeyMemory(96, mode, n_sub=n_sub, d_q=64, topk=8,
                           readout="attn_sink", attn_heads=4, attn_kv_heads=2, attn_dim=16)
    if fixed:
        mem.w_q.requires_grad_(False)
        mem.keys.requires_grad_(False)
    # 稠密小表，避免引入额外的稀疏优化器变量。其余参数学习率与表分开。
    opt = torch.optim.Adam([{"params": [mem.values], "lr": 0.03},
                            {"params": [p for p in mem.parameters() if p is not mem.values], "lr": 0.001}])
    curve = {}
    for epoch in range(1, max(epochs) + 1):
        for ids in torch.randperm(facts, generator=data).split(128):
            x = examples(keys, ids, scenario, data)
            loss = F.cross_entropy(8 * mem(x)[:, 1, :32], labels[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in epochs:
            with torch.no_grad():
                logits = 8 * torch.cat([mem(x)[:, 1, :32] for x in probe.split(256)])
                curve[epoch] = dict(acc=(logits.argmax(1) == labels).float().mean().item(),
                                    nll=F.cross_entropy(logits, labels).item())
    return curve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--facts", type=int, default=2048)
    p.add_argument("--epochs", nargs="+", type=int, default=[1, 4, 16])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--sizes", nargs="+", type=int, default=[8, 16, 32, 64])
    p.add_argument("--fixed", action="store_true", help="固定 W_q 和子键，保留温度、读出和门的学习")
    args = p.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for scenario in ("early", "late"):
        for mode in ("shift_strict", "oracle"):
            for n in args.sizes:
                curves = [run(n, mode, scenario, s, args.facts, args.epochs, args.fixed) for s in args.seeds]
                rows.append(dict(scenario=scenario, mode=mode, n_sub=n, curves=curves))
                print(scenario, mode, n, *(f"{sum(c[e]['acc'] for c in curves)/len(curves):.2%}"
                                            for e in args.epochs), flush=True)
                (args.out / "recall.json").write_text(json.dumps(
                    dict(config=vars(args), rows=rows), default=str, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
