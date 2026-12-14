"""分级 PKM 的容量扫描（HANDOFF_HIER_SCALE.md，2026-12-14），--workers 1 串行，L4 过夜。

问题：同样 381 步（3.12M token）、每次读 32 条，strict 的分级表从 8² 扩到 256²，NLL 能否持续下降？各档从头独立训练。
分级表：选择照常在 n² 上取 top-32，value = V1 + V8[i>>.., j>>..] + ... + V_n[i, j]（--hier-sides 只列父层），
V8 随机初始化、其余零初始化，每层 value LR 0.1（hlr1）。flat = 普通单表。

所有组都在 Colab 上重跑（包括本机已有的 hier-64、flat 8–64）：曲线上的点都来自同一张卡、同一条数值路径，
不和本机 RTX 4060（micro 2）的结果混用。和本机一样：Pile、seed 42、bf16 value、RowwiseAdagrad、attn_sink + 门、
融合 CE + 逐层 torch.compile。L4 显存够，用默认 micro 8（不做梯度累积）。

顺序（按交接文件的优先级；时间不够时后面的组没跑到）：
  pytest → frozen → bench（hier-256、flat-256 各 20 步）
  → 1. hier strict 8, 16, 32, 64, 128, 256（381 步）
  → 2. hier oracle 同上
  → 3. flat strict / oracle 128, 256，再 flat 8, 16, 32, 64（两种模式）
  → 4. hier strict 固定平均曝光 E = steps × 8192 × 32 / n² ≈ 24400：8²/6、16²/24、32²/95、128²/1524、256²/6096 步
       （64²/381 即第 1 组那一组）
存档：381 步的组每 200 步、长组每 1000 步（L4 上约 15 分钟）存到 Drive 的 mirror/ckpt/<任务名>，任务完成后删掉。
断线重开后，未完成的组从最新存档续跑（run_queue 会清掉本地半截输出目录，train.py 从存档恢复 metrics）。

QUEUE_SMOKE=1：本机走通流程（n = 8、16，序列 512，20 步）。
"""

import os

ROOT = "hier-scale"
DATA = "prepared-pile"
MEM = ["--value-optim", "rowwise_adagrad", "--value-dtype", "bf16", "--value-lr", "0.1", "--readout", "attn_sink"]
FAST = ["--fused-ce", "--compile"]
STEPS = 381
SIDES = (8, 16, 32, 64, 128, 256)
FIXED_E = ((8, 6), (16, 24), (32, 95), (128, 1524), (256, 6096))

SMOKE = bool(os.environ.get("QUEUE_SMOKE"))
SMOKE_SIDES = (8, 16)
SMOKE_MODEL = ["--seq", "512", "--batch", "2", "--micro", "2", "--max-gpu-gb", "6.5"]
SMOKE_TRAIN = [*SMOKE_MODEL, "--log-every", "5", "--eval-windows", "32"]


def parents(n):
    """分级表的父层：1、8、16、…、n/2（8² 只有全局层 1）。"""
    return [1] + [s for s in (8, 16, 32, 64, 128) if s < n]


def table(n, hier):
    out = ["--n-sub", str(n)]
    if hier:
        out += ["--hier-sides", ",".join(map(str, parents(n)))]
    return out


def jobs(work, data, mirror=None):
    root = ROOT + ("-smoke" if SMOKE else "")
    data_dir = str(data / DATA)
    sides = SMOKE_SIDES if SMOKE else SIDES
    out = [{
        "name": f"{root}/pytest",
        "args": ["-m", "pytest", "-q", "tests"],
        "stdout": f"{root}/pytest.txt",
        "outputs": [f"{root}/pytest.txt"],
        "copy": [f"{root}/pytest.txt"],
    }]
    first = [f"{root}/pytest"]

    def train(name, arm, steps, extra):
        rel = f"{root}/{name}"
        if SMOKE:
            steps = min(steps, 20)
        warm = min(200, steps // 5)
        args = ["-m", "slm.train", "--arm", arm, "--data", data_dir, "--out", str(work / rel),
                "--steps", str(steps), "--warmup", str(warm), "--eval-every", "100000", "--save-dtype", "bf16",
                *(SMOKE_TRAIN if SMOKE else []), *extra]
        ckpt = []
        if mirror is not None and arm != "frozen":
            every = 10 if SMOKE else (200 if steps <= 400 else 1000)
            args += ["--ckpt-dir", str(mirror / "ckpt" / rel), "--ckpt-every", str(every)]
            ckpt = [f"ckpt/{rel}"]
        out.append({
            "name": rel,
            "args": args,
            "outputs": [f"{rel}/final.json"],
            "copy": [rel],
            "clean": [rel],
            "purge": ckpt,
            "deps": list(first),
        })

    train("frozen", "frozen", 1, FAST)   # frozen 只评测（与本机 runs/fixedE/frozen 同样传 --steps 1）
    big = sides[-1]
    for hier in (True, False):
        rel = f"{root}/bench/{'hier' if hier else 'flat'}{big}"
        out.append({
            "name": rel,
            "args": ["-m", "slm.bench", "--data", data_dir, "--out", str(work / rel), "--arms", "shift_strict",
                     "--steps", "3" if SMOKE else "20", "--", *table(big, hier), *MEM, *FAST,
                     *(SMOKE_MODEL if SMOKE else [])],
            "outputs": [f"{rel}/bench_summary.json"],
            "copy": [rel],
            "clean": [rel],
            "deps": list(first),
        })
    first = [f"{root}/bench/hier{big}", f"{root}/bench/flat{big}"]   # 两种表都能放下、能跑，才开始训练

    modes = (("strict", "shift_strict"), ("oracle", "oracle"))
    for tag, arm in modes:                                    # 1、2：分级表
        for n in sides:
            train(f"{tag}-hier{n}-s{STEPS}", arm, STEPS, [*table(n, True), *MEM, *FAST])
    flat_order = [n for n in sides if n >= 128] + [n for n in sides if n < 128] if not SMOKE else list(sides)
    for n in flat_order:                                      # 3：单表
        for tag, arm in modes:
            train(f"{tag}-flat{n}-s{STEPS}", arm, STEPS, [*table(n, False), *MEM, *FAST])
    fixed = FIXED_E if not SMOKE else ((8, 6), (16, 24))
    for n, steps in fixed:                                    # 4：固定平均曝光
        train(f"strict-hier{n}-s{steps}", "shift_strict", steps, [*table(n, True), *MEM, *FAST])
    return out
