"""多领域语料（Pile 无版权版，50M token 训练 / 2M token 评测，领域按原始比例）上的 kill-test 队列，--workers 1 串行。

为什么：PubMed 上 const_bias（N=1）就拿走了 Oracle 收益的 57%。换成 17 个领域混合的语料，看去掉常数偏置之后
shift_strict 还能保留多少。只跑 strict（2026-12-09 定下的后续载体）；rescore 两组不再跑，LoRA 也不跑。

  pytest → pile/bench → 短程 oracle、shift_strict（500 步，学习率按完整长度的日程）→ pile/gate
  → frozen → const_bias → oracle → shift_strict → pile/report（含按领域拆分）

记忆组完整运行依赖闸门（覆盖率 ≥ 80%、前 1% 占比 ≤ 10%）；frozen、const_bias 不受影响。
所有组同一份数据、同一数据顺序（seed 42）、同样步数（1 epoch）、同一批评测窗口、同一个随机初始化。

QUEUE_SMOKE=1：本机走通流程（N=128²、序列 512、20 步），数据仍用 prepared-pile。
"""

import os

ROOT = "pile"
DATA = "prepared-pile"
ARMS = ("frozen", "const_bias", "oracle", "shift_strict")
MEMORY = ("oracle", "shift_strict")
SHORT_ARGS = ["--stop-after", "500", "--eval-every", "100", "--eval-windows-periodic", "64", "--eval-windows", "128",
              "--save-dtype", "none"]

SMOKE = bool(os.environ.get("QUEUE_SMOKE"))
SMOKE_MODEL = ["--n-sub", "128", "--seq", "512", "--batch", "2", "--micro", "2"]
SMOKE_TRAIN = [*SMOKE_MODEL, "--steps", "20", "--warmup", "5", "--log-every", "5", "--eval-every", "10",
               "--eval-windows-periodic", "8", "--eval-windows", "32"]
SMOKE_SHORT = [*SMOKE_TRAIN, "--stop-after", "10", "--eval-every", "5", "--save-dtype", "none"]


CKPT_EVERY = "1000"   # 约 22 分钟（L4）；中途存档写到 Drive，掉线换运行时后从最新存档接着跑


def jobs(work, data, mirror=None):
    root = ROOT + ("-smoke" if SMOKE else "")
    data_dir = str(data / DATA)
    out = [{
        "name": f"{root}/pytest",
        "args": ["-m", "pytest", "-q", "tests"],
        "stdout": f"{root}/pytest.txt",
        "outputs": [f"{root}/pytest.txt"],
        "copy": [f"{root}/pytest.txt"],
    }, {
        "name": f"{root}/bench",
        "args": ["-m", "slm.bench", "--data", data_dir, "--out", str(work / root / "bench"),
                 "--steps", "3" if SMOKE else "20", *(["--", *SMOKE_MODEL] if SMOKE else [])],
        "outputs": [f"{root}/bench/bench_summary.json"],
        "copy": [f"{root}/bench"],
        "clean": [f"{root}/bench"],
        "deps": [f"{root}/pytest"],
    }]

    def train(arm, sub, extra, deps):
        rel = f"{root}/{sub}{arm}"
        ckpt = []
        if mirror is not None and not sub:   # 完整运行才存档（短程 500 步约 11 分钟，不值得）
            ckpt = ["--ckpt-dir", str(mirror / "ckpt" / rel), "--ckpt-every", "10" if SMOKE else CKPT_EVERY]
        out.append({
            "name": rel,
            "args": ["-m", "slm.train", "--arm", arm, "--data", data_dir, "--out", str(work / rel), *extra, *ckpt],
            "outputs": [f"{rel}/final.json"],
            "copy": [rel],
            "clean": [rel],
            "deps": list(deps),
        })

    for arm in MEMORY:
        train(arm, "short/", SMOKE_SHORT if SMOKE else SHORT_ARGS, [f"{root}/pytest"])
    out.append({
        "name": f"{root}/gate",
        "args": ["-m", "slm.gate", "--runs", *[str(work / root / "short" / a) for a in MEMORY],
                 "--out", str(work / root / "short" / "gate.json"), *(["--report-only"] if SMOKE else [])],
        "outputs": [f"{root}/short/gate.json"],
        "copy": [f"{root}/short/gate.json"],
        "deps": [f"{root}/short/{a}" for a in MEMORY],
    })
    for arm in ARMS:
        deps = [f"{root}/pytest"] + ([f"{root}/gate"] if arm in MEMORY else [])
        train(arm, "", SMOKE_TRAIN if SMOKE else [], deps)
    out.append({
        "name": f"{root}/report",
        "args": ["-m", "slm.report", "--root", str(work / root), "--require", *ARMS, "--data", data_dir],
        "outputs": [f"{root}/report.md"],
        "copy": [f"{root}/report.md", f"{root}/report.json"],
        "deps": [f"{root}/{a}" for a in ARMS],
    })
    return out
