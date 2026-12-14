"""kill-test 的任务队列（给 colab/run_queue.py 用），配合 --workers 1 串行跑。

顺序：
  pytest（含防泄漏测试）→ bench（每组 20 步量吞吐和峰值显存，估每组耗时）
  → 短程：四个记忆组各跑 500 步（学习率按完整长度的日程走，只是提前停下）→ 路由闸门
  → frozen → oracle → shift_strict → shift_rescore → lora → report（五个核心组）
  → shift_rescore_sum（第 6 组）→ report-final
  → const_bias（N=1 零检索对照，2026-12-09 加入）→ report-const
已经跑完的任务（Drive 上有完成标记）重启队列时会跳过，所以在原来的 work 目录上续跑只会跑 const_bias 和 report-const。
记忆组的完整运行依赖闸门：短程里路由没稳住（覆盖率 < 80% 或前 1% 占比 > 10%）就不启动，
frozen 和 lora 不受影响照常跑。
所有组同一份数据、同一个数据顺序（seed 42）、同样的步数（1 epoch = 40M token）、同一批评测窗口；
记忆组用同一个随机初始化（同一个冻结的 W_q）和同一个负载均衡辅助损失权重（train.py 默认 0.1）。

QUEUE_SMOKE=1：数据换成 data/prepared-smoke，N=128²、序列 512、每组 20 步（短程 10 步），闸门只报告不拦，
用来在本机走通整条流程。
"""

import os

ROOT = "killtest"
CORE = ("frozen", "oracle", "shift_strict", "shift_rescore", "lora")
EXTRA = ("shift_rescore_sum",)
CONTROL = ("const_bias",)   # 不查表、只加一个领域偏置向量的对照；报告用它当 Base 扣掉这部分收益
MEMORY = ("oracle", "shift_strict", "shift_rescore", "shift_rescore_sum")
GATES = {"gate-core": ("oracle", "shift_strict", "shift_rescore"), "gate-6": ("oracle", "shift_rescore_sum")}
GATE_OF = {"oracle": "gate-core", "shift_strict": "gate-core", "shift_rescore": "gate-core", "shift_rescore_sum": "gate-6"}
ARM_ARGS = {"lora": ["--micro", "4"]}   # LoRA 要存全部 28 层激活：L4 上 micro 4 × 累积 2，有效 batch 不变
SHORT_ARGS = ["--stop-after", "500", "--eval-every", "100", "--eval-windows-periodic", "64", "--eval-windows", "128",
              "--save-dtype", "none"]

SMOKE = bool(os.environ.get("QUEUE_SMOKE"))
SMOKE_MODEL = ["--n-sub", "128", "--seq", "512", "--batch", "2", "--micro", "2"]
SMOKE_TRAIN = [*SMOKE_MODEL, "--steps", "20", "--warmup", "5", "--log-every", "5", "--eval-every", "10",
               "--eval-windows-periodic", "8", "--eval-windows", "32"]
SMOKE_SHORT = [*SMOKE_TRAIN, "--stop-after", "10", "--eval-every", "5", "--save-dtype", "none"]


def jobs(work, data):
    root = ROOT + ("-smoke" if SMOKE else "")
    data_dir = str(data / ("prepared-smoke" if SMOKE else "prepared"))
    out = [{
        "name": "pytest",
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
        "deps": ["pytest"],
    }]

    def train(arm, sub="", extra=(), deps=("pytest",)):
        rel = f"{root}/{sub}{arm}"
        out.append({
            "name": rel,
            "args": ["-m", "slm.train", "--arm", arm, "--data", data_dir, "--out", str(work / rel), *extra],
            "outputs": [f"{rel}/final.json"],
            "copy": [rel],
            "clean": [rel],
            "deps": list(deps),
        })

    for arm in MEMORY:   # 短程：和完整运行同样的设置与学习率日程，只是提前停下
        train(arm, "short/", SMOKE_SHORT if SMOKE else [*ARM_ARGS.get(arm, []), *SHORT_ARGS])
    for gate, arms in GATES.items():
        out.append({
            "name": f"{root}/{gate}",
            "args": ["-m", "slm.gate", "--runs", *[str(work / root / "short" / a) for a in arms],
                     "--out", str(work / root / "short" / f"{gate}.json"), *(["--report-only"] if SMOKE else [])],
            "outputs": [f"{root}/short/{gate}.json"],
            "copy": [f"{root}/short/{gate}.json"],
            "deps": [f"{root}/short/{a}" for a in arms],
        })

    def full(arm):
        deps = ["pytest", f"{root}/{GATE_OF[arm]}"] if arm in GATE_OF else ["pytest"]
        train(arm, "", SMOKE_TRAIN if SMOKE else ARM_ARGS.get(arm, []), deps)

    def report(name, arms):
        out.append({
            "name": f"{root}/{name}",
            "args": ["-m", "slm.report", "--root", str(work / root), "--require", *arms],
            "outputs": [f"{root}/report.md"],
            "copy": [f"{root}/report.md", f"{root}/report.json"],
            "deps": [f"{root}/{a}" for a in arms],
        })

    for arm in CORE:
        full(arm)
    report("report", CORE)
    for arm in EXTRA:
        full(arm)
    report("report-final", CORE + EXTRA)
    for arm in CONTROL:
        full(arm)
    report("report-const", CORE + EXTRA + CONTROL)
    return out
