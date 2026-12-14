"""（已过时：W_q 现在总是可学习、门控是双看逐通道门，--learn-wq 已删除；留作记录。）
后续实验第一步：放开 W_q（--learn-wq）的短程路由闸门（给 colab/run_queue.py 用，--workers 1）。

问题：kill-test 的 W_q 冻结在随机初始化（2026-12-01 为修路由塌缩冻结：当时可学习的 W_q 把查询压到少数方向，
每一半有效秩 165 → 89 / 256）。现在有余弦打分 + 负载均衡辅助损失（权重 0.1）两层保险，放开 W_q 还会不会塌？

  learnwq/pytest → learnwq/short/oracle、learnwq/short/shift_strict（--learn-wq，其余设置与 kill-test 短程完全相同：
  500 步、学习率按完整长度的日程、同一个随机初始化、标量门控）→ learnwq/gate

闸门用 --report-only：不管过不过关都正常退出，好让 gate.json 复制到 Drive；结论看 gate.json 的 "ok"
（过关标准同 THRESHOLDS.json：覆盖率 ≥ 0.8、前 1% 占比 ≤ 0.10）。另外看查询有效秩（每一半，满秩 256）有没有掉，
以及评测 NLL，和冻结 W_q 的短程（killtest/short/oracle、shift_strict，同样 128 个评测窗口）直接对比。

非 smoke 时整条队列等 killtest/report-const 完成（同一个运行时里两条队列不抢 GPU），可以提前启动。
QUEUE_SMOKE=1：本机走通流程（冒烟数据、N=128²、10 步，不等 kill-test）。
"""

import os

ROOT = "learnwq"
ARMS = ("oracle", "shift_strict")
SHORT_ARGS = ["--stop-after", "500", "--eval-every", "100", "--eval-windows-periodic", "64",
              "--eval-windows", "128", "--save-dtype", "none"]

SMOKE = bool(os.environ.get("QUEUE_SMOKE"))
SMOKE_ARGS = ["--n-sub", "128", "--seq", "512", "--batch", "2", "--micro", "2", "--steps", "20",
              "--warmup", "5", "--log-every", "5", "--stop-after", "10", "--eval-every", "5",
              "--eval-windows-periodic", "8", "--eval-windows", "32", "--save-dtype", "none"]


def jobs(work, data):
    root = ROOT + ("-smoke" if SMOKE else "")
    data_dir = str(data / ("prepared-smoke" if SMOKE else "prepared"))
    wait = [] if SMOKE else [{"job": "killtest/report-const"}]
    out = [{
        "name": f"{root}/pytest",
        "args": ["-m", "pytest", "-q", "tests"],
        "stdout": f"{root}/pytest.txt",
        "outputs": [f"{root}/pytest.txt"],
        "copy": [f"{root}/pytest.txt"],
        "requires": wait,
    }]
    for arm in ARMS:
        rel = f"{root}/short/{arm}"
        out.append({
            "name": rel,
            "args": ["-m", "slm.train", "--arm", arm, "--data", data_dir, "--out", str(work / rel),
                     *(SMOKE_ARGS if SMOKE else SHORT_ARGS)],
            "outputs": [f"{rel}/final.json"],
            "copy": [rel],
            "clean": [rel],
            "deps": [f"{root}/pytest"],
        })
    out.append({
        "name": f"{root}/gate",
        "args": ["-m", "slm.gate", "--runs", *[str(work / root / "short" / a) for a in ARMS],
                 "--out", str(work / root / "short" / "gate.json"), "--report-only"],
        "outputs": [f"{root}/short/gate.json"],
        "copy": [f"{root}/short/gate.json"],
        "deps": [f"{root}/short/{a}" for a in ARMS],
    })
    return out
