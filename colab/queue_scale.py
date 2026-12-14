"""扫 N：shift_strict 的收益随记忆表大小 N = n_sub² 怎么变（Pile 无版权版，与 queue_pile 同一份数据和评测窗口），--workers 1 串行。

为什么：strict 是后续要放 SSD 的载体，下一个问题是可扩展性——表越大收益是否越多。表一大，稠密 AdamW + fp32 的
value 表放不下（1024² 约 17 GB），所以 value 表一律用稀疏 RowwiseAdagrad + bf16 存储（学习率在本机 512²、500 步上
和稠密 Adam 对比后选定，见 runs/sparse500 和 README）。只跑 strict（oracle 不能放 SSD，不比）；frozen 只做评测、几分钟。
读出用 attn_sink（仿 Lngram v2 的注意力读出 + 零值 sink）+ 双看逐通道门（用户 2026-12-12 选定）。

两个训练量（N × D 网格，2026-12-12 选定）：
  - 1 epoch（约 6103 步，约 5000 万 token）：strict-n{N}
  - 1/4 epoch（约 1526 步，学习率日程按这个长度重排，不是截取 1 epoch 的中间点）：strict-n{N}-q
每个训练量内部比 = 固定总 token；相邻 N 差 4 倍，所以 n{N}-q 与 n{2N}（n_sub 翻倍）的每行平均读取次数相同，
是"固定 token / 参数比"的对角比较（scale_report 里单列）。

  pytest → bench（每个 N 量 20 步吞吐和显存；某个 N 放不下，只有它那两组不跑）
  → frozen → 1 epoch：n512 → n2048 → n1024 → n256 → 1/4 epoch：同样顺序 → scale_report

先跑 512²（能和以前的结果对上），再跑最大的 2048²（最可能出问题、信息量最大）。
所有组同一份数据、同一数据顺序（seed 42）、同一批评测窗口；1/4 epoch 组读的是 1 epoch 组数据顺序的前 1/4。
完整运行每 1000 步（L4 上约 20 分钟）存档到 Drive 的 mirror/ckpt/<任务名>，任务完成后删掉存档
（2048² 一份存档约 8 GB，两个槽位写入时最多约 16 GB）。中途评测每 500 步一次（前 128 个窗口），看曲线末端斜率。

训练用融合 CE（--fused-ce）和逐层 torch.compile（--compile），本机实测每步 1.88 → 1.21 s；数值只差 bf16 舍入级别。
ROOT 叫 scale-attn-fast：Drive 上有旧的 softmax 版 scale（可能）和 12-12 晚上中途停掉的 scale-attn（未提速版），
都不能被当成已完成跳过，也不能拿它们的存档续跑。

QUEUE_SMOKE=1：本机走通流程（N=32²、64²，序列 512，20 步 / 5 步）。
"""

import os

ROOT = "scale-attn-fast"
DATA = "prepared-pile"
N_SUBS = (512, 2048, 1024, 256)         # 跑的顺序
VALUE_LR = "0.1"                       # runs/sparse500：512²、500 步上 0.003–0.3 里选定（见 README）
SPARSE = ["--value-optim", "rowwise_adagrad", "--value-dtype", "bf16", "--value-lr", VALUE_LR]
READOUT = ["--readout", "attn_sink"]   # 门默认开着（不传 --no-gate）
FAST = ["--fused-ce", "--compile"]     # 融合 CE + 逐层 torch.compile：本机实测 1.55×（INFRA_NOTES.md 第 2 节）
MEM = [*SPARSE, *READOUT, *FAST]
CKPT_EVERY = "1000"
EVAL_EVERY = "500"
# 训练量：后缀 → 额外参数（放在最后，覆盖前面的 --steps / --epochs）
BUDGETS = (("", ["--epochs", "1"]), ("-q", ["--epochs", "0.25"]))

SMOKE = bool(os.environ.get("QUEUE_SMOKE"))
SMOKE_N_SUBS = (32, 64)
SMOKE_MODEL = ["--seq", "512", "--batch", "2", "--micro", "2", "--max-gpu-gb", "6.5"]
SMOKE_TRAIN = [*SMOKE_MODEL, "--warmup", "5", "--log-every", "5", "--eval-every", "10",
               "--eval-windows-periodic", "8", "--eval-windows", "32"]
SMOKE_BUDGETS = (("", ["--steps", "20"]), ("-q", ["--steps", "5"]))   # 比例 4，让报告的对角比较也走一遍


def jobs(work, data, mirror=None):
    root = ROOT + ("-smoke" if SMOKE else "")
    data_dir = str(data / DATA)
    n_subs = SMOKE_N_SUBS if SMOKE else N_SUBS
    budgets = SMOKE_BUDGETS if SMOKE else BUDGETS
    out = [{
        "name": f"{root}/pytest",
        "args": ["-m", "pytest", "-q", "tests"],
        "stdout": f"{root}/pytest.txt",
        "outputs": [f"{root}/pytest.txt"],
        "copy": [f"{root}/pytest.txt"],
    }]
    for n in n_subs:
        rel = f"{root}/bench/n{n}"
        out.append({
            "name": rel,
            "args": ["-m", "slm.bench", "--data", data_dir, "--out", str(work / rel), "--arms", "shift_strict",
                     "--steps", "3" if SMOKE else "20", "--", "--n-sub", str(n), *MEM,
                     *(SMOKE_MODEL if SMOKE else [])],
            "outputs": [f"{rel}/bench_summary.json"],
            "copy": [rel],
            "clean": [rel],
            "deps": [f"{root}/pytest"],
        })

    def train(name, arm, extra, deps):
        rel = f"{root}/{name}"
        ckpt = []
        if mirror is not None and arm != "frozen":
            ckpt = ["--ckpt-dir", str(mirror / "ckpt" / rel), "--ckpt-every", "10" if SMOKE else CKPT_EVERY]
        out.append({
            "name": rel,
            "args": ["-m", "slm.train", "--arm", arm, "--data", data_dir, "--out", str(work / rel), *extra, *ckpt],
            "outputs": [f"{rel}/final.json"],
            "copy": [rel],
            "clean": [rel],
            "purge": [f"ckpt/{rel}"] if ckpt else [],   # 完成标记写好后删掉 Drive 上的存档
            "deps": list(deps),
        })

    base = SMOKE_TRAIN if SMOKE else ["--eval-every", EVAL_EVERY]
    train("frozen", "frozen", [*base, *budgets[0][1]], [f"{root}/pytest"])
    names = ["frozen"]
    for suffix, budget in budgets:
        for n in n_subs:
            name = f"strict-n{n}{suffix}"
            train(name, "shift_strict", [*base, "--n-sub", str(n), *MEM, *budget], [f"{root}/bench/n{n}"])
            names.append(name)
    out.append({
        "name": f"{root}/report",
        "args": ["-m", "slm.scale_report", "--root", str(work / root), "--require", *names],
        "outputs": [f"{root}/scale_report.md"],
        "copy": [f"{root}/scale_report.md", f"{root}/scale_report.json"],
        "deps": [f"{root}/{a}" for a in names],
    })
    return out
