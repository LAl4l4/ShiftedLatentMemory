# SLM 分级 PKM 过夜实验交接

先验证一个问题：同样训练 381 步、每次读 32 条，Strict 的分级表从 8² 扩到 256²，验证 NLL 能否持续下降？各档从头独立训练。已有的逐层置零消融只能说明训练好的模型用到了细层。

## 按顺序跑

在仓库根目录用 Git Bash。先查 GPU、队列日志和各组的 `final.json`，避免与正在跑的任务重复。参考 [run_hier_scale.sh](runs/fixedE/run_hier_scale.sh) 新建独立队列，补齐下表。现有脚本只覆盖部分 Strict 任务，最大到 128²，且会清理未完成的输出目录。

| 优先级 | 任务 | 需要补的边长 n | 训练步数 |
|---|---|---|---|
| 1 | Hier Strict | 8、16、32、128、256 | 各 381 |
| 2 | Hier Oracle | 8、16、32、128、256 | 各 381 |
| 3 | Flat Strict 和 Flat Oracle | 128、256 | 各 381 |
| 4 | Hier Strict，固定平均曝光 | 8、16、32、128、256 | 依次 6、24、95、1524、6096 |

复用两种模式已有的 Hier-64（hlr1，381 步）和 Flat 8–64。若已有 128² 的 1525 步结果，直接复用并标注实际步数。固定曝光按 `E = steps × 8192 × 32 / n² ≈ 24400`，只约束叶子槽平均读取次数。训练量也会增加，优先用第 1–3 组判断容量效果。

## 运行细节

- 沿用脚本里的 Pile、seed 42、bf16、Rowwise Adagrad、attn_sink 和每层 value LR 0.1。Strict 用 `--arm shift_strict`，Oracle 用 `--arm oracle`，把脚本里写死的 arm 移到每组参数中。
- Hier 的 `--hier-sides` 只列父层。8² 用 `--n-sub 8 --hier-sides 1`，256² 用 `--n-sub 256 --hier-sides 1,8,16,32,64,128`。Flat 省略该参数。每组 warmup 为 `min(200, steps // 5)`。
- 单卡串行，保留 `--max-gpu-gb 6.5`、11 GB 看门狗和每 100 步存档。已完成跳过，中断后保留 `runs/fixedE/ckpt/<组名>`，将未完成输出另存，用相同参数和存档目录续跑。检查日志中的 `resumed from checkpoint`。
- 本机 128²、256² 短测每步 1.42、1.49 秒，峰值 5.37、5.88 GB。完整队列约 6.5 小时，含估算评测时间。时间紧先保第 1 组。

## 交付

扩展 [compare.py](runs/fixedE/compare.py) 的容量列表，更新 [REPORT.md](runs/fixedE/REPORT.md)。按同一批 1955 个窗口画出固定 381 步的四条曲线，固定曝光另列。报告相邻档 NLL 差、配对 95% 区间及去掉前 32 个位置后的结果。明确写出 64² → 128² → 256² 哪一步改善或退化，单个 seed 的区间只反映评测抽样误差。
