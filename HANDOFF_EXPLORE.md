# Claude 实验交接｜低权重记忆的预取梯度补偿

请直接在 `D:\Code\ShiftedLatentMemory` 实现、测试并报告下面的实验。先读根目录 `AGENTS.md`。先做本地验证，保留旧实验和正在运行的任务，所有新结果放到独立的 `runs/route_comp500/` 下。本文是实验计划，A/B/C/D 尚未执行。

## 要回答的问题

一条记忆进入候选集后，如果注意力很小，它对预取打分的梯度也通常很小。能否在前向保持正常读出的同时，反向适度提高低权重候选对预取器的影响，降低**关闭探索后的验证集 NLL**？随机增加候选与梯度补偿是否互相增强？

补偿只影响已读到的行。局部梯度只能估计小幅增加某条权重的效果，无法保证大幅提高其排名一定有益。补偿还可能放大噪声。请保留负结果。

## 实验矩阵与执行顺序

固定 `shift_strict + attn_sink`，保留双看逐通道门。所有组每个有效位置只读取 32 行 Value。先跑 A、C 验证补偿，再跑 B、D 隔离探索效应。

| 组 | 训练候选 | β | 关键比较 |
|---|---|---:|---|
| A | 正常 Top-32 | 0 | 同版代码的基线 |
| C | 正常 Top-32 | 0.5 | C−A，单独补偿 |
| B | Top-28 加 4 条抽样 | 0 | B−A，单独探索 |
| D | Top-28 加 4 条抽样 | 0.5 | D−B，探索条件下的补偿 |

β、上限、抽样范围均为首轮建议值。第一轮不要边看验证结果边调参。评测一律用确定性 Top-32。新开关默认关闭，其他模式保持原行为。

## 1. 只补偿预取打分路径

代码入口在 `slm/memory.py` 的 `ProductKeyMemory.forward`、`topk_product` 和 `attn_sink_read`。新参数从 `slm/train.py` 经 `slm/model.py` 传入，写入 config 和续跑指纹。建议 CLI 为 `--route-grad-beta 0`、`--route-grad-cap 32`、`--explore-k 0`、`--explore-pool 128`。检查参数范围，非支持组合开启实验时明确报错。

现有读出将 `s - max(s).detach()` 广播到每个头，拼上一个零值 Sink 后做 softmax。令 `p[a,j]` 为含 Sink 归一化后的真实行权重，`G[a,j]` 为损失对该头真实行 logit 的原始梯度。对每个有效 token，建议用以下规则。

```text
G[a,j] = p[a,j] * dot(dL/dm[a], V[j,a] - m[a])
gain   = min(32, (p.detach() + 1e-8)^(-β))
u[j]   = sum_a G[a,j]
v[j]   = sum_a (gain[a,j] * G[a,j])
v_adj  = v * ||u||₂ / ||v||₂
```

- 只在真实行计算增益，按头补偿后再求和。不要拿函数返回的头平均权重近似。FP32 下沿候选维匹配每个 token 的打分梯度范数，零范数或接近零时回退到 `u`，β=0 直接走原实现。32 是归一化前的增益上限。记录实际范数与裁剪率，打分处等范数仍可能改变参数梯度范数。
- 只把 `v_adj` 传给预取的 `w_q.weight` 和 `keys`。让 `log_temp` 继续收到 `u` 对应的原始梯度。Value、`w_qa`、`w_ka`、Sink、门控、负载均衡及谱熵都沿用原反向。不要给整块 logits、softmax 输出或共享参数挂全局缩放钩子。
- 一种实现是自定义 autograd 加法，输入为注意力项、选中行的未乘温度余弦和 `c`、`log_temp` 和 Sink。前向保持原打分及 detach 最大值的语义。反向收到各头 logit 梯度后，注意力与 Sink 原样返回，给 `c` 返回 `τ * v_adj`，给 `log_temp` 返回 `sum(u * s)`。可直接复用前向的打分数值以避免浮点运算顺序改变排序。若自定义函数包含 softmax，先按原始含 Sink 的完整 softmax 求出 logit 梯度。
- 这是有意调整的反向规则。用显式公式核对，常规数值 gradcheck 只适用于未补偿路径。β=1 的理想消权仅适用于无截断、无 ε、未重标定的推导。

## 2. 训练期探索

- 仅在训练且 `explore_k=4` 时，根据上一位置查询求精确 Top-128。取前 28 条，再从第 29 至 128 名均匀无放回抽 4 条。保留抽中行的原始可导分数。第 0 位仍零注入并排除在统计之外。索引绝不能用当前 `h_t`。
- 当前 `topk_product` 两半各截到 32。要获得精确 Top-128，扩大两半候选上限到 `min(128, n_sub)`，再对组合取前 128。按 token 分块控制显存，在无梯度下选索引后从可导分数 gather。仅对最后 32 行读取 Value。池大小不得超过总行数。
- B、D 用独立可复现的抽样随机流，避免干扰数据顺序和 bf16 随机舍入。可由 seed、全局步、累积微步确定抽样，或单独保存和恢复生成器状态。评测、校准和诊断不消耗探索随机数。负载均衡仍按实际选中行计数。

## 3. 跑训练前先验收

参考 `tests/test_readout.py`、`tests/test_memory.py`、`tests/test_leakage.py`、`tests/test_sparse.py`，补齐以下测试。运行 `D:\Code\venv313\Scripts\python.exe -m pytest -q` 并报告通过、跳过和失败项。

1. **同权重同输入**。A/C 前向、索引、权重和 NLL 一致，B/D 在固定抽样时也一致。默认关闭与旧实现的前向和梯度一致。
2. **梯度隔离**。随机化原本零初始化的 `w_qa`，让不同头的权重确实不同。逐项核对补偿公式与方向。在优化器更新和全局裁剪前比较参数梯度，只有预取 W_q 和子键应发生预期变化。单独验证两个辅助损失梯度未被缩放。覆盖极小概率、零梯度、Sink 占优、稀疏 bf16 Value，检查 NaN/Inf。
3. **构造可解释的小例子**。固定候选和 Value，令低权重 D 沿降低损失的方向优于均值，检查 D 相对其他行的打分梯度占比上升。再令 D 有害，检查方向反转。另测 D 未入选时补偿不会凭空给该 Value 行梯度。
4. **抽样与时序**。小表与全枚举核对 Top-128，检查 32 行唯一、范围、固定种子复现。固定随机流后修改当前位置输入，当前位置的预取索引与此前输出必须不变。评测时相同参数的四组应完全一致。
5. **短跑与续跑**。先做小规模 smoke test。D 组用相同配置比较连续运行和真实中断后重启，例如同为 8 步，`--log-every 1 --ckpt-every 4`，在第 4 步存档完成后中断测试进程。核对下一批数据、抽样索引、参数、优化器、步数、RNG、非计时日志和最终 NLL。不要通过改变 `--stop-after` 模拟中断，该参数进入续跑指纹。检查新增参数不会让旧默认任务的存档无故失效。

## 4. 本地短程实验

复用 `runs/readout500/attn-gate/config.json` 的设置及 `runs/readout500/run.sh` 中的本机保护。历史 `attn-gate/final.json` 记录 NLL 2.13808、覆盖率 92.46%、前 1% 占比 7.21%，仅作复现检查。请在新目录重跑 A。

以下为实现新参数后的 PowerShell 调用示例。每组使用独立输出目录与日志前缀，串行执行，失败先定位原因。

```powershell
$py = 'D:\Code\venv313\Scripts\python.exe'
$root = 'runs/route_comp500'
New-Item -ItemType Directory -Force -Path $root | Out-Null
$common = @(
  '--arm','shift_strict','--readout','attn_sink','--data','data/prepared-pile',
  '--n-sub','512','--d-q','512','--topk','32','--seed','42',
  '--value-optim','rowwise_adagrad','--value-dtype','bf16','--value-lr','0.1',
  '--balance-weight','0.1','--entropy-weight','0.1','--batch','8','--micro','2',
  '--stop-after','500','--eval-every','100','--eval-windows-periodic','64',
  '--eval-windows','128','--save-dtype','none','--max-gpu-gb','6.5',
  '--route-grad-cap','32','--explore-pool','128'
)
# A 示例。C、B、D 按矩阵修改组名、β 和 explore-k。
& $py runs/readout500/watchdog.py "$root/A" 11 '--' @common --route-grad-beta 0 --explore-k 0 --out "$root/A"
```

保留完整训练日程的前 500 步，不要改成 `--steps 500`。检查数据哈希、初始权重、学习率曲线和评测窗口对齐。若需降低 micro batch，保持有效 batch 一致，并用统一设置重跑可比组。

## 5. 报告与判读

把代码改动、复现命令、测试记录、四组结果和结论写到 `runs/route_comp500/REPORT.md`。明确写出未完成项及原因。

- **主指标**为统一 Top-32 评测的 NLL，差值越负越好。报告 C−A、B−A、D−B、D−A 和交互项 (D−B)−(C−A)。使用同一批 `eval_windows.npy` 做配对 bootstrap 95% 区间，按窗口重采样并用损失总和除以 token 总数。单 seed 区间仅反映评测抽样波动。没有配套 Oracle 与 Base 时不要计算保留率。
- **路由健康**沿用 `THRESHOLDS.json`，固定 32 个诊断窗口，覆盖率 ≥80%，前 1% 读取占比 ≤10%。同时报告查询有效秩、τ、Sink 占比、Top-1 权重、梯度范数与裁剪率、吞吐和峰值显存。
- **机制验证**按原始头权重分桶记录补偿前后梯度幅度和增益触顶率。B、D 记录探索行总注意力质量。固定一小批训练上下文，在第 100 步记录抽到且原排名 >32 的行，第 500 步对相同上下文做无探索 Top-32，统计入选率。以同上下文、相近初始排名的未抽中行作参照，避免把原本第 29～32 名算成新发现。诊断不得影响训练随机流，探针记录需能续跑。
- 若梯度变化明显但 NLL 没有可靠改善，按证据写成“机制生效，收益尚未证实”。若有积极信号，建议再以配对多 seed 验证。

## Colab 约束

本轮优先本地。若后续上 Colab，遵守 `AGENTS.md`，复用 `slm/train.py` 的双槽原子存档和队列自动续跑。每组存到 Google Drive 的队列 mirror 独立目录，按实际步速设置约 20 分钟一次的间隔，步数取 `--log-every` 的倍数。保存可训练参数、缓冲区、全部优化器、已完成步数、数据位置、全部 RNG、日志和新增诊断状态。重启自动恢复最新有效槽，损坏时回退。打包上传前必须先在本地通过中断续跑对照。
