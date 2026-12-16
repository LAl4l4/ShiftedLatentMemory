# Shifted Latent Memory

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25298843.svg)](https://doi.org/10.5281/zenodo.25298843)

Qiran Li (2026). [**Shifted Latent Memory: Scaling Product-Key Lookup One Token Ahead**](https://doi.org/10.5281/zenodo.25298844). Zenodo 预印本。

[论文 PDF](output/pdf/Li-2026-Shifted-Latent-Memory-v1.2.pdf) · [统计复算说明](paper/v1.2/README.md) · [论文源码与分析材料 ZIP](output/pdf/Li-2026-Shifted-Latent-Memory-v1.2-source.zip)

SLM 用前一个 token 的隐状态选出记忆行，再用当前隐状态为这些行分配权重。论文研究提前选择能保留多少预测收益，以及每次读取 32 行时，扩大记忆表能否进一步改善预测。

## 引用

引用本文实验结果时，请使用本次发布的版本 DOI。页首徽章链接到最新版本。

```bibtex
@misc{li2026shifted,
  author    = {Li, Qiran},
  title     = {{Shifted Latent Memory: Scaling Product-Key Lookup One Token Ahead}},
  year      = {2026},
  publisher = {Zenodo},
  note      = {Preprint},
  doi       = {10.5281/zenodo.25298844},
  url       = {https://doi.org/10.5281/zenodo.25298844}
}
```

## 早期探索实验（最小 kill-test）

以下记录的是早期 PubMed 实验。预印本采用不同的语料、读取机制和训练预算，论文结果及复算方法见 [v1.2 分析材料](paper/v1.2/)。

想法见 [IDEA.md](IDEA.md)。本阶段只回答一个问题：**用隐状态查询的记忆模块，把查询往前错开一步之后，它原本的收益还能保留多少？**
分桶、SSD 卸载、Engram 都不在本阶段。

## 设计

- 底座：冻结 `Qwen/Qwen3-0.6B-Base`（revision `da87bfb`，28 层，hidden 1024），bf16。
- 记忆：PKM 式 product-key，N = 512² = 262,144 条，top-k = 32，query 维度 512（两半各 256），value 维度 1024。
  插在**第 14 层输入处**：q 从第 14 层的输入 h 计算（注入之前，所以训练时没有层内循环），再把 h + α·m 交给第 14 层。
  α = σ(RMSNorm(h_t)·RMSNorm(m)/√d)，所有组都用当前位置的 h_t。梯度经 softmax 权重传回子键（W_q 冻结，见下），
  top-k 选择本身不可导。
- 查询标准化（2026-12-01 加入）：**q = W_q · ((RMSNorm(h) − μ) / σ)**。第 14 层残差流有巨大激活通道（第 35 维 |h| 均值 33.8，
  中位通道 0.63），不标准化时所有查询选到同一小撮条目：N=512² 初始化时覆盖率 0.180、前 1% 条目占 69% 的读取。
  这会让错开一步"看上去不亏"，kill-test 假通过。μ、σ 在 64 个均匀间隔的训练窗口（65,536 token）上一次算好、固定为 buffer
  （等价于 Lample et al. 2019 对 query 的 BatchNorm，但不用批统计量 / EMA：那会让 q_{t-1} 间接依赖 h_t）。
  查询路径的 RMSNorm 权重固定为 1。标准化后初始化覆盖率 0.865、前 1% 占比 0.083、熵 0.959。
- 训练中的路由塌缩（2026-12-01 发现并修复）：只做标准化时，N=256² 训练 100 步内前 1% 占比就从 0.05 回升到 0.45，
  300 步后 Oracle 覆盖率 0.28、前 1% 占比 0.50。原因：主因是 W_q 把 query 压到少数方向（每半有效秩 165 → 89 / 256），
  次因是少数子键模长变大（被选最多的 8 个子键模长 0.73，中位 0.58）。处理（按"先简单后复杂"）：
  - **余弦打分**：q 的两半和子键都做 L2 归一化，乘一个可学习的标量温度 τ（初始 10）。top-k 对 τ 不变，τ 只管 softmax 锐度。
  - **W_q 冻结在随机初始化**。所有记忆组用同一个 W_q（构造记忆前重设 seed；报告核对各组 W_q 的哈希）。
    可训练的只剩子键、value、τ 和门控的两个 RMSNorm 权重。`--learn-wq` 可恢复可学习的 W_q。
  - 冻结版仍塌缩（N=256²，400 步：Oracle 前 1% 占比 0.05 → 0.08 → 0.16 → 0.20 → 0.21，一直在涨；
    W_q 和底座都冻结时查询分布固定，只剩子键方向往查询密集处聚）⇒ 加 **MoE 式负载均衡辅助损失**
    （Switch Transformer 的形式）：每一半 n_sub · Σ_i f_i · P_i 再平均，均匀时 = 1。f_i 是这批真正读取的条目里
    用到子键 i 的比例（硬计数），P_i 是做选择的那组打分（shift 组是 q_{t-1} 的打分）在全部子键上的 softmax 平均（可导）；
    τ 在里面取 detach，辅助损失只推子键。只在训练时加进 loss，不改前向输出（防泄漏测试在开着它的训练模式下也跑）。
    权重从 0.01 试起（`--balance-weight`）：

    | 权重 | 最终 NLL | 覆盖率 | 前 1% 占比 | 中途 100 → 200 → 300 步 | 相邻重合率 |
    |---|---|---|---|---|---|
    | 0 | 2.1690 | 0.929 | 0.213 ✗ | 0.08 → 0.16 → 0.20 | 0.099 |
    | 0.01 | 2.1688 | 0.997 | 0.089 | 0.06 → 0.10 → 0.10（停住，但贴着 0.10） | 0.051 |
    | **0.1（默认）** | 2.1695 | 0.999 | 0.056 | 0.04 → 0.06 → 0.06 | 0.032 |

    （本机 Oracle，N=256²，学习率按 4,882 步的日程，第 400 步停。）同样设置下 shift_strict 在 0.1 时：覆盖率 0.999、
    前 1% 占比 0.058、相邻重合率 0.030，闸门通过；NLL 2.1744 → 2.1760（Oracle 只是 2.1690 → 2.1695，
    所以 400 步时 Oracle 与 strict 的差距从 0.0054 变成 0.0065，在 13 万 token 的评测噪声量级）。
    选 0.1 是为了留余量：N=512² 时初始化的前 1% 占比
    就已是 0.079（覆盖率 0.880）。所有记忆组同一个权重，报告和闸门会核对。若还不够，下一步是死键复活（尚未实现）。
- 路由过关标准（写在 THRESHOLDS.json）：训练结束时 Oracle 和 Shifted 组的覆盖率都 ≥ 80%、
  前 1% 条目读取占比都 ≤ 10%；不过关的组合保留率一律不算数。Colab 队列先跑短程（每个记忆组 500 步，
  学习率按完整长度的日程走、只是提前停下），路由闸门 `slm/gate.py` 通过后才跑完整长度的记忆组。
- 路由诊断（每次运行都有，写进报告）：覆盖率、前 1% 条目读取占比、使用分布熵——初始化时测一次（含不标准化的对照），
  训练中每 25 步看训练批次、每 1000 步在固定的 32 个评测窗口上再测，最后再测一次；另记每一半子键的边际读取
  （前 1% 子键占比，均匀约 0.01），区分塌缩来自个别子键还是 (i, j) 组合；

  以及相邻重合率 = topk(q_{t-1}) 与 topk(q_t) 的重合比例。**Oracle 的相邻重合率和保留率并列报告**：它高时保留率没有意义。
- 六组（同一份数据、同一数据顺序、同样步数、同一批评测窗口）：

| 组 | 索引来自 | 权重来自 | 训练什么 |
|---|---|---|---|
| `frozen` | – | – | 不训练，只评测 |
| `lora` | – | – | r=64、α=128，28 层的 q/k/v/o/gate/up/down，lr 2e-4 |
| `oracle` | q_t | q_t | 子键 + value + τ + 门控（W_q 冻结），lr 1e-3，负载均衡辅助损失权重 0.1 |
| `shift_strict` | q_{t-1} | q_{t-1} | 同上 |
| `shift_rescore` | q_{t-1} | q_t（同一批 k 条重算） | 同上 |
| `shift_rescore_sum`（第 6 组） | q_{t-1} | s(q_{t-1}) + s(q_t) | 同上；q_{t-1} 一侧的打分也给子键梯度 |
| `const_bias`（对照，2026-12-09 加入） | – | – | N=1：所有位置注入同一个可训练向量 v，门控同上；只有 v + 门控两个 RMSNorm（3,072 参数），lr 1e-3 |

  const_bias（C）回答"记忆组的收益里有多少不需要查表、只是往第 14 层加一个 PubMed 领域偏置就能拿到"。
  报告把它当第三个 Base：保留率(S, C) = (C − S)/(C − Oracle)，即扣掉这部分之后真正来自语义查表的保留率。

  shift 组在每个窗口的位置 0 没有 q_{-1}，取回零向量。
- 数据：MedRAG/pubmed（PubMed 2023 baseline，标题+摘要，commit `33da359`）。训练取 9 个分片（n0550–n0950，每隔 50）
  打乱后取 40.0M token（125,307 篇）；评测来自另一个分片 n0975，取 2.0M token（5,646 篇），去重后与训练无重叠。
  序列长 1024，文档间用 `<|endoftext|>` 分隔。每步 8×1024 token，1 epoch ≈ 4,880 步，warmup 200 步后余弦衰减到 10%。
- 指标：保留率 = (Base − Shifted) / (Base − Oracle)，留出集 NLL，Base 分别用 frozen 和 LoRA。三个 shift 组并列报告，
  80% / 50% 两条参考线在 [THRESHOLDS.json](THRESHOLDS.json)（`locked` 保证一次运行中途不被改）；
  报告给出配对 bootstrap 的 95% CI（只含评测抽样噪声，单 seed）。

## 结果（Colab A100-80GB，2026-12-08，完整输出在 `runs/killtest-results/`）

N = 512²，40M token 训练 1 epoch，评测 1953 窗口 × 1023 token ≈ 2.0M token，配对 bootstrap 95% CI（单 seed）。
四个记忆组训练结束时路由全部过关（覆盖率 0.88–0.91，前 1% 占比 0.070–0.088），W_q 哈希一致；
Oracle 相邻重合率 0.019（错开一步几乎选不到相同条目，保留率有意义）。

| 组 | 评测 NLL | 相对 frozen | 保留率（Base = frozen） | 95% CI | α 均值 |
|---|---|---|---|---|---|
| frozen | 2.2186 | – | – | – | – |
| oracle | 2.1629 | −0.0557 | 100% | – | 0.943 |
| **shift_strict** | 2.1699 | −0.0487 | **87.5%** | [87.1, 87.9] | 0.893 |
| shift_rescore_sum | 2.1723 | −0.0463 | 83.1% | [82.7, 83.6] | 0.692 |
| shift_rescore | 2.1780 | −0.0405 | 72.8% | [72.3, 73.4] | 0.703 |

三个 shift 组在全部 1953 个评测窗口上都优于 frozen。**根据结果，后续实验采用 shift_strict**：保留率最高，
且只需 q_{t-1}、不需要在预取页内用 q_t 重排，最适合异步预取 / SSD 卸载。

rescore 最差的原因：它用 q_{t-1} 选 top-k，但 softmax 权重只用 q_t 重算，而 top-k 选择不可导，
所以 LM 损失对"q_{t-1} 该选哪些条目"没有任何梯度——子键只被训练去配合 q_t 打分（W_q 冻结），q_{t-1} 一侧
只受负载均衡损失（只管读取均匀，不管有用）。相邻重合率只有 0.019，q_t 想要的条目几乎不在 q_{t-1} 选出的那 32 条里。
旁证：rescore_sum 把 s(q_{t-1}) 加回权重 logits、让 q_{t-1} 一侧重新拿到梯度后，保留率回升到 83.1%；
strict 的索引和权重都来自 q_{t-1}，选择路径被完整训练，保留率最高。

LoRA（r=64，40.4M 参数）NLL 2.1178，优于 Oracle，所以 Base = LoRA 的保留率无定义（n/a）。

## 当前代码：可学习 W_q + 双看逐通道门（2026-12-11）

**当前 `slm/` 已不能复现 kill-test**：kill-test 用的冻结 W_q 和标量门都已删掉（原版代码在 `archive/killtest-code/`，
上面的设计描述和结果都是那一版）。现在所有记忆组和 const_bias：

  h_t ← h_t + σ(W_g · [RMSNorm(h_t); RMSNorm(m_t)] + b) ⊙ m_t，W_q 可学习

- 门是逐通道的，同时看当前位置的 h_t 和本位置取回的 m_t（Engram 的门也是两边都看，但只是一个标量点积
  σ(RMSNorm(h)·RMSNorm(k)/√d)）；sigmoid，门控值在 (0, 1)，只做筛选，不放大或翻转 m_t。
- W_g（d×2d，约 210 万参数）和 b 零初始化 ⇒ 初始化时 α ≡ 0.5；两个 RMSNorm 权重固定为 1（W_g 已能缩放）。
  新参数用 zeros 创建、不消耗随机数，同一个 seed 下 W_q / 子键 / value 的初始化与 kill-test 相同。
- W_q 可学习，负载均衡辅助损失的梯度也推 W_q；路由是否塌缩看短程闸门。
- Shifted 组的门可以看 x_t（门在第 t 步算，不需要预取），防泄漏测试照跑。
- const_bias 在这种门下等价于 σ(W_h·RMSNorm(h_t)+b') ⊙ v，一个约 d² 参数、依赖 h_t 的小 adapter，
  和 kill-test 里的 C（3·d 个参数）不是同一个对照：它测"不查表、只做一个便宜的逐通道变换能拿多少"。

- **查询谱熵正则**（`--entropy-weight`，默认 0.1）：W_q 可学习后查询会被慢慢压扁。正则项是每一半 L2 归一化 query 的
  batch 协方差 C 的 −log((tr C)²/‖C‖_F²)（2 阶 Rényi 谱熵，不需要特征分解），只在训练时加、只推 W_q。负载均衡损失照旧保留
  （它管子键扎堆，谱熵管不到子键）。N=512²、500 步（`runs/ent500`，与 Colab 短程闸门同设置）：

  | 谱熵权重 | 评测 NLL | 覆盖率 | 前 1% 占比 | 查询有效秩（每半） |
  |---|---|---|---|---|
  | 0 | 2.1396 | 0.862 | 0.125（不过关） | 93 / 85（初始化 174） |
  | 0.01 | 2.1394 | 0.915 | 0.090 | 221 / 222 |
  | 0.1 | 2.1397 | 0.924 | 0.080 | 239 / 238 |

  shift_strict 在 0.01 时第一半有效秩不稳（第 400 步 224 → 结束 172），默认取 0.1。
- **value 表稀疏更新 + bf16**（`--value-optim rowwise_adagrad --value-dtype bf16 --value-lr`，默认仍是稠密 AdamW + fp32）：
  embedding_bag 稀疏梯度，只更新被读到的行；RowwiseAdagrad 每行一个状态标量；bf16 存储、fp32 计算、随机舍入写回
  （`slm/sparse_optim.py`）。为扩展 N 准备：1024² 的 value 表 bf16 约 2 GB，稠密 AdamW + fp32 约 17 GB。
  value 学习率（`runs/sparse500`，N=512²、oracle、谱熵 0.1、500 步，与 `runs/ent500/oracle-e0.1` 的稠密基线配对比较）：

  | value 优化 | 评测 NLL | 相对稠密（95% CI） | 覆盖率 | 前 1% 占比 | α 均值 | tok/s（4060） | 峰值显存 |
  |---|---|---|---|---|---|---|---|
  | 稠密 AdamW fp32，lr 1e-3 | 2.1397 | – | 0.924 | 0.080 | 0.861 | 3,737 | 7.6 GB |
  | Adagrad bf16，lr 0.003 | 2.1445 | +0.0048 [+0.0038, +0.0059] | 0.926 | 0.076 | 0.675 | 4,997 | 5.4 GB |
  | Adagrad bf16，lr 0.01 | 2.1406 | +0.0010 [+0.0007, +0.0012] | 0.925 | 0.080 | 0.846 | 4,938 | 5.4 GB |
  | Adagrad bf16，lr 0.03 | 2.1345 | −0.0052 [−0.0064, −0.0040] | 0.922 | 0.080 | 0.914 | 4,985 | 5.4 GB |
  | **Adagrad bf16，lr 0.1** | **2.1302** | **−0.0095 [−0.0116, −0.0075]** | 0.919 | 0.083 | 0.799 | 4,890 | 5.4 GB |
  | Adagrad bf16，lr 0.3 | 2.1280 | −0.0117 [−0.0143, −0.0093] | 0.918 | 0.081 | 0.445 | 4,890 | 5.4 GB |

  α 均值 = 双看逐通道门 σ(W_g·[RMSNorm(h); RMSNorm(m)] + b) 在所有位置、所有通道上的平均，只是一个汇总诊断。
  默认取 0.1：0.1 → 0.3 只再好 0.0022，0.3 的 α 均值掉到 0.45（推测是 value 更新步子大、门在往回收，未核实），中途评测也更早变平；
  500 步偏向大学习率，完整长度更稳妥。两点限定：(1) 稠密基线的 value 学习率 1e-3 也没调过，"稀疏优于稠密"主要是
  学习率差异，kill-test / Pile 结果里记忆收益可能被低估；(2) Adagrad 每行的有效步长随该行累计读取次数变化，表越大每行
  读得越少，512² 上选的学习率在 2048² 上不一定最优。
  bf16 表的读取不用 `F.embedding_bag`：CUDA 上 bf16 表 + per_sample_weights 的反向没有实现（CPU 上有，CPU 测试抓不到），
  改用 `slm/memory.py` 的 `Bf16BagRead`（取出被读到的行转 fp32 加权求和，给出同样的稀疏梯度）；测试在 CPU 和 GPU 上都跑。
- **本机显存上限**（`--max-gpu-gb`）：Windows 的 NVIDIA 驱动默认把超出显存的部分挪到系统内存（Sysmem Fallback），
  稀疏梯度每步大小不同、缓存分配器碎片一多，已提交内存会涨到几十 GB 把机器卡死。本机跑一律加 `--max-gpu-gb 6.5`
  （到顶先清缓存重试，仍不够就 OOM）。进程的已提交内存里包含显存，512² 稀疏组正常约 9 GB。

## 目录

| 路径 | 内容 |
|---|---|
| `slm/memory.py` | 记忆模块，四种时序只差 `mode` 一个开关 |
| `slm/model.py` | 冻结 Qwen3 + 记忆 hook / LoRA；分块交叉熵；自定义因果注意力 `causal_sdpa` |
| `slm/train.py` | 训练 + 评测一组；`--bench N` 只量吞吐 |
| `slm/bench.py`、`slm/report.py`、`slm/gate.py` | 各组吞吐与显存；保留率与路由诊断报告；短程路由闸门 |
| `slm/scale_report.py` | 扫 N 报告：strict 各 N 相对 frozen 的收益、相邻两档的差（配对 bootstrap CI），按训练量分组，外加每行读取次数相同的对角比较、按均匀期望归一的覆盖率 |
| `data_prep/` | PubMed 下载（`source.json` 固定文件和校验和）与分词 |
| `tests/` | 防泄漏测试（模块层 / 小 Qwen / 真实 Qwen3-0.6B-Base，都带非平凡的 μ、σ）与记忆模块正确性 |
| `colab/` | 串行队列 `run_queue.py`（照搬 BlockParallelLM）、任务表 `queue_killtest.py` / `queue_pile.py` / `queue_scale.py`（扫 N）、打包 `pack.py`（生成 killtest / pile / scale 三个 notebook） |
| `runs/readout500/`、`runs/route_comp500/` | 读出方式对比；预取梯度补偿 × 探索（`HANDOFF_EXPLORE.md`）。各有 `REPORT.md`、`run.sh`，`route_comp500/compare.py` 做配对 bootstrap |
| `INFRA_NOTES.md` | 撞到的框架/算子空缺，以及对应的 kernel 待办（例如 CUDA 上 bf16 embedding_bag 的反向） |
| `PERF_LESSONS.md` | 性能教训和上云前检查清单（每次上 Colab 长跑前必看；融合 CE + torch.compile 是用户明确要求的优化） |
| `SCALING_RELATED.md` | Engram、Lngram、Memory Layers at Scale、UltraMem 的 scaling 做法，以及和我们 N 扫描设置的对比 |
| [HIERARCHICAL_PKM.md](HIERARCHICAL_PKM.md) | 分级 Value 表的地址映射、共享梯度、推理折叠与容量对照实验 |

## 运行

本机（Windows，所有命令在仓库根目录执行）：

```powershell
& D:\Code\venv313\Scripts\python.exe -m pytest -q
& D:\Code\venv313\Scripts\python.exe -m data_prep.download --output data/raw
& D:\Code\venv313\Scripts\python.exe -m data_prep.prepare --raw data/raw --output data/prepared
& D:\Code\venv313\Scripts\python.exe -m data_prep.prepare --raw data/raw --output data/prepared-smoke --train-tokens 3000000 --eval-tokens 300000
# 整条队列的本地冒烟（N=128²、每组 20 步）
$env:QUEUE_SMOKE=1; & D:\Code\venv313\Scripts\python.exe colab/run_queue.py --queue colab/queue_killtest.py --work runs/smoke-work --data data --mirror runs/smoke-mirror --workers 1
```

Colab（L4）：

1. 确认 `THRESHOLDS.json` 里的参考线和路由标准，`locked` 改成 `true`。
2. `python colab/pack.py`，把 `tmp/colab-upload/SLM-colab/` 整个上传到 Drive 的 `MyDrive/colab-upload/`。
3. 在 Colab 打开 `killtest.ipynb`，运行时选 L4，按顺序运行全部单元。结果在 Drive 的 `SLM-colab/work/killtest/report.md`。

## 本机实测（RTX 4060 Laptop 8 GB，2026-12-01）

N=256²（8 GB 放不下 512² 的 Adam 状态），每步 8×1024 token：

| 组 | tok/s | 峰值显存 |
|---|---|---|
| frozen（只前向） | 12,510 | 1.7 GB |
| 四个记忆组（micro 2） | ≈ 5,300 | 4.6 GB |
| LoRA（micro 1） | 3,658 | 4.5 GB |

L4 上的真实数字由队列里的 `bench` 任务先量出来（`work/killtest/bench/bench_summary.json`）。
