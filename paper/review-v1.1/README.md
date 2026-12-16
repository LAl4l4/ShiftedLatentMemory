# Shifted Latent Memory v1.1 审读与改写示例

**核心问题是提前一个 token 检索的效果如何，以及它能否随记忆容量扩大而进一步改善。** SLM 用前一位置的隐藏状态预先确定 32 个候选行，用当前位置的状态分配权重。这个约束给解码器留出了预取时间，也可能错过只有读到当前 token 才能确定的行。本文衡量这种设计的预测效果。实际推理加速另需系统实验。

## 两个问题需要两种证据

**一、提前检索有多大用？** 先和未加记忆的冻结模型比较，再和同容量、同训练方式的当前检索比较。前者给出加入整个 SLM 模块后的收益，后者估计提前选行的代价。以最大表的 H-PKM 为例，前者是 11.76，后者是 3.09。提前检索保留了当前检索相对冻结模型收益的约 79%（11.76 / 14.85）。这个比例描述的是 NLL 改善幅度，不代表检索命中率。

**二、提前检索能否 scaling？** 在 3.12M 训练 token、381 步、每次 32 个候选的条件下，比较六档容量。即使每个容量点都优于冻结模型，也可能是一个小表就能提供全部收益。扩大表以后能否进一步降低损失，才检验了额外容量有没有用。

下表为[原实验统计](../v1.1/contrasts.csv)中相对冻结模型的验证 NLL 降低量，单位为 millinats/token，越大越好。表头的“当前”指在读到当前 token 后选择候选行。所有条件都用当前状态读出。

| 部署表行数 | 提前 · Flat | 当前 · Flat | 提前 · H-PKM | 当前 · H-PKM |
|---:|---:|---:|---:|---:|
| 64 | 7.96 | 8.99 | 8.19 | 9.29 |
| 256 | 6.76 | 8.92 | 9.10 | 10.71 |
| 1,024 | 6.44 | 9.64 | 10.34 | 12.67 |
| 4,096 | 6.86 | 10.31 | 10.33 | 13.46 |
| 16,384 | 7.07 | 11.09 | 11.08 | 14.29 |
| 65,536 | 7.30 | 11.71 | 11.76 | 14.85 |

最有说服力的对照来自提前检索的两列。Flat 在六档容量上都带来改善，但扩大到最大表时收益比最小表少 0.66。H-PKM 的收益增加 3.57 [3.23, 3.90]。它在 1,024 到 4,096 行之间出现平台，此后继续改善，最后一次扩容仍有 0.68 [0.54, 0.82] 的收益。由此可回答存在性问题，提前决定候选集的约束允许模型利用更大的记忆表。现有证据限于测过的模型、训练方案和容量范围，无法推出一般的 scaling law。

## 建议的结果章节

1. **Predictive Utility of One-Token-Ahead Retrieval**。先给绝对收益，再用相同训练方式的当前检索估计代价。把 [§5.2](../v1.1/main.tex#L199) 的跨方案比较留作补充。
2. **Scaling Memory Capacity at a Fixed Read Budget**。用图 1 回答六档容量上的总体趋势，用图 3 检验大表端是否仍有收益。H-PKM 提供了提前检索能利用额外容量的实例。[折叠等价性](../v1.1/main.tex#L138) 解释了为什么推理时仍可只读一张表。固定训练 token 数与读行数允许训练成本、参数量和子键打分成本变化。
3. **Joint Scaling of Memory and Training Data**。保留 [表 2](../v1.1/main.tex#L207)。当每行名义平均选中次数近似固定时，最大表在 49.94M 训练 token 下相对冻结模型的收益为 19.80。同一张表延长训练就多得 8.05，联合扩展的全部收益不能归到表变大上。
4. **Robustness and Scope**。将[去边界检验](../v1.1/main.tex#L230)对准第二问。提前 H-PKM 在文本内部仍有 1.29 [1.04, 1.56] 的扩容收益。层级训练是否对提前检索格外有利、梯度共享为何奏效等属于后续分析。保留学习率敏感性和训练成本，不把机制归因当成全文成立的前提。

## 英文改写示例

### Abstract

> Selecting memory rows one token in advance allows a decoder to request them before the current token is known. How much predictive benefit survives this restriction, and can a larger memory improve prediction when the number of rows read per token stays fixed? We study these questions with Shifted Latent Memory (SLM), which selects 32 rows using the preceding hidden state and weights them using the current state. On a frozen Qwen3-0.6B-Base model adapted with 3.12 million tokens, SLM improves validation loss at all six table sizes we test. With independently trained flat values, expanding the table from 64 to 65,536 rows yields no net improvement. We therefore parameterize each value as a sum over nested blocks of the product-key grid and fold the sums into a single table for inference. With these hierarchical values, expansion reduces loss by 3.57 millinats per token. At 65,536 rows, early retrieval reduces loss by 11.76 millinats per token relative to the frozen backbone, retaining 79% of the gain from current-token retrieval in this single-seed study.

### Introduction 的关键过渡

> A decoder that selects memory rows before observing the current token must choose the same candidates for all continuations of a given prefix. The prefix may still identify a useful set of candidates, and the current token can guide the choice among them at readout. This raises an empirical question about how much of the predictive benefit of memory survives when selection moves one token earlier.
>
> Even a substantial improvement over a decoder without memory would leave a second question open. A small set of frequently useful vectors might account for the entire improvement. Alternatively, a larger table could let the selector distinguish more prefixes and retrieve candidates better suited to each. These possibilities make different predictions when we increase the number of available rows while holding the number retrieved and the amount of training text fixed.

### Figure 1 图注

> **Predictive benefit of memory as the table grows.** The vertical axis measures the reduction in validation NLL relative to the frozen backbone. Solid curves use the preceding state for selection and dashed curves use the current state. The gap between curves of the same color estimates the cost of early selection. Changes along each solid curve measure the return to additional capacity under early selection. All models use 32 candidate slots and 3.12 million training tokens.

### Results 第一段，提前检索的效果

> We first ask how useful a memory read remains when the selector lacks the current token. Early retrieval improves on the frozen backbone at every tested capacity under both value parameterizations. At 65,536 rows, early hierarchical retrieval reduces validation NLL by 11.76 millinats per token (95% paired window interval [11.01, 12.46]). Allowing the selector to observe the current token raises the gain to 14.85. Thus the preceding state suffices to select candidates that preserve about 79% of the measured gain, although current-token selection still improves loss by 3.09 [2.85, 3.35].

### Results 第二段，容量扩展的证据

> Improvement over the frozen backbone alone cannot establish that early retrieval benefits from a larger address space. Flat values illustrate the distinction. A 64-row table already reduces loss by 7.96 millinats per token, and expanding it to 65,536 rows leaves a smaller gain of 7.30. With hierarchical values and the same information available to the selector, the gain rises from 8.19 to 11.76. The smallest table exposes half its rows to every read, so we also examine the range in which each read covers less than 1% of the table. Expanding from 4,096 to 65,536 rows reduces loss by a further 1.42 millinats per token [1.23, 1.61] with hierarchical values and 0.44 [0.30, 0.59] with flat values. Early retrieval can therefore exploit additional capacity even when each read accesses only a small fraction of the table.

## 补充问题：层级训练是否对提前检索特别有利？

这项事后检验只影响对两种选择时机的相对解释。即使两者从层级训练中获得完全相同的好处，提前检索本身仍可能随容量扩大而改善。

## 新增核算与复现

用正数表示 NLL 降低，单位均为 millinats/token。令 G 为同一选择时机、同一训练方式下，从 64 行扩大到 65,536 行带来的 NLL 降低。每列最后一行使用同一批重采样索引直接计算差值。不能用区间端点相减。

| 比较 | 全验证流，原表 1 和 §5.2 | 去边界后，新复算 |
|---|---:|---:|
| 提前选行，G(层级) − G(平铺) | 4.22 [3.91, 4.53] | 1.391 [1.142, 1.672] |
| 当前选行，G(层级) − G(平铺) | 2.83 [2.57, 3.10] | 1.137 [0.908, 1.363] |
| 上两行之差 | 1.39 [1.09, 1.69] | 0.253 [−0.075, 0.663] |

原稿的 **62.5%** 指提前选行的 H-PKM 扩容收益中，分隔符与块首贡献的份额。新增的 **83.4%** 指同一批位置对上表最后一行全流差值的贡献。按全部目标数归一化，分隔符贡献 0.41113，块首贡献 0.74820，合计除以 1.39007。逐 token 损失采用半精度，窗口汇总的对应值为 1.39067。两者均约为 1.39。

固定最大容量另算，内部文本上提前选行的代价从 flat 的 1.609 降到 H-PKM 的 1.302，降幅为 0.307 [0.066, 0.589]。这只比较最大表。上表最后一行还要减去最小表的降幅，回答的是另一个问题。

在仓库根目录用带 NumPy 的 Python 执行 `python paper/review-v1.1/check_interior.py`。脚本先从 [分区汇总](../v1.1/regions.csv) 复算贡献，再读取本地原始验证数据和八个端点模型的逐 token 损失。它按原稿口径保留 1,887,387 个目标，核对原有 early 逐文档汇总后，按 1,555 篇源文档配对重采样 4,000 次，每次按 token 加权。原表全流区间按窗口重采样。两类区间只反映固定模型的评估抽样波动。发布包缺少原始逐 token 文件，若采用新增区间，建议同时补充 current 的匿名逐文档汇总。

## 模板和范文

- [ICML 2027 官方样式包](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip) 与 [排版示例](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf) 用于核对版式。原稿已使用对应的 preprint 选项。
- [ICML 论文写作建议，第 10 项](https://icml.cc/Conferences/2022/BestPractices) 用于检查实验回答什么问题、为什么选这些对照，以及如何区分结果和解释。
- [Lample 等，Large Memory Layers with Product Keys，§§4.1–4.5](https://papers.nips.cc/paper/2019/file/9d8df73a3cfbf3c5b47bc9b50f214aff-Paper.pdf) 用访问覆盖率很高却几乎只依赖一个值的例子解释为什么还要考察权重分布。本文可以用跨训练方式的两条曲线重合来说明为什么需要匹配基线。
- [Berges 等，Memory Layers at Scale，§§5.1–5.2](https://openreview.net/pdf?id=ATqGm1WyDj) 将固定记忆规模与固定基础模型的比较分开。本文也可按每次固定什么、改变什么来安排结果。
