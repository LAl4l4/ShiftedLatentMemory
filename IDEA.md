# Shifted Latent Page-Memory: 1-Step-Ahead Semantic Lookup for SSD-Offloaded Conditional Memory

> **核心一句话**：用第 $t-1$ 步同层隐状态 $h_{t-1}^{(\ell)}$ 提前 1 步发起 **4 KB 语义页预取**，第 $t$ 步到达时用 $h_t^{(\ell)}$ 做**页内重排与门控融合**——用极小的 1-token lag 换取全层（含 Layer 1）整轮 forward 的异步预取窗口，打破 Conditional Memory 中「表层可预取」与「深层不可预取」的二元对立，并将 TB 级语义记忆表近零延迟地卸载到 NVMe SSD。

---

## 1. 问题背景与 2026 文献空隙

目前 Conditional Memory 领域存在明显的二元对立：

| 路线 | 代表工作 | 优势 | 致命短板 |
| :--- | :--- | :--- | :--- |
| **表层 Token 查表** | DeepSeek **Engram** (`arXiv:2601.07372`), **Memory Attention** (`2609.28399`), **SlackTier** (`2611.13413`) | 索引仅依赖输入 token ID，可在步首发起异步预取、卸载到 Host RAM | 只能捕获表层词法 N-gram，不懂同义改写、跨句指代与深层语义；且浅层预取窗口极短（SlackTier 指出 DeepSeek-V4.1 的 Layer 1 比深层短 30×，难以落盘 NVMe） |
| **深层隐状态查表** | **Lngram / v2** (`2605.24869` / `2609.03426`), **UltraMem / V2** (`2411.12364` / `2508.18756`), PKM / PEER / Memory Layers | 用隐状态查询，具备深层语义理解与跨模态能力 | 地址依赖当步运行时 $h_t^{(\ell)}$，**无法提前预取**，表只能驻留昂贵 HBM，低 batch 落慢存会卡死延迟 |

**本方案切入的空白**：
将查询时间错开 1 步（用 $h_{t-1}^{(\ell)}$ 为第 $t$ 步第 $\ell$ 层查表）。在自回归 Decode 阶段，第 $t-1$ 步算完第 $\ell$ 层时就已得到 $h_{t-1}^{(\ell)}$，到第 $t$ 步真正需要融合记忆时，中间隔着**整整 $L$ 层（一轮完整 forward，约 5–30 ms）**——即使插在 **Layer 1**，也拥有比 NVMe 4 KB 随机读延迟（50–150 µs）宽裕 **50–300 倍** 的预取窗口。

---

## 2. 核心架构设计（Algorithm-System Co-design）

### 2.1 训练并行度铁律（避免退化成层内 RNN）
- **切点要求**：$q_{t-1}^{(\ell)} = W_q h_{t-1}^{(\ell)}$ **必须取自记忆注入点之前**。
  - 推荐接法 A：取层输入 $h_{t-1}^{(\ell-1)}$ 计算 query，将检索融合后的记忆加到第 $\ell$ 层输出（或与 FFN 并行相加）。
  - 推荐接法 B：取第 $\ell$ 层 Attention 之后、FFN 之前的状态计算 query，记忆并行注入 FFN 输出。
- **效果**：训练 / Prefill 时全序列 $1 \dots T$ 的 query 一次性并行计算、零循环依赖；Decode 时仍享有完整 ~1 轮 forward 的跨步预取窗口。

### 2.2 两阶段查表：SSD 4 KB 页粒度 × 治好 1-token lag
用 $h_{t-1}^{(\ell)}$ 查表唯一的建模代价是 **1-token lag**（查表时尚未看到当前词 $x_t$）。如果只拉回单一向量，猜错就只能被 gate 关掉；同时 NVMe SSD 最小读取单位为 **4 KB 页**，随机读单个小向量既浪费带宽又爆 IOPS。

将两者结合为 **粗桶整页预取 + 页内精准重排**：
1. **语义分桶存页**：将语义相近的 $k$ 条记忆向量 `(k_i, v_i)`（如 $k=8$ 或 $16$）连续打包为一个 **4 KB / 8 KB SSD 页**（一个桶 = 一页）。
2. **Stage 1 — Step $t-1$ 异步整页预取（仅依赖 $h_{t-1}^{(\ell)}$）**：
   - 用 $q_{t-1}^{(\ell)} = W_q h_{t-1}^{(\ell)}$ 通过粗路由器（VQ / 聚类中心 / 粗粒度 PKM）选出 **top-1（或 top-2）个桶 ID**。
   - 仅消耗 **1 次 NVMe 随机读 IOPS**，把一整页 $k$ 条候选记忆（当前语境下最可能用到的语义邻域）提前搬入 GPU 显存。
   - *IOPS 账*：batch=32、4 个记忆层、TPOT=10 ms → 仅需 ~12.8k IOPS（不到单块 PCIe 4.0 SSD 极限的 1%）。
3. **Stage 2 — Step $t$ 页内重排 + 门控融合（使用已看到 $x_t$ 的 $h_t^{(\ell)}$）**：
   $$m_t^{(\ell)} = \sum_{i=1}^{k} \operatorname{softmax}_i\!\left(\frac{\langle W_r h_t^{(\ell)}, k_i \rangle}{\sqrt{d}}\right) v_i, \qquad h_t^{(\ell)} \leftarrow h_t^{(\ell)} + g(h_t^{(\ell)}, m_t^{(\ell)}) \odot m_t^{(\ell)}$$
   - 上一步把可能用得上的整片语义邻域搬上桌，这一步看清 $x_t$ 后在显存里极轻量地精准挑出真正匹配的那一条。

### 2.3 与 Engram 合作：三级稀疏架构
两者天然互补，各自补齐对方的唯一盲区：

| 模块 | 职责 | 查表依据 | 硬件归属 |
| :--- | :--- | :--- | :--- |
| **MoE** | 动态推理计算 | 运行时隐状态 | GPU HBM |
| **Engram** | 即时表层词法、多 token 实体拼写（兜底 1-token lag，如 `San` → `Francisco`） | $(x_{t-1}, x_t)$ | Host RAM |
| **Shifted Latent Page-Memory** | 跨句指代、同义改写、海量长尾语义知识（兜底 Engram 表层盲区） | $h_{t-1}^{(\ell)}$ 预取 + $h_t^{(\ell)}$ 重排 | **NVMe SSD**（全层可藏延迟） |

> **Prefill 边界处理**：Prefill 无跨步 $L$ 层窗口，但单层大矩阵计算本身长达数毫秒，叠加一层小容量 RAM LRU 缓存吃掉 Zipf 高频热点桶即可扛住。

---

## 3. 实验路线图

### Phase 1：最小生死验证（Kill-test，考完后花 2 天在 Colab L4 跑通）
- **语料**：知识密集型真实语料（**FineWeb-Edu 或 Wikipedia** 100M–200M tokens；**不要用 TinyStories**，缺乏长尾事实知识测不出语义记忆优势）。
- **模型**：~45M–65M 从头训练（或直接外挂到 Qwen3-0.6B 冻结 backbone 快速验证）。
- **最小 5 组严格对照（保持相同总记忆表容量）**：
  1. `Baseline`：无记忆表（同 active FLOPs）
  2. `Engram`：表层 $(x_{t-1}, x_t)$ N-gram 哈希 + gate
  3. `Oracle Latent`：用**当步** $h_t^{(\ell)}$ 选桶并融合（质量上限，但无法预取）
  4. `Shifted Single-Vec`：用 $h_{t-1}^{(\ell)}$ 查单个向量 + $h_t^{(\ell)}$ gate
  5. `Shifted Page-Prefetch`（核心方案）：用 $h_{t-1}^{(\ell)}$ 选 top-1 桶（含 $k=16$ 向量）+ $h_t^{(\ell)}$ 页内注意力重排 + gate
  - *(可选对照组)* `Cross-Layer`：用同一步浅层 $h_t^{(\ell-d)}$ 给深层 $\ell$ 查表，对比「语义浅但看得到 $x_t$」vs「语义深但晚 1 token」。
- **核心代价分解（延续严谨控制变量风格）**：
  - **语义收益** = `Oracle Latent` vs `Engram`
  - **错步代价** = `Shifted Single-Vec` vs `Oracle Latent`
  - **页内重排恢复率** = `Shifted Page-Prefetch` 追回了多少错步代价

### Phase 2：与 Engram 的混配与自发分工诊断
- 同总表大小对比：`100% Engram` vs `100% Shifted` vs `50% Engram + 50% Shifted`。
- 统计两个 gate 在不同 token 类型上的激活分化（专有名词子词/固定短语 vs 改写/跨句指代/语义知识回忆），验证自发分工现象。

### Phase 3：大模型外挂 + 真实 NVMe SSD 端到端系统实测（冲顶会决胜局）
- 采用 **post-hoc memory injection** 思路，将 Shifted Page-Memory 外挂到开源 **1B–3B 模型**（如 Qwen3-0.6B/1.7B 或 Llama-3.2-1B），冻结大部分 backbone 权重，单卡训练 router + 几 GB~几十 GB 记忆表 + gate。
- 在真实 NVMe SSD + 单卡 GPU 上用异步 I/O 实测 **Decode TPOT 曲线**：
  - 对比 `纯 GPU Baseline`、`Oracle 同步读 SSD`（延迟暴涨）、`Shifted 异步整页预取 SSD`（几乎贴合纯 GPU 基线）。

---

## 4. 预先记下的工程坑（开干前注意）

1. **粗桶路由塌缩（Dead Buckets）**：连续向量路由到几千/几万个离散桶极易出现少数桶垄断流量。应对策略：query 与桶中心做 RMSNorm / L2-norm、加入负载均衡辅助 loss（类似 MoE aux loss 或 EMA 桶中心更新 / Sinkhorn / 温度退火），必要时参考 Lngram v2 的 zero-value Sink 与代理梯度技巧。
2. **评测指标别只看全局 PPL**：语义记忆的真实威力往往集中在**长尾实体、跨句指代和知识密集位置**，除了整体 dev PPL，建议额外拆出实体/低频词/QA 子集 NLL 来诊断。
3. **存储格式对齐**：真正测 SSD 时，每页按 4 KB（或 8 KB）对齐存储 BF16/INT8 的 `(k_i, v_i)`，开启 Direct I/O（绕过 OS page cache 污染延迟测试）并单独统计缓存命中率与尾延迟（P95/P99 TPOT）。

---

## 5. 后续想法：自适应大小（不在 kill-test 范围内）
- W_q 投影后在 key 空间算距离；离所有记忆都远（阈值取最近邻距离分布的分位数，q 和 key 都先归一化）就新建一条。
- 新条目：key = 当前 q，value = 0，之后靠梯度更新。
- 和 product key 结构冲突：改用扁平 key 加 ANN 索引，或分桶设计（离所有桶中心都远就开新桶，即 DP-means）；SSD 上只追加写入。
- 配套：合并或剪枝（按使用次数 / LRU）、新条目的优化器状态、多卡同步。
- 相关方向：DP-means / ART、MemoryLLM / Larimar、持续学习里的自扩展方法（SEMA，待核实）、2610.03858（待核实）。
