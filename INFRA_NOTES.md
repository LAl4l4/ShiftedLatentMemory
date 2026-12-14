# AI infra 方向的待办

这里记录本项目里撞到的框架/算子空缺。目前用纯 PyTorch 绕开了，但它们可以作为转 AI infra 的起步练手项目（自己写 kernel，或给上游提 PR）。

## 1. CUDA 上 bf16 表的 embedding_bag（带 per_sample_weights）反向（2026-12-12）

**现象**：value 表存成 bf16（`--value-dtype bf16`），用 `F.embedding_bag(..., per_sample_weights=..., sparse=True)` 读取时，CUDA 上反向报错：

```
NotImplementedError: "_embedding_bag_per_sample_weights_backward_cuda" not implemented for 'BFloat16'
```

CPU 上有这个实现，所以只在 CPU 上跑的测试抓不到。报错日志在 `runs/sparse500/adagrad-lr0.01.log` 和 `runs/sparse500/adagrad-lr0.03.log`。

**现在的绕法**：`slm/memory.py` 里的 `Bf16BagRead`（autograd.Function）。
- 前向：按行块把被读到的行 gather 出来，转成 fp32，用 bmm 和权重加权求和。块大小用来限制临时张量的显存。
- 反向：给 V 的梯度是未合并的稀疏 COO 张量，每次读取对应一行，和 `embedding_bag(sparse=True)` 一样，交给 `RowwiseAdagrad` 合并。给权重的梯度是 fp32 的 `V[idx] · g`。
- 缺点：要先物化 `(块, k, d)` 的 gather 结果，多了显存来回，还要切成很多小 kernel 启动；不是融合实现。

**可以做的事**：
- 写一个融合的 CUDA（或 Triton）kernel：bf16 表、fp32 累加，前向加权求和，反向同时给出 `grad_weights` 和稀疏的 `grad_values`。
- 也可以直接给 PyTorch 补上 `_embedding_bag_per_sample_weights_backward_cuda` 的 BFloat16 分派，提上游 PR。

**现成的参照和验收**：
- 参照实现：`Bf16BagRead`。
- 正确性测试：`tests/test_sparse.py::test_bf16_read_matches_fp32_reference`。它比的是「bf16 读取」和「同样的值放进 fp32 表、走 embedding_bag」的前向和全部梯度，已经按 CPU / CUDA 参数化。
- 性能对照：`slm/train.py --bench N` 测吞吐。

## 2. 训练步的时间去哪了：融合 CE 和 torch.compile 的实测（2026-12-12）

**背景**：Colab L4 上 scale 队列每步 1.475 s（8192 token，5,550 tok/s）。nvidia-smi 显示 GPU 利用率 100%、显存带宽利用率 85–100%、功耗一直顶在 72 W 上限（SW Power Cap 生效），SM 频率被压到 930–1590 MHz（最高 2040）。CPU 90% 空闲，不是数据或 Drive 瓶颈。按 FLOPs 估算（约 2.5 GFLOP/token）只用到 L4 bf16 峰值的约 12%：瓶颈在访存密集的小算子，不在 GEMM。

**本机分块计时**（RTX 4060 Laptop，micro 2 × seq 1024 = 2046 个预测 token，shift_strict 512²、attn_sink、稀疏 bf16 value 表；脚本 `runs/prof/micro.py`、`runs/prof/prof.py`，结果 `runs/prof/*.json`）：

| 部分 | 每个 micro 的时间 | 占比 |
|---|---|---|
| shift_strict 一个 micro 的前向 + 反向 | 449 ms | 100% |
| 其中 CE（lm_head + cross_entropy，checkpoint 重算） | 148 ms | 33% |
| 其中 transformer（const_bias 组 390 ms 减 CE） | 242 ms | 54% |
| 其中记忆模块（shift_strict − const_bias） | 60 ms | 13% |
| 优化器（每步一次，AdamW fused + RowwiseAdagrad） | 15 ms / 步 | <1% |

kernel 级 profile（`runs/prof/n512.json`）：bf16 GEMM 约 34%，log_softmax 前向 + 反向约 11%，cast / copy 约 14%，逐元素乘加约 20%。

**CE 慢在哪**：`slm/model.py::_token_ce` 每块先出 bf16 logits，再 `.float()` 物化 fp32 logits（512 × 151,936 × 4 B = 311 MB 一块），cross_entropy 再读写一遍；外面套 checkpoint，反向时 lm_head GEMM 重算一次。所以是 3 次 GEMM，外加多次整块 fp32 logits 的显存来回。

**实测加速**：
- **融合 CE**：前向里分块算 logits → 编译过的 logsumexp + softmax − onehot → 直接算出 dh，反向只乘上游梯度。2 次 GEMM，不落 fp32 logits（类似 Liger 的 FusedLinearCrossEntropy）。
  - 148 → 54 ms（2.7×）。
  - 数值：loss 最大差 1e-6，dh 相对误差 1.1e-3（dlogits 存成 bf16）。
- **torch.compile 每个 decoder 层**（`layer.compile()`，const_bias 结构）：389 → 314 ms。只算 transformer 部分是 242 → 168 ms（1.44×），融合的是 RMSNorm 的 fp32 cast/pow/mean/rsqrt、RoPE、SiLU×mul、残差加。
- **合计**（两者实测）：449 → 约 282 ms / micro，**约 1.6×**。
- 记忆模块再融合（fp32 打分、top-k 后的 gather、attn_sink 读出），估计还能再省一半的 60 ms，总计到约 1.75×。这一项没有实测。

**已接入（12-12）**：`slm/model.py` 的 `FusedLinearCE` 和 `MemoryLM.compile_layers()`，开关是 `slm/train.py --fused-ce --compile`（默认关，打开时进续跑指纹）。
- 测试：`tests/test_fast.py`，和原实现比 loss 和全部梯度；compile 版检查记忆 hook 仍在 eager 里生效。
- 本机 `--bench`（512²、micro 2）：每步 1.88 → 1.21 s（1.55×），峰值显存 5.3 → 4.7 GB。
- CPU 中断续跑逐位一致：`runs/scale-fast-smoke/resume_fast.py`。

**还没做的事**：
- 在 L4 上量实际加速：L4 被功耗压频、带宽更紧，访存密集部分占比可能更高。
- compile 和第 14 层 pre-hook（记忆模块的自定义 autograd.Function、稀疏梯度）放在一起时的 graph break 情况。

## 3. 分级 value 表的查表开销（2026-12-14）

分级表（value = V1 + V8 + … + V_n，`MemoryModule.lookup_values`）每层各做一次 `F.embedding(sparse=True)`，转 fp32 后逐层相加。
本机 RTX 4060、256²、micro 2、融合 CE + compile，torch.profiler 实测（`runs/prof/hier256.json`、`flat256.json`）：

| | s/step | 峰值显存 | GEMM | 逐元素/其他 | 拷贝 |
|---|---|---|---|---|---|
| flat 256² | 1.166 | 4.33 GB | 68.0% | 17.0% | 7.8% |
| hier 256²（7 层） | 1.472（+26%） | 5.88 GB | 51.3% | 25.0% | 16.4% |

多出来的时间主要是：fp32 逐层相加（每层一个 (tokens, 32, 1024) 的 fp32 张量，单个 add kernel 占 8.9%）、
bf16 → fp32 转换、以及稀疏梯度合并时的 cat 拷贝（4.7%）。
可做的优化（没做，过夜实验前不改数值路径）：把各层存成一张带行偏移的表，一次 embedding 取出 (tokens, 32, L, d) 再求和；
或者写一个融合的 gather-sum 前向 + 按层 scatter 反向的 kernel，只写一次 fp32 结果。
