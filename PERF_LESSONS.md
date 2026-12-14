# 性能与上云前检查：教训记录

这份文件记录踩过的坑，以及为了不再犯，上 Colab 长跑之前必须做的检查。
- 测量细节和数据见 `INFRA_NOTES.md` 第 2 节。
- 当前进度见 `PROGRESS.md`。

## 2026-12-12：N 扫描差点用慢一倍的代码跑一整夜

### 经过

1. 22:10 左右，N 扫描（8 组训练）在 Colab L4 上开跑。代码是当时的实现：分块交叉熵，每块转 fp32、套 checkpoint；decoder 层是 eager。
2. bench 显示 L4 只有 5,550 tok/s，每个 1 epoch 要 2.5 小时，整轮约 13.5 小时，要到第二天中午才跑完。
3. 用户问「是不是算力没吃满，是不是带宽被卡了」。查下来：
   - GPU 利用率 100%，显存带宽利用率 85–100%；
   - 功耗一直顶在 72 W 上限，SM 频率被压到约 60%；
   - 按 FLOPs 算只用到峰值的约 12%。
   结论是时间花在访存密集的小算子上，不在矩阵乘法上。
4. 本机 profile 后实测：融合交叉熵加逐层 torch.compile，本机每步 1.88 → 1.21 s（1.55×）。
5. **用户明确要求换成优化后的代码重跑**（原话：「直接换，这个值得」）。我当时的建议是先跑完再改，被用户否决。
6. 换代码后，L4 上每步 1.475 → 0.814 s（**1.81×**）。整轮从约 13.5 小时降到约 7.5 小时，峰值显存从 12.0 GB 降到 9.8 GB。

### 这次优化（用户明确要求）

- `--fused-ce`：`slm/model.py::FusedLinearCE`。
  - 前向里分块算 logits，得到 NLL 和 softmax − onehot，直接算出 dh；反向只乘上游梯度。
  - 输出层只做 2 次 GEMM（原来是 3 次），也不再物化 fp32 logits。
- `--compile`：`MemoryLM.compile_layers()`。对每个 decoder 层的 forward 做 torch.compile，第 ℓ 层的记忆注入 hook 留在 eager。
- 数值：只差 bf16 舍入级别。验证包括：
  - `tests/test_fast.py`，和原实现比 loss 及全部梯度；
  - CPU 中断续跑逐位一致：`runs/scale-fast-smoke/resume_fast.py`；
  - GPU 队列冒烟，含杀掉后重启续跑。

### 犯的错

| 错误 | 后果 | 以后怎么做 |
|---|---|---|
| 上云长跑前没 profile，没算 MFU | 用一半效率的代码开跑，差点白烧一夜 CU | 见下面的「上云前检查」第 1–3 条 |
| 时间估计张口就来（说「每组约 30 分钟」，实际 2.5 小时） | 用户按错误的时间安排作息 | 只用 bench 实测的 s/step × 步数，再加评测时间来估；没测过就说没测过 |
| 新测试写了 `from tests.test_leakage import ...` | Colab 的 site-packages 里有别的 `tests` 包，pytest 收集失败，队列第一步就挂了 | 测试之间共享函数写 `from test_leakage import ...`（pytest 默认 prepend 模式），不要依赖 `tests.` 包名 |
| 冒烟测试只验证「能跑通」 | 冒烟的 tok/s 没有意义（步数太少，还含 compile 预热），看不出性能问题 | 冒烟管正确性，性能单独用 `--bench` 加 profile 测 |
| `colab/pack.py` 删整个输出文件夹 | 资源管理器开着这个文件夹时，Windows 不让删，打包失败 | 已改成只清空文件夹里的内容 |

## 上云前检查（每次上 Colab 长跑之前都要做）

1. **本机 profile 一步**：`runs/prof/prof.py`（kernel 级），按类别分出 GEMM、attention、CE、逐元素、拷贝各占多少；`runs/prof/micro.py` 按模块分块计时。
   - 逐元素加拷贝占比明显超过 GEMM，就先优化再上云。
2. **算 MFU**：FLOPs/token × tok/s ÷ 峰值。
   - 本项目每个 token 约 2.5 GFLOP（底座前向，第 ℓ 层以上的激活反向，输出层）。
   - L4 bf16 稠密峰值约 121 TFLOPs，功耗压频后实际约 70。
   - MFU 远低于 30% 时，要能说清楚瓶颈在哪。
3. **云上开跑后看一眼硬件**：
   - `nvidia-smi --query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.sm --format=csv`；
   - `nvidia-smi -q -d PERFORMANCE` 看降频原因；
   - `top` 看 CPU，排除数据加载和 Drive 瓶颈。
4. **时间和 CU 的估计只用实测数据**：bench 的 s/step × 步数 + 评测时间，CU 按每小时用量算，并把这个算式写给用户看。
5. **新开关默认关闭**，打开时要进续跑指纹（`FINGERPRINT_DEFAULTS`）。新开关要有数值等价测试、CPU 逐位续跑检查、GPU 队列冒烟（含杀掉后重启）。
6. **测试的导入方式要在干净环境里也能工作**：不要依赖 `tests.` 包名，也不要依赖本机特有的路径。
