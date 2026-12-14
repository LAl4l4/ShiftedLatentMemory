"""PKM 式 product-key 记忆。四种查询时序只差一个开关 mode。

记号：h_t 是第 ℓ 层的输入（记忆注入之前），q_t = W_q · ((RMSNorm(h_t) − μ) / σ)。
打分按 q 的两半拆开、用余弦：s(i, j) = τ·(cos(q¹, K¹_i) + cos(q², K²_j))，共 N = n_sub² 条。

查询标准化：Qwen 第 14 层的残差流有几个巨大激活通道（例如第 35 维，|h| 均值 33.8，中位通道 0.63），
所有 token 的 RMSNorm(h) 共享一个大方向，导致所有查询选到同一小撮条目（初始化时 top 1% 条目占 63% 的读取）。
这样 q_{t-1} 和 q_t 天然选到差不多的条目，错开一步看上去几乎不亏，保留率会被虚高。
因此对 RMSNorm(h) 逐维标准化（= Lample et al. 2019 对 query 做的 BatchNorm）。μ、σ 在训练数据上一次算好后固定
（buffer，见 MemoryLM.calibrate）；不用训练模式的 BatchNorm / EMA：批统计量里混着 h_t，会让 q_{t-1} 间接依赖 h_t。
查询路径的 RMSNorm 权重固定为 1（μ、σ 是对无权重的 RMSNorm(h) 算的）。

训练中的路由塌缩（标准化之后仍然出现，见 README）：
- 次因是少数子键模长变大、垄断 top-k ⇒ q 的两半和子键都做 L2 归一化（余弦打分），模长无法再靠变大取胜。
  温度 τ 是可学习的标量；top-k 对 τ 不变（缩放不改变排序），τ 只决定 softmax 权重的锐度，不会引起塌缩。
  τ 初始为 10，接近原点积设计初始化时的有效尺度（约 9.2）。
- 主因是 W_q 把 query 压到少数方向（有效秩 165 → 89 / 256）⇒ W_q 冻结在随机初始化（learn_wq=False）。
  所有记忆组用同一个 W_q（train.py 在构造记忆前重设随机种子），比较最公平；随机投影保留距离结构。
- 冻结 W_q + 余弦之后仍塌缩（N=256²，400 步：覆盖率 0.93，但前 1% 占比 0.05 → 0.21 → 还在涨）。W_q 冻结、
  底座冻结时查询分布是固定的，只剩子键方向在往查询密集处聚 ⇒ 加 MoE 式负载均衡辅助损失（balance_loss，
  权重从小开始，train.py --balance-weight；0.01 时前 1% 占比停在 0.09，默认取 0.1）。所有记忆组同一个公式、同一个权重。

  oracle             top-k 索引和 softmax 权重都来自 q_t。
  shift_strict       索引和权重都来自 q_{t-1}。
  shift_rescore      索引来自 q_{t-1}（预取唯一需要提前确定的部分）；权重用 q_t 在同一批 k 条上重算。
  shift_rescore_sum  索引来自 q_{t-1}；权重 logits = s(q_{t-1}) + s(q_t)。shift_rescore 的索引选择不可导，
                     q_{t-1} 那一侧拿不到 LM 损失的梯度（子键只被训练去配合 q_t 重排，q_{t-1} 选哪些条目
                     从来没被优化过；这是 rescore 保留率最低的原因，见 README 结果）；这一组的 q_{t-1} 打分项让子键（W_q 冻结时）得到
                     "预取下一个位置要用的条目"的信号。第 6 组，排在队列最后。

位置 0 没有 q_{-1}：shift 组在那里取回零向量（不注入）。
注入：h_t ← h_t + α_t ⊙ m_t。门控两种（gate 参数；所有组的门控都只用当前位置的 h_t 和取回的 m_t，
Shifted 组的门控可以看到 x_t，它不需要预取）：
  scalar（默认，kill-test 全部用这个）：α_t = σ(s_t) 是每个 token 一个标量，s_t = RMSNorm(h_t) · RMSNorm(m_t) / √d。
  channel（后续实验用）：α_t = σ(W_g · RMSNorm(h_t) + b) ∈ R^d，逐通道，SwiGLU 式：门只看 h_t，
    内容走 m_t，没有标量相似度项。RMSNorm 权重固定为 1（W_g 已经能缩放）。W_g（d×d）和 b 零初始化
    ⇒ 初始化时 α ≡ 0.5（scalar 门初始化时 s_t ≈ 0，也在 0.5 附近）；新参数用 zeros 创建、不消耗随机数，
    所以 W_q / 子键 / value 的初始化与 scalar 相同。
    sigmoid 而不是 SiLU：门控值留在 (0, 1)，只做筛选，不额外放大或翻转 m_t。

全部用 fp32 计算（内部关掉 autocast）。value 用 embedding_bag + per_sample_weights 读取，
不会构造 (B, T, k, d_v) 的张量。梯度经 softmax 权重传回打分，再到子键和 τ（learn_wq=True 时也到 W_q）；没有硬离散化。
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

MODES = ("oracle", "shift_strict", "shift_rescore", "shift_rescore_sum")
GATES = ("scalar", "channel")


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def init_gate(module, d_model, gate):
    """给 module 装上注入门控的参数（见模块文档）。channel 的 W_g、b 用 zeros 创建：不消耗随机数。"""
    if gate not in GATES:
        raise ValueError(f"unknown gate {gate!r}; options {GATES}")
    module.gate = gate
    module.gate_norm_h = RMSNorm(d_model)
    if gate == "scalar":
        module.gate_norm_m = RMSNorm(d_model)
    else:
        module.gate_norm_h.weight.requires_grad_(False)
        module.gate_w = nn.Parameter(torch.zeros(d_model, d_model))
        module.gate_b = nn.Parameter(torch.zeros(d_model))


def gate_alpha(module, hf, m):
    """α：scalar 时 (B,T,1)，channel 时 (B,T,d)。"""
    nh = module.gate_norm_h(hf)
    if module.gate == "channel":
        return torch.sigmoid(F.linear(nh, module.gate_w, module.gate_b))
    return torch.sigmoid((nh * module.gate_norm_m(m)).sum(-1, keepdim=True) / math.sqrt(module.d_model))


def shift_right(x):
    """沿时间轴（dim=1）右移一位：位置 t 拿到位置 t-1 的值，位置 0 补零。"""
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)


class ProductKeyMemory(nn.Module):
    def __init__(self, d_model, mode, n_sub=512, d_q=512, topk=32, learn_wq=False, temp_init=10.0, gate="scalar"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; options {MODES}")
        if d_q % 2 or topk > n_sub:
            raise ValueError("d_q must be even and topk <= n_sub")
        self.mode, self.n_sub, self.topk, self.d_model = mode, n_sub, topk, d_model
        self.query_norm = RMSNorm(d_model)
        self.query_norm.weight.requires_grad_(False)
        self.register_buffer("q_mu", torch.zeros(d_model))      # 固定的标准化统计量（calibrate 写入）
        self.register_buffer("q_sigma", torch.ones(d_model))
        self.register_buffer("usage", torch.zeros(n_sub * n_sub), persistent=False)   # 训练中的读取计数
        self.track_usage = False
        self.balance = False   # True 时 forward 顺带算负载均衡辅助损失，存在 self.aux_loss
        self.aux_loss = None
        self.w_q = nn.Linear(d_model, d_q, bias=False)
        self.w_q.weight.requires_grad_(learn_wq)
        self.keys = nn.Parameter(torch.empty(2, n_sub, d_q // 2))
        self.log_temp = nn.Parameter(torch.tensor(math.log(temp_init)))
        self.values = nn.Parameter(torch.empty(n_sub * n_sub, d_model))
        init_gate(self, d_model, gate)
        self.record = False   # when True, forward stores diagnostics in self.last
        self.last = {}
        self.reset_parameters()

    @property
    def shifted(self):
        return self.mode != "oracle"

    def reset_parameters(self):
        # W_q 随机投影（默认冻结在这里）；子键按 Lample 等人的均匀初始化（打分时归一化，只有方向起作用）；
        # value 很小 ⇒ 初始时几乎不扰动底座。
        nn.init.normal_(self.w_q.weight, std=self.d_model ** -0.5)
        bound = (self.keys.shape[-1]) ** -0.5
        nn.init.uniform_(self.keys, -bound, bound)
        nn.init.normal_(self.values, std=self.d_model ** -0.5)

    def standardize(self, h):
        """逐位置操作：(RMSNorm(h) − μ) / σ，μ、σ 是固定 buffer。"""
        return (self.query_norm(h) - self.q_mu) / self.q_sigma

    def half_cos(self, h):
        """h: (B,T,D) → 两半各自对子键的余弦，各 (B,T,n_sub)。"""
        q = self.w_q(self.standardize(h))
        q1, q2 = (F.normalize(part, dim=-1) for part in q.chunk(2, dim=-1))
        keys = F.normalize(self.keys, dim=-1)
        return q1 @ keys[0].t(), q2 @ keys[1].t()

    def half_scores(self, h):
        """h: (B,T,D) → 两半各自对子键的余弦打分 × τ，各 (B,T,n_sub)。"""
        c1, c2 = self.half_cos(h)
        tau = self.log_temp.exp()
        return tau * c1, tau * c2

    def balance_loss(self, c1, c2, ii, jj):
        """MoE 式负载均衡辅助损失（Switch Transformer 的形式），两半各算一次再平均：
            n_sub · Σ_i f_i · P_i，均匀时 = 1。
        f_i：这批真正读取的条目里用到子键 i 的比例（硬计数，不可导，和 usage 统计的是同一批读取）；
        P_i：做选择的那组打分在 n_sub 个子键上的 softmax，对位置取平均（可导）。梯度把被读得多的子键的打分往下压。
        τ 取 detach：top-k 对 τ 不变，辅助损失只该推子键方向（learn_wq=True 时也推 W_q），不该改 softmax 锐度。
        shift 组做选择的是 q_{t-1} 的打分：位置 t（t ≥ 1）的读取对应位置 t-1 的打分；位置 0 不读，不计。
        只在训练时由 train.py 加进 loss，不改变前向输出（防泄漏测试照旧）。"""
        tau = self.log_temp.exp().detach()
        total = 0.0
        for c, sel in ((c1, ii), (c2, jj)):
            if self.shifted:
                c, sel = c[:, :-1], sel[:, 1:]
            p = (tau * c).softmax(-1).reshape(-1, self.n_sub).mean(0)
            f = torch.zeros(self.n_sub, device=c.device).index_add_(
                0, sel.reshape(-1), torch.ones(sel.numel(), device=c.device)) / sel.numel()
            total = total + self.n_sub * (f * p).sum()
        return total / 2

    def topk_product(self, s1, s2):
        """s1[i]+s2[j] 的精确 top-k（和的 top-k 的两个下标必在各自那一半的 top-k 里）。返回可导的分数和 (i, j)。"""
        k = self.topk
        v1, i1 = s1.topk(k, dim=-1)
        v2, i2 = s2.topk(k, dim=-1)
        combined = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)   # (B,T,k*k)
        best, pos = combined.topk(k, dim=-1)
        ii = i1.gather(-1, pos // k)
        jj = i2.gather(-1, pos % k)
        return best, ii, jj

    def forward(self, h):
        with torch.autocast(device_type=h.device.type, enabled=False):
            hf = h.float()
            c1, c2 = self.half_cos(hf)
            tau = self.log_temp.exp()
            s1, s2 = tau * c1, tau * c2
            if self.mode == "oracle":
                logits, ii, jj = self.topk_product(s1, s2)
            else:
                prev_logits, ii, jj = self.topk_product(shift_right(s1), shift_right(s2))
                if self.mode == "shift_strict":
                    logits = prev_logits
                else:
                    now = s1.gather(-1, ii) + s2.gather(-1, jj)   # 用 q_t 给同一批 k 条重新打分
                    logits = now if self.mode == "shift_rescore" else now + prev_logits
            weights = logits.softmax(dim=-1)
            idx = ii * self.n_sub + jj
            B, T, k = idx.shape
            if self.track_usage:   # index_add_ 不需要同步；shift 组的位置 0 不读记忆，不计
                flat = (idx[:, 1:] if self.shifted else idx).reshape(-1)
                self.usage.index_add_(0, flat, torch.ones_like(flat, dtype=self.usage.dtype))
            m = F.embedding_bag(idx.reshape(-1, k), self.values,
                                per_sample_weights=weights.reshape(-1, k), mode="sum").view(B, T, -1)
            if self.shifted:
                valid = torch.ones(1, T, 1, device=h.device)
                valid[:, 0] = 0
                m = m * valid
            alpha = gate_alpha(self, hf, m)
            out = hf + alpha * m
            self.alpha_mean = alpha.detach().mean()   # 训练日志用（留在 GPU 上，不同步）；channel 时是全部通道的均值
            # 负载均衡辅助损失：只在训练模式且 balance=True 时算（train.py 打开），不影响 out
            self.aux_loss = self.balance_loss(c1, c2, ii, jj) if self.balance and self.training else None
            if self.record:
                self._record(s1, s2, idx, weights, m, alpha, hf)
        return out.to(h.dtype)

    @torch.no_grad()
    def _record(self, s1, s2, idx, weights, m, alpha, h):
        last = {"idx": idx.detach(), "weights": weights.detach(), "m": m.detach(), "alpha": alpha.detach().mean(-1),
                "q": self.w_q(self.standardize(h)).detach()}   # 查询有效秩诊断用（看 W_q 有没有把查询压扁）
        # 相邻重合率：topk(q_{t-1}) 与 topk(q_t) 共有的条目占 k 的比例（位置 0 无意义）。
        # Oracle 模型里这个值高 ⇒ 错开一步本来就选到差不多的条目，保留率没有意义；shift 模型里它就是预取命中率。
        if self.shifted:
            prev = idx
            _, ii, jj = self.topk_product(s1, s2)
            now = ii * self.n_sub + jj
        else:
            now = idx
            _, ii, jj = self.topk_product(shift_right(s1), shift_right(s2))
            prev = ii * self.n_sub + jj
        last["overlap"] = (prev.unsqueeze(-1) == now.unsqueeze(-2)).any(-1).float().mean(-1)
        self.last = last


class ConstBias(nn.Module):
    """N=1 的零检索对照（const_bias 组）：所有位置注入同一个可训练向量 v，门控和注入与记忆组完全相同：
        h_t ← h_t + α_t ⊙ v，scalar 门控时 α_t = σ(RMSNorm(h_t) · RMSNorm(v) / √d)。
    scalar 门控时可训练参数只有 v 和门控的两个 RMSNorm 权重（3·d_model）。
    注意 channel 门控时 σ(W_g·RMSNorm(h_t) + b) ⊙ v 是一个约 d² 参数、依赖 h_t 的小 adapter，
    不再是"只加一个偏置"，它回答的是"不查表、只做一个便宜的逐通道变换能拿多少"。没有查询、没有检索：它能拿到的收益是
    "往第 ℓ 层加一个领域偏置（PubMed 开关）"，记忆组里这部分不需要语义查表也能拿到。
    报告用它当 Base 计算保留率 = (C − Shifted) / (C − Oracle)，即扣掉这部分之后真正来自查表的保留率。
    v 的初始化与记忆 value 表的每一行相同（std = d^-1/2）。只用当前位置的 h_t，没有跨位置的信息流。"""

    def __init__(self, d_model, gate="scalar"):
        super().__init__()
        self.d_model = d_model
        self.value = nn.Parameter(torch.empty(d_model))
        init_gate(self, d_model, gate)
        nn.init.normal_(self.value, std=d_model ** -0.5)
        self.alpha_mean = None

    def forward(self, h):
        with torch.autocast(device_type=h.device.type, enabled=False):
            hf = h.float()
            m = self.value.expand_as(hf)
            alpha = gate_alpha(self, hf, m)
            self.alpha_mean = alpha.detach().mean()   # 训练日志 / 评测用（留在 GPU 上，不同步）
            out = hf + alpha * m
        return out.to(h.dtype)


def effective_rank(cov):
    """协方差矩阵的有效秩 exp(H(λ/Σλ))（Roy & Vetterli 2007）：λ 是特征值。均匀 = 维数，压到一个方向 = 1。"""
    ev = torch.linalg.eigvalsh(cov.double()).clamp(min=0)
    p = ev / ev.sum().clamp(min=1e-30)
    p = p[p > 0]
    return math.exp(-(p * p.log()).sum().item())


def routing_stats(usage):
    """读取计数 → 覆盖率、读取最多的前 1% 条目占的读取比例、使用分布的归一化熵（1 = 均匀）。"""
    u = usage.double()
    total = u.sum().clamp(min=1)
    p = u[u > 0] / total
    top = u.sort(descending=True).values[: max(1, u.numel() // 100)].sum() / total
    out = {"coverage": (u > 0).double().mean().item(), "top1pct_share": top.item(),
           "entropy": (-(p * p.log()).sum() / math.log(u.numel())).item(), "reads": int(u.sum().item())}
    n = math.isqrt(u.numel())
    if n * n == u.numel():
        # 每一半子键的边际读取分布：前 1% 子键的读取占比（均匀约 0.01）。用来区分塌缩来自个别子键（边际）
        # 还是来自 (i, j) 组合（联合）——负载均衡辅助损失只直接约束边际。
        grid = u.view(n, n)
        for name, marg in (("half1", grid.sum(1)), ("half2", grid.sum(0))):
            out[f"{name}_top1pct_share"] = (marg.sort(descending=True).values[: max(1, n // 100)].sum() / total).item()
    return out
