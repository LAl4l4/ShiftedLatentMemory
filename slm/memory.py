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
- 当时的主因是 W_q 把 query 压到少数方向（有效秩 165 → 89 / 256），kill-test 因此把 W_q 冻结在随机初始化。
  现在 W_q 一律可学习（kill-test 原版代码在 archive/killtest-code/）；塌缩靠下面的负载均衡辅助损失压住，
  它的梯度也会推 W_q。所有记忆组从同一个 W_q 初始化出发（train.py 在构造记忆前重设随机种子）。
- 冻结 W_q + 余弦之后仍塌缩（N=256²，400 步：覆盖率 0.93，但前 1% 占比 0.05 → 0.21 → 还在涨）
  ⇒ 加 MoE 式负载均衡辅助损失（balance_loss，train.py --balance-weight；0.01 时前 1% 占比停在 0.09，
  默认取 0.1）。所有记忆组同一个公式、同一个权重。
- W_q 可学习后查询又会被慢慢压扁（300 步：每半有效秩 174 → 148）⇒ 加查询谱熵正则（spectral_loss，
  train.py --entropy-weight）：每一半 L2 归一化后的 q 在 batch 上的协方差 C，最大化 2 阶 Rényi 谱熵
  log((tr C)² / ‖C‖_F²)（= 有效秩的 Rényi-2 版本，不需要特征分解，梯度稳定，尺度不变）。
  和负载均衡损失一样只在训练时加进 loss、不改前向输出。

  oracle             top-k 索引和 softmax 权重都来自 q_t。
  shift_strict       索引和权重都来自 q_{t-1}。
  shift_rescore      索引来自 q_{t-1}（预取唯一需要提前确定的部分）；权重用 q_t 在同一批 k 条上重算。
  shift_rescore_sum  索引来自 q_{t-1}；权重 logits = s(q_{t-1}) + s(q_t)。shift_rescore 的索引选择不可导，
                     q_{t-1} 那一侧拿不到 LM 损失的梯度（子键只被训练去配合 q_t 重排，q_{t-1} 选哪些条目
                     从来没被优化过；这是 rescore 保留率最低的原因，见 README 结果）；这一组的 q_{t-1} 打分项让子键（W_q 冻结时）得到
                     "预取下一个位置要用的条目"的信号。第 6 组，排在队列最后。

位置 0 没有 q_{-1}：shift 组在那里取回零向量（不注入）。
注入：h_t ← h_t + α_t ⊙ m_t，门控是逐通道、双看的（h_t 和取回的 m_t 都看）：
  α_t = σ(W_g · [RMSNorm(h_t); RMSNorm(m_t)] + b) ∈ R^d，W_g 是 d×2d。
  只用当前位置的 h_t 和本位置取回的 m_t；Shifted 组的门控可以看到 x_t（门控在第 t 步算，不需要预取）。
  与 Engram 的标量门 σ(RMSNorm(h)·RMSNorm(k)/√d) 相比：同样两边都看，但每个通道一个门，
  且 h、m 的交互由 W_g 学，而不是固定的点积。RMSNorm 权重固定为 1（W_g 已经能缩放）。
  W_g、b 零初始化 ⇒ 初始化时 α ≡ 0.5；新参数用 zeros 创建、不消耗随机数，W_q / 子键 / value 的初始化不受影响。
  sigmoid 而不是 SiLU：门控值留在 (0, 1)，只做筛选，不额外放大或翻转 m_t。
  （kill-test 用的是标量门，中间版本有过只看 h_t 的逐通道门；都已删掉，原版代码在 archive/killtest-code/。）

value 表的存储与更新（sparse_values / value_dtype，见 slm/sparse_optim.py）：sparse_values=True 时 embedding_bag 给出
稀疏梯度，只更新被读到的行（RowwiseAdagrad）；value_dtype=bf16 时表存成 bf16（读取见 Bf16BagRead：取出被读到的行转 fp32 加权求和），
更新在 fp32 里算、随机舍入写回。默认（稠密、fp32）与 kill-test 相同。

实验开关（HANDOFF_EXPLORE.md，默认关闭，只支持 shift_strict + attn_sink）：
  route_grad_beta>0  低权重候选的预取梯度补偿：前向不变，反向按头把打分梯度乘 min(cap, p^−β) 再逐 token 等范数，
                     只传给预取的 W_q 和子键（见 RouteCompLogits）。
  explore_k>0        训练时 top-(k−explore_k) 加从第 k−explore_k+1..explore_pool 名里均匀抽 explore_k 条（见 explore_product）；
                     评测一律确定性 top-k。

除 value 读取外全部用 fp32 计算（内部关掉 autocast）。value 用 embedding_bag + per_sample_weights 读取，
不会构造 (B, T, k, d_v) 的张量。梯度经 softmax 权重传回打分，再到子键、τ 和 W_q；没有硬离散化。
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

MODES = ("oracle", "shift_strict", "shift_rescore", "shift_rescore_sum")
READOUTS = ("softmax", "attn_sink")
GATE = "dual_channel"   # 写进 config / 报告，标明门控类型


class Bf16BagRead(torch.autograd.Function):
    """bf16 value 表的加权读取 m[n] = Σ_j w[n,j] · V[idx[n,j]]，返回 fp32，给出 V 的稀疏梯度。

    为什么不用 F.embedding_bag：CUDA 上 bf16 表 + per_sample_weights 的反向没有实现
    （"_embedding_bag_per_sample_weights_backward_cuda" not implemented for 'BFloat16'），CPU 上有，所以 CPU 测试抓不到。
    这里按行块 gather 被读到的行、转 fp32 算：权重不用先截成 bf16，累加也在 fp32 里；块大小限制临时张量的显存。
    V 的梯度和 embedding_bag(sparse=True) 一样是未合并的稀疏张量（每次读取一行），由 RowwiseAdagrad 合并。"""

    @staticmethod
    def forward(ctx, idx, values, weights):
        n, k = idx.shape
        chunk = max(1, (1 << 25) // (k * values.shape[1]))
        out = torch.empty(n, values.shape[1], dtype=torch.float32, device=values.device)
        for s in range(0, n, chunk):
            out[s:s + chunk] = torch.bmm(weights[s:s + chunk].unsqueeze(1).float(),
                                         values[idx[s:s + chunk]].float()).squeeze(1)
        ctx.save_for_backward(idx, values, weights)
        return out

    @staticmethod
    def backward(ctx, g):
        idx, values, weights = ctx.saved_tensors
        n, k = idx.shape
        d = values.shape[1]
        chunk = max(1, (1 << 25) // (k * d))
        g = g.float()
        g_w = g_v = None
        if ctx.needs_input_grad[2]:
            g_w = torch.empty(n, k, dtype=weights.dtype, device=weights.device)
            for s in range(0, n, chunk):
                g_w[s:s + chunk] = torch.bmm(values[idx[s:s + chunk]].float(),
                                             g[s:s + chunk].unsqueeze(-1)).squeeze(-1)
        if ctx.needs_input_grad[1]:
            rows = torch.empty(n, k, d, dtype=values.dtype, device=values.device)
            for s in range(0, n, chunk):
                rows[s:s + chunk] = weights[s:s + chunk].float().unsqueeze(-1) * g[s:s + chunk].unsqueeze(1)
            g_v = torch.sparse_coo_tensor(idx.reshape(1, -1), rows.view(n * k, d), values.shape)
        return None, g_v, g_w


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def init_gate(module, d_model):
    """给 module 装上注入门控的参数（见模块文档）。W_g（d×2d）、b 用 zeros 创建：不消耗随机数。
    两个 RMSNorm 的权重固定为 1（W_g 已经能逐维缩放）。"""
    module.gate = GATE
    module.gate_norm_h = RMSNorm(d_model)
    module.gate_norm_m = RMSNorm(d_model)
    module.gate_norm_h.weight.requires_grad_(False)
    module.gate_norm_m.weight.requires_grad_(False)
    module.gate_w = nn.Parameter(torch.zeros(d_model, 2 * d_model))
    module.gate_b = nn.Parameter(torch.zeros(d_model))


def gate_alpha(module, hf, m):
    """α = σ(W_g · [RMSNorm(h); RMSNorm(m)] + b)，形状 (B,T,d)。"""
    x = torch.cat([module.gate_norm_h(hf), module.gate_norm_m(m)], dim=-1)
    return torch.sigmoid(F.linear(x, module.gate_w, module.gate_b))


def init_attn_readout(module, d_model, heads, kv_heads, dim):
    """注意力 + 零值 sink 读出的参数（仿 Lngram v2 的读出，见 attn_sink_read）。
    W_qa（h_t → 每个头的 query）零初始化：初始化时注意力项恒为 0，读出权重只剩选择打分 + sink，与 softmax 读出只差 sink。
    W_ka（取回的 value → 每个 KV 头的 key）随机初始化（不能也为 0，否则 W_qa 拿不到梯度）。用独立的随机数生成器，
    不消耗全局随机数：同一个 seed 下 W_q / 子键 / value 与 softmax 读出完全相同。sink 是每个头一个可学习的 logit，初值 0。"""
    module.attn_heads, module.attn_kv_heads, module.attn_dim = heads, kv_heads, dim
    module.attn_norm_h = RMSNorm(d_model)
    module.attn_norm_v = RMSNorm(d_model)
    module.attn_norm_h.weight.requires_grad_(False)
    module.attn_norm_v.weight.requires_grad_(False)
    module.w_qa = nn.Parameter(torch.zeros(heads * dim, d_model))
    g = torch.Generator().manual_seed(20261212)
    module.w_ka = nn.Parameter(torch.randn(kv_heads * dim, d_model, generator=g) * d_model ** -0.5)
    module.sink_logit = nn.Parameter(torch.zeros(heads))


P_BINS = (1e-4, 1e-3, 1e-2, 1e-1)   # 补偿诊断：按含 sink 归一化后的单头行权重 p 分桶的边界


class RouteCompLogits(torch.autograd.Function):
    """低权重候选的预取梯度补偿（HANDOFF_EXPLORE.md §1）：前向与 attn_sink_read 的 logit 拼接逐位相同，只改反向。

    输入：att (B,T,H,k) 注意力项；sel (B,T,k) 选择打分 s_j = τ·c_j 的数值（已 detach，直接复用 top-k 时的数值，
    前向逐位不变）；c (B,T,k) 选中行未乘 τ 的余弦和（可导，只连到预取的 W_q 和子键）；log_temp；sink (H,)。
    前向：logits = [att + (sel − max sel), sink]。
    反向：G[a,j] = 损失对第 a 个头第 j 行 logit 的梯度（autograd 经含 sink 的完整 softmax 已算好，
    = p[a,j]·⟨dL/dm_a, V_{j,a} − m_a⟩），p 为含 sink 归一化后的行权重，
      u[j] = Σ_a G[a,j]                                     （未补偿的打分梯度）
      gain = min(cap, (p + 1e-8)^(−β))，v[j] = Σ_a gain[a,j]·G[a,j]   （按头补偿后再求和）
      v_adj = v · ‖u‖/‖v‖（沿候选维、逐 token 等范数；‖v‖ 接近 0 时退回 u）
    att、sink 的梯度原样返回；c 拿 τ·v_adj（只流向 W_q、子键）；log_temp 拿 Σ u·sel（= 原始梯度）。
    这是有意改过的反向规则，数值 gradcheck 只适用于 β=0。stats（dict，可为 None）累计诊断量，见 new_route_stats。"""

    @staticmethod
    def forward(ctx, att, sel, c, log_temp, sink, beta, cap, stats):
        B, T, H, k = att.shape
        s = sel - sel.amax(-1, keepdim=True)
        logits = torch.cat([att + s.unsqueeze(2), sink.view(1, 1, H, 1).expand(B, T, H, 1)], dim=-1)
        ctx.save_for_backward(logits, sel, log_temp)
        ctx.beta, ctx.cap, ctx.stats = beta, cap, stats
        return logits

    @staticmethod
    def backward(ctx, G):
        logits, sel, log_temp = ctx.saved_tensors
        k = sel.shape[-1]
        G = G.to(torch.promote_types(G.dtype, torch.float32))   # 至少 FP32
        Gr = G[..., :k]                                   # (B,T,H,k) 真实行
        u = Gr.sum(2)                                     # (B,T,k)
        p = logits.to(G.dtype).softmax(-1)[..., :k]           # 含 sink 归一化后的真实行权重
        gain = (p + 1e-8).pow(-ctx.beta).clamp(max=ctx.cap)
        v = (gain * Gr).sum(2)
        nu = u.norm(dim=-1, keepdim=True)
        nv = v.norm(dim=-1, keepdim=True)
        ok = nv > torch.clamp(1e-6 * nu, min=1e-30)       # 零范数或相对 ‖u‖ 接近零：退回 u
        scale = torch.where(ok, nu / nv.clamp(min=1e-30), torch.zeros_like(nv))
        v_adj = torch.where(ok, v * scale, u)
        tau = log_temp.detach().exp()
        g_c = tau * v_adj
        g_lt = (u * sel).sum().reshape(log_temp.shape)
        g_sink = G[..., k].sum((0, 1))
        st = ctx.stats
        if st is not None:
            with torch.no_grad():
                lo = 1 if st["skip_first"] else 0          # shift 组位置 0 不注入，不计
                pv, gv = p[:, lo:], Gr[:, lo:]
                eff = torch.where(ok.unsqueeze(2), gain * scale.unsqueeze(2), torch.ones_like(gain))[:, lo:]
                after = eff * gv.abs()   # 实际传给打分的每条目幅度（退回 u 时增益为 1）
                capped = (gain[:, lo:] >= ctx.cap).float()
                b = torch.bucketize(pv.contiguous(), torch.tensor(P_BINS, device=pv.device, dtype=pv.dtype))
                for col, val in enumerate((torch.ones_like(pv), gv.abs(), after, capped)):
                    st["bins"][:, col].index_add_(0, b.reshape(-1), val.reshape(-1).to(st["bins"].dtype))
                live = nu[:, lo:] > 0
                st["tokens"] += live.sum()
                st["fallback"] += (live & ~ok[:, lo:]).sum()
                st["u_norm"] += nu[:, lo:].sum().to(st["u_norm"].dtype)
                st["v_norm"] += nv[:, lo:].sum().to(st["v_norm"].dtype)
        return Gr, None, g_c, g_lt, g_sink, None, None, None


def new_route_stats(device, skip_first=True):
    """补偿诊断的累加器（留在 GPU 上，训练日志时读出再清零）：
    bins[i] = 第 i 个 p 桶的 [头·行条目数, Σ|G| 补偿前, Σ|G| 补偿后（含等范数缩放）, 增益触顶数]；
    tokens / fallback = 有梯度的 token 数 / 退回 u 的 token 数；u_norm / v_norm = Σ‖u‖、Σ‖v‖（缩放前）。"""
    z = lambda: torch.zeros((), device=device)
    return {"bins": torch.zeros(len(P_BINS) + 1, 4, device=device), "tokens": z(), "fallback": z(),
            "u_norm": z(), "v_norm": z(), "skip_first": skip_first}


def attn_sink_read(module, hf, idx, sel_logits, comp_cos=None):
    """注意力加权 + 零值 sink 的读出（仿 Lngram v2）：取回的 k 条 value 各自算 key，由当前 h_t 的 query 逐条加权。

      E_j = V[idx_j]（k 条，取回后才用 h_t，预取只依赖 idx，shift 组仍然只由 q_{t-1} 决定取哪些行）
      K_j = RMSNorm(E_j) W_ka（GQA：attn_kv_heads 个 KV 头），Q = RMSNorm(h_t) W_qa（attn_heads 个头）
      l_{a,j} = Q_a·K_{κ(a),j}/√d_h + (s_j − max s)        s_j = 选择打分（strict 为 q_{t-1} 的打分）
      α_{a,·} = softmax([l_{a,1..k}, b_a])                  b_a = 第 a 个头的 sink logit，sink 的 value 为 0
      m_t[头 a 的通道] = Σ_j α_{a,j} · E_j[头 a 的通道]       每个头只读 value 的 d/attn_heads 个通道，不加 V/O 投影
    选择打分作为加性偏置保留：top-k 不可导，偏置让 q_{t-1}/子键/τ 仍拿到语言模型损失的梯度（rescore 组缺的就是这个）。
    减去 max（detach）：logit 的尺度不随 τ 漂移，sink 和条目在同一尺度上竞争。
    返回 m (B,T,d) 和各条目权重的头平均 (B,T,k)（诊断用；sink 的占比存在 module.sink_mean）。"""
    B, T, k = idx.shape
    H, Hk, dh = module.attn_heads, module.attn_kv_heads, module.attn_dim
    d = hf.shape[-1]
    E = module.lookup_values(idx)   # (B,T,k,d)；V 的梯度是稀疏的
    K = F.linear(module.attn_norm_v(E), module.w_ka).view(B, T, k, Hk, dh)
    Q = F.linear(module.attn_norm_h(hf), module.w_qa).view(B, T, Hk, H // Hk, dh)
    # Q 的维度 (b,t,κ,g,d)、K 的维度 (b,t,j,κ,d)：头 a = κ·G + g 用第 κ 个 KV 头（GQA）
    att = torch.einsum("btkgd,btjkd->btkgj", Q, K).reshape(B, T, H, k) / math.sqrt(dh)
    if comp_cos is None:
        sel = sel_logits - sel_logits.detach().amax(-1, keepdim=True)
        logits = torch.cat([att + sel.unsqueeze(2), module.sink_logit.view(1, 1, H, 1).expand(B, T, H, 1)], dim=-1)
    else:   # 预取梯度补偿：前向逐位相同，反向见 RouteCompLogits
        logits = RouteCompLogits.apply(att, sel_logits.detach(), comp_cos, module.log_temp, module.sink_logit,
                                       module.route_grad_beta, module.route_grad_cap, module.route_stats)
    w = logits.softmax(-1)
    module.sink_mean = w[..., -1].detach().mean()
    if module.explore_active:   # 探索行（最后 explore_k 条）拿到的总注意力质量，头、有效位置平均
        module.explore_mass = w[:, 1:, :, k - module.explore_k:k].detach().sum(-1).mean()
    m = torch.einsum("bthj,btjhc->bthc", w[..., :-1], E.view(B, T, k, H, d // H)).reshape(B, T, d)
    return m, w[..., :-1].mean(2)


def shift_right(x):
    """沿时间轴（dim=1）右移一位：位置 t 拿到位置 t-1 的值，位置 0 补零。"""
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)


class ProductKeyMemory(nn.Module):
    def __init__(self, d_model, mode, n_sub=512, d_q=512, topk=32, temp_init=10.0,
                 sparse_values=False, value_dtype=torch.float32, readout="softmax", use_gate=True,
                 attn_heads=8, attn_kv_heads=2, attn_dim=64,
                 route_grad_beta=0.0, route_grad_cap=32.0, explore_k=0, explore_pool=128, hier_sides=()):
        super().__init__()
        # 低权重候选的预取梯度补偿（β>0）与训练期探索（explore_k>0），见 HANDOFF_EXPLORE.md；只支持 shift_strict + attn_sink
        if route_grad_beta < 0 or route_grad_cap < 1:
            raise ValueError("route_grad_beta must be >= 0 and route_grad_cap >= 1")
        if not 0 <= explore_k < topk:
            raise ValueError("explore_k must be in [0, topk)")
        if explore_k and not (topk <= explore_pool <= n_sub * n_sub and explore_pool - (topk - explore_k) >= explore_k):
            raise ValueError("explore_pool must be in [topk, n_sub²] and leave at least explore_k rows to sample from")
        if (route_grad_beta > 0 or explore_k > 0) and (mode != "shift_strict" or readout != "attn_sink"):
            raise ValueError("route_grad_beta / explore_k are only implemented for shift_strict + attn_sink")
        self.route_grad_beta, self.route_grad_cap = float(route_grad_beta), float(route_grad_cap)
        self.explore_k, self.explore_pool = explore_k, explore_pool
        self.route_stats = None    # 训练时由 train.py 装上 new_route_stats(...)；None = 不记录
        self.explore_seed = None   # 训练时每个 micro batch 由 train.py 设定（seed、全局步、微步决定）
        self.explore_active = False
        self.explore_mass = None
        self.probe_capture = False  # True 时 explore_product 把 top-pool 候选与抽样位置存进 self.probe_data
        self.probe_data = None
        if readout not in READOUTS:
            raise ValueError(f"unknown readout {readout!r}; options {READOUTS}")
        if readout == "attn_sink" and (d_model % attn_heads or attn_heads % attn_kv_heads):
            raise ValueError("attn_sink needs d_model % attn_heads == 0 and attn_heads % attn_kv_heads == 0")
        self.readout, self.use_gate = readout, use_gate
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; options {MODES}")
        if d_q % 2 or topk > n_sub * n_sub:
            raise ValueError("d_q must be even and topk <= n_sub²")
        if value_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"value_dtype must be float32 or bfloat16, got {value_dtype}")
        if value_dtype == torch.bfloat16 and not sparse_values:
            raise ValueError("bf16 values need sparse_values=True (the sparse optimizer does the rounding)")
        self.mode, self.n_sub, self.topk, self.d_model = mode, n_sub, topk, d_model
        self.sparse_values = sparse_values
        self.query_norm = RMSNorm(d_model)
        self.query_norm.weight.requires_grad_(False)
        self.register_buffer("q_mu", torch.zeros(d_model))      # 固定的标准化统计量（calibrate 写入）
        self.register_buffer("q_sigma", torch.ones(d_model))
        self.register_buffer("usage", torch.zeros(n_sub * n_sub), persistent=False)   # 训练中的读取计数
        self.track_usage = False
        self.balance = False   # True 时 forward 顺带算负载均衡辅助损失，存在 self.aux_loss
        self.aux_loss = None
        self.spectral = False  # True 时 forward 顺带算查询谱熵正则，存在 self.spec_loss（= −log 参与率，越小越好）
        self.spec_loss = None
        self.w_q = nn.Linear(d_model, d_q, bias=False)   # 可学习的 query 映射
        self.keys = nn.Parameter(torch.empty(2, n_sub, d_q // 2))
        self.log_temp = nn.Parameter(torch.tensor(math.log(temp_init)))
        self.values = nn.Parameter(torch.empty(n_sub * n_sub, d_model))
        # 分级 value 表（hier_sides 非空，例如 (1, 8, 16, 32) 配 n_sub=64）：第 (i, j) 行的 value =
        #   self.values[i, j] + Σ_s V_s[i // (n_sub/s), j // (n_sub/s)]，s ∈ hier_sides（s = 1 即全局共享的一行）。
        # 选择照常在 n_sub² 上做 top-k，只改 value 的参数化。初始化：最小的 s > 1 那层随机（初始行为 = 该边长的小表），
        # 其余各层（含 s = 1 的全局层和最细的 self.values）零初始化，只学残差（ResNet 默认恒等的思路，也同 n-gram 回退）。
        # 评测时把某层置零就能看它的贡献（全局层 ≈ 不查表的共享偏置）。见 runs/fixedE。
        self.hier_sides = sorted(int(x) for x in hier_sides)
        if self.hier_sides:
            if len(set(self.hier_sides)) != len(self.hier_sides) or any(x < 1 or x >= n_sub or n_sub % x
                                                                         for x in self.hier_sides):
                raise ValueError("hier_sides must be distinct divisors of n_sub, each in [1, n_sub)")
            if readout != "attn_sink":
                raise ValueError("hier_sides is only implemented for readout='attn_sink'")
        self.values_hier = nn.ParameterList([nn.Parameter(torch.empty(s * s, d_model)) for s in self.hier_sides])
        if use_gate:
            init_gate(self, d_model)
        self.record = False   # when True, forward stores diagnostics in self.last
        self.last = {}
        self.reset_parameters()
        if self.hier_sides:   # 用独立生成器，不改变全局随机数（其余参数的初始化与单表组相同）
            g = torch.Generator().manual_seed(1234)
            rand_side = min((x for x in self.hier_sides if x > 1), default=n_sub)
            with torch.no_grad():
                for s, v in [*zip(self.hier_sides, self.values_hier), (n_sub, self.values)]:
                    if s == rand_side:
                        v.copy_(torch.randn(v.shape, generator=g) * self.d_model ** -0.5)
                    else:
                        v.zero_()
        if value_dtype != torch.float32:   # 先按 fp32 初始化再转：随机数消耗和初始化值与 fp32 版本相同
            self.values = nn.Parameter(self.values.detach().to(value_dtype))
            self.values_hier = nn.ParameterList([nn.Parameter(v.detach().to(value_dtype)) for v in self.values_hier])
        if readout == "attn_sink":
            init_attn_readout(self, d_model, attn_heads, attn_kv_heads, attn_dim)

    def value_tables(self):
        """全部 value 表（稀疏优化器管理的参数）：最细一层 self.values 加分级的各粗层。"""
        return [self.values, *self.values_hier]

    def lookup_values(self, idx):
        """idx (B,T,k) → fp32 value (B,T,k,d)。分级时把各层对应粗格的 value 相加。"""
        E = F.embedding(idx, self.values, sparse=self.sparse_values).float()
        if self.hier_sides:
            ii, jj = idx // self.n_sub, idx % self.n_sub
            for s, v in zip(self.hier_sides, self.values_hier):
                f = self.n_sub // s
                E = E + F.embedding((ii // f) * s + jj // f, v, sparse=self.sparse_values).float()
        return E

    @property
    def shifted(self):
        return self.mode != "oracle"

    def reset_parameters(self):
        # W_q 从随机投影出发（可学习）；子键按 Lample 等人的均匀初始化（打分时归一化，只有方向起作用）；
        # value 很小 ⇒ 初始时几乎不扰动底座。
        nn.init.normal_(self.w_q.weight, std=self.d_model ** -0.5)
        bound = (self.keys.shape[-1]) ** -0.5
        nn.init.uniform_(self.keys, -bound, bound)
        nn.init.normal_(self.values, std=self.d_model ** -0.5)

    def standardize(self, h):
        """逐位置操作：(RMSNorm(h) − μ) / σ，μ、σ 是固定 buffer。"""
        return (self.query_norm(h) - self.q_mu) / self.q_sigma

    def query_halves(self, h):
        """h: (B,T,D) → L2 归一化后的两半 query，各 (B,T,d_q/2)。"""
        q = self.w_q(self.standardize(h))
        return tuple(F.normalize(part, dim=-1) for part in q.chunk(2, dim=-1))

    def half_cos(self, h, halves=None):
        """h: (B,T,D) → 两半各自对子键的余弦，各 (B,T,n_sub)。"""
        q1, q2 = self.query_halves(h) if halves is None else halves
        keys = F.normalize(self.keys, dim=-1)
        return q1 @ keys[0].t(), q2 @ keys[1].t()

    def spectral_loss(self, halves):
        """查询谱熵正则：每一半 −log((tr C)² / ‖C‖_F²) 再平均，C 是这批 query（L2 归一化后）的协方差。
        (tr C)²/‖C‖_F² = (Σλ)²/Σλ² 是参与率 = exp(2 阶 Rényi 谱熵)，均匀谱时 = 维数，压到一个方向时 = 1。
        shift 组只用真正做选择的 q（位置 0..T-2，与 balance_loss 一致）。只在训练时由 train.py 加进 loss。"""
        total = 0.0
        for q in halves:
            if self.shifted:
                q = q[:, :-1]
            x = q.reshape(-1, q.shape[-1])
            x = x - x.mean(0, keepdim=True)
            c = x.t() @ x / x.shape[0]
            total = total - torch.log(c.diagonal().sum().pow(2) / c.pow(2).sum().clamp(min=1e-30))
        return total / len(halves)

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
        τ 取 detach：top-k 对 τ 不变，辅助损失只该推子键方向和 W_q，不该改 softmax 锐度。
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
        """s1[i]+s2[j] 的精确 top-k（和的 top-k 的两个下标必在各自那一半的 top-k 里）。返回可导的分数和 (i, j)。
        小表（n_sub < topk，例如 8²、16²）每半取全部 n_sub 个候选，再从 n_sub² 个组合里取 top-k，仍然精确；
        n_sub ≥ topk 时与原实现逐位相同。"""
        k = self.topk
        P = min(k, self.n_sub)
        v1, i1 = s1.topk(P, dim=-1)
        v2, i2 = s2.topk(P, dim=-1)
        combined = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)   # (B,T,P*P)
        best, pos = combined.topk(k, dim=-1)
        ii = i1.gather(-1, pos // P)
        jj = i2.gather(-1, pos % P)
        return best, ii, jj

    def explore_product(self, s1, s2):
        """训练期探索（HANDOFF_EXPLORE.md §2）：s1[i]+s2[j] 的精确 top-pool（两半各取 min(pool, n_sub) 再组合，
        理由同 topk_product），保留前 topk−explore_k 条，再从其余 pool−(topk−explore_k) 名里均匀无放回抽 explore_k 条
        （放在最后）。索引在无梯度下选，分数从可导的 s1、s2 gather（与 topk_product 的 best 数值逐位相同）。
        抽样用独立的生成器，种子 = self.explore_seed（train.py 按 seed、全局步、微步给定）：不消耗全局随机数，续跑可复现。
        s1、s2 必须是做选择的那组打分（shift 组 = 右移后的 q_{t-1} 打分），这里不接触 h_t。"""
        if self.explore_seed is None:
            raise RuntimeError("explore_k > 0 in training mode needs explore_seed (set by train.py per micro batch)")
        pool, k, keep = self.explore_pool, self.topk, self.topk - self.explore_k
        P = min(pool, self.n_sub)
        B, T, _ = s1.shape
        with torch.no_grad():
            v1, i1 = s1.topk(P, dim=-1)
            v2, i2 = s2.topk(P, dim=-1)
            ii_all = torch.empty(B, T, pool, dtype=torch.long, device=s1.device)
            jj_all = torch.empty_like(ii_all)
            chunk = max(1, (1 << 24) // (B * P * P))   # 按时间分块，组合打分最多约 2^24 个数
            for t in range(0, T, chunk):
                comb = (v1[:, t:t + chunk].unsqueeze(-1) + v2[:, t:t + chunk].unsqueeze(-2)).flatten(-2)
                pos = comb.topk(pool, dim=-1).indices
                ii_all[:, t:t + chunk] = i1[:, t:t + chunk].gather(-1, pos // P)
                jj_all[:, t:t + chunk] = i2[:, t:t + chunk].gather(-1, pos % P)
            g = torch.Generator(device=s1.device).manual_seed(int(self.explore_seed))
            r = torch.rand(B, T, pool - keep, generator=g, device=s1.device)
            pick = r.topk(self.explore_k, dim=-1).indices + keep      # 最大的 explore_k 个均匀数 = 均匀无放回抽样
            sel = torch.cat([torch.arange(keep, device=s1.device).expand(B, T, keep), pick], dim=-1)
            ii, jj = ii_all.gather(-1, sel), jj_all.gather(-1, sel)
            if self.probe_capture:
                self.probe_data = {"top": (ii_all * self.n_sub + jj_all).cpu(), "picked": pick.cpu()}
        best = s1.gather(-1, ii) + s2.gather(-1, jj)
        return best, ii, jj

    def forward(self, h):
        with torch.autocast(device_type=h.device.type, enabled=False):
            hf = h.float()
            halves = self.query_halves(hf)
            c1, c2 = self.half_cos(hf, halves)
            tau = self.log_temp.exp()
            s1, s2 = tau * c1, tau * c2
            if self.mode == "oracle":
                logits, ii, jj = self.topk_product(s1, s2)
            else:
                self.explore_active = self.explore_k > 0 and self.training
                if self.explore_active:
                    prev_logits, ii, jj = self.explore_product(shift_right(s1), shift_right(s2))
                else:
                    prev_logits, ii, jj = self.topk_product(shift_right(s1), shift_right(s2))
                if self.mode == "shift_strict":
                    logits = prev_logits
                else:
                    now = s1.gather(-1, ii) + s2.gather(-1, jj)   # 用 q_t 给同一批 k 条重新打分
                    logits = now if self.mode == "shift_rescore" else now + prev_logits
            idx = ii * self.n_sub + jj
            B, T, k = idx.shape
            if self.track_usage:   # index_add_ 不需要同步；shift 组的位置 0 不读记忆，不计
                flat = (idx[:, 1:] if self.shifted else idx).reshape(-1)
                self.usage.index_add_(0, flat, torch.ones_like(flat, dtype=self.usage.dtype))
            self.sink_mean = None
            self.explore_mass = None
            if self.readout == "attn_sink":
                comp_cos = None
                if self.route_grad_beta > 0 and torch.is_grad_enabled():   # 只有 shift_strict（构造时已检查）
                    comp_cos = shift_right(c1).gather(-1, ii) + shift_right(c2).gather(-1, jj)
                m, weights = attn_sink_read(self, hf, idx, logits, comp_cos)
            else:
                weights = logits.softmax(dim=-1)
                if self.values.dtype == torch.float32:
                    m = F.embedding_bag(idx.reshape(-1, k), self.values, per_sample_weights=weights.reshape(-1, k),
                                        mode="sum", sparse=self.sparse_values).view(B, T, -1)
                else:   # bf16 表（只配稀疏更新）：见 Bf16BagRead
                    m = Bf16BagRead.apply(idx.reshape(-1, k), self.values, weights.reshape(-1, k)).view(B, T, -1)
            if self.shifted:
                valid = torch.ones(1, T, 1, device=h.device)
                valid[:, 0] = 0
                m = m * valid
            if self.use_gate:
                alpha = gate_alpha(self, hf, m)
            else:   # 不加门：直接 h + m（Lngram 的做法；"不取"由 sink 负责）
                alpha = torch.ones(1, 1, 1, device=h.device)
            out = hf + alpha * m
            self.alpha_mean = alpha.detach().mean()   # 训练日志用（留在 GPU 上，不同步）；全部通道的均值；无门时 = 1
            # 负载均衡辅助损失：只在训练模式且 balance=True 时算（train.py 打开），不影响 out
            self.aux_loss = self.balance_loss(c1, c2, ii, jj) if self.balance and self.training else None
            self.spec_loss = self.spectral_loss(halves) if self.spectral and self.training else None
            if self.record:
                self._record(s1, s2, idx, weights, m, alpha, hf)
        return out.to(h.dtype)

    @torch.no_grad()
    def _record(self, s1, s2, idx, weights, m, alpha, h):
        last = {"idx": idx.detach(), "weights": weights.detach(), "m": m.detach(),
                "alpha": alpha.detach().mean(-1).expand(m.shape[:2]), "sink": self.sink_mean,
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
        h_t ← h_t + α_t ⊙ v，α_t = σ(W_g · [RMSNorm(h_t); RMSNorm(v)] + b)。
    v 是常数，RMSNorm(v) 那一半只相当于偏置，所以它就是 σ(W_h·RMSNorm(h_t) + b') ⊙ v：一个约 d² 参数、
    依赖 h_t 的小 adapter，不再是"只加一个偏置"。它回答的是"不查表、只做一个便宜的逐通道变换能拿多少"；
    没有查询、没有检索，记忆组里这部分不需要语义查表也能拿到。
    报告用它当 Base 计算保留率 = (C − Shifted) / (C − Oracle)，即扣掉这部分之后真正来自查表的保留率。
    v 的初始化与记忆 value 表的每一行相同（std = d^-1/2）。只用当前位置的 h_t，没有跨位置的信息流。"""

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.value = nn.Parameter(torch.empty(d_model))
        init_gate(self, d_model)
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
