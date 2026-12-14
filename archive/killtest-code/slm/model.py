"""冻结的 Qwen3 + 三选一：不加（frozen）、LoRA、或在第 ℓ 层输入处注入的记忆层。

记忆用第 ℓ 层的 forward pre-hook 接入：拿到第 ℓ 层将要接收的 hidden_states（= 第 ℓ 层输入 h，用它算 q），
换成 h + α·m 再交给第 ℓ 层。第 0..ℓ-1 层没有可训练参数、输入也不需要梯度，autograd 不会为它们建图、不存激活。

loss 在最后的隐状态上分块算交叉熵（词表 151,936，完整 logits 约 5 GB）；训练时每块 checkpoint，只留隐状态。
"""

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from slm.lora import apply_lora
from slm.memory import MODES, ConstBias, ProductKeyMemory

QWEN = "Qwen/Qwen3-0.6B-Base"
QWEN_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
ARMS = ("frozen", "lora", "const_bias", *MODES)   # const_bias：N=1 零检索对照（见 memory.ConstBias）


def causal_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """纯因果注意力（我们的窗口都是定长：无 padding、无 KV cache）。先展开 KV，再 is_causal=True。
    HF 自带的 sdpa 会传 enable_gqa，在 Windows（没有 flash）上退回 math 内核（慢约 5 倍）；
    这样 Windows 走 mem-efficient，Linux 走 flash。"""
    if attention_mask is not None or query.shape[2] != key.shape[2]:
        raise ValueError("causal_sdpa only supports unpadded full-sequence forward passes without a KV cache")
    rep = query.shape[1] // key.shape[1]
    if rep > 1:   # 与 HF repeat_kv 的排布相同：query 头 j 用 KV 头 j // rep
        key = key.repeat_interleave(rep, dim=1)
        value = value.repeat_interleave(rep, dim=1)
    out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def register_attention():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    AttentionInterface.register("causal_sdpa", causal_sdpa)
    AttentionMaskInterface.register("causal_sdpa", lambda *args, **kwargs: None)


def load_qwen(name=QWEN, revision=QWEN_REVISION, dtype=torch.bfloat16, device="cpu"):
    from transformers import AutoModelForCausalLM

    register_attention()
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype, attn_implementation="causal_sdpa")
    return model.to(device)


def _token_ce(h, weight, y, fp32_logits):
    if fp32_logits:
        logits = h.float() @ weight.float().t()
    else:
        logits = (h @ weight.t()).float()
    return F.cross_entropy(logits, y, reduction="none")


class _StopForward(Exception):
    """校准时拿到第 ℓ 层输入后立刻停止前向。"""


class MemoryLM(nn.Module):
    def __init__(self, base, arm, layer=14, n_sub=512, d_q=512, topk=32, lora_r=64, lora_alpha=128,
                 learn_wq=False, seed=None, gate="scalar"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; options {ARMS}")
        self.base, self.arm, self.layer = base, arm, layer
        base.requires_grad_(False)
        base.eval()   # Qwen3 没有 dropout，这里只是固定状态
        self.memory = None   # 只有 PKM 记忆组有（校准、路由诊断都靠它）
        self.const = None    # 只有 const_bias 组有
        if arm == "lora":
            apply_lora(base, lora_r, lora_alpha)
        elif arm in MODES or arm == "const_bias":
            d_model = base.config.hidden_size
            device = base.model.embed_tokens.weight.device
            if seed is not None:   # 所有记忆组从同一个随机初始化出发（同一个 W_q、同样的初始子键和 value）
                torch.manual_seed(seed)
            if arm == "const_bias":
                self.const = ConstBias(d_model, gate=gate).to(device)
            else:
                self.memory = ProductKeyMemory(d_model, arm, n_sub=n_sub, d_q=d_q, topk=topk,
                                               learn_wq=learn_wq, gate=gate).to(device)
            self.hook = base.model.layers[layer].register_forward_pre_hook(self._inject, with_kwargs=True)

    def _inject(self, module, args, kwargs):
        inject = self.memory if self.memory is not None else self.const
        if args:
            return (inject(args[0]), *args[1:]), kwargs
        kwargs["hidden_states"] = inject(kwargs["hidden_states"])
        return args, kwargs

    @torch.no_grad()
    def calibrate(self, batches, eps=1e-5):
        """一次算好查询标准化的统计量：第 ℓ 层输入 h 的 RMSNorm(h) 逐维均值 μ 和标准差 σ，写进记忆的固定 buffer。
        底座冻结，这些统计量本来就不随训练变化。只跑到第 ℓ 层就停（不经过记忆、不需要后面的层）。"""
        mem, layer = self.memory, self.base.model.layers[self.layer]
        acc = {"n": 0, "s": 0.0, "ss": 0.0}

        def grab(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            x = mem.query_norm(h).double().reshape(-1, h.shape[-1])
            acc["n"] += x.shape[0]
            acc["s"] = acc["s"] + x.sum(0)
            acc["ss"] = acc["ss"] + (x * x).sum(0)
            raise _StopForward

        self.hook.remove()
        handle = layer.register_forward_pre_hook(grab, with_kwargs=True)
        try:
            for x in batches:
                try:
                    self.hidden(x)
                except _StopForward:
                    pass
        finally:
            handle.remove()
            self.hook = layer.register_forward_pre_hook(self._inject, with_kwargs=True)
        mu = acc["s"] / acc["n"]
        sigma = (acc["ss"] / acc["n"] - mu * mu).clamp(min=0).add(eps).sqrt()
        mem.q_mu.copy_(mu.float())
        mem.q_sigma.copy_(sigma.float())
        return acc["n"]

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def hidden(self, input_ids):
        return self.base.model(input_ids=input_ids, use_cache=False).last_hidden_state

    def token_nll(self, input_ids, chunk=1024, fp32_logits=False):
        """逐 token NLL (B, T-1)，对应位置 1..T-1。训练时每块 checkpoint，不保留完整 logits。"""
        h = self.hidden(input_ids)[:, :-1]
        y = input_ids[:, 1:]
        B, T1, D = h.shape
        h, y = h.reshape(-1, D), y.reshape(-1)
        weight = self.base.lm_head.weight
        parts = []
        for s in range(0, len(y), chunk):
            args = (h[s:s + chunk], weight, y[s:s + chunk], fp32_logits)
            if torch.is_grad_enabled() and h.requires_grad:
                parts.append(checkpoint(_token_ce, *args, use_reentrant=False))
            else:
                parts.append(_token_ce(*args))
        return torch.cat(parts).view(B, T1)
