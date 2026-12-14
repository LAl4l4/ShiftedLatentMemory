"""value 表的稀疏更新：每一步只更新被读到的行（embedding_bag sparse=True 给出稀疏梯度）。

为什么：value 表是 N×d 的大表，每一步只有 batch·T·k 次读取落在少数行上。稠密 AdamW 每一步都要读写整张表
和它的两份状态（每个参数约 16 字节：参数 + 稠密梯度 + m + v），N 一大显存和带宽都被它吃掉；
而且没被读到的行也会被陈旧的动量继续推着走。

RowwiseAdagrad（TorchRec / FBGEMM 训练大 embedding 表的标准做法）：
  每行一个累计平方梯度标量 G_r（行内取均值），只更新这一步被读到的行：
      G_r ← G_r + mean_j g_rj²
      w_r ← w_r − lr · g_r / (√G_r + eps)
  状态只有 N 个 fp32 标量；读得少的行 G_r 小、步长保持大，读得多的行步长自动变小。

bf16 存储：value 表可以存成 bf16（每参数 2 字节）。更新在 fp32 里算，写回时用随机舍入：
小于半个 ulp 的更新不会被系统性地舍掉（就地舍入时 lr·g/√G 很小的后期更新会全部丢失），且期望无偏。
随机数来自 torch 的全局 RNG（CUDA 上是 CUDA RNG），存档里已经保存，续跑仍然逐位一致。
"""

import torch


def stochastic_round_bf16(x):
    """fp32 → bf16 随机舍入：在被截掉的低 16 位上加均匀随机数再截断。符号-数值表示下对负数同样无偏。"""
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint_like(bits, 0, 1 << 16)
    return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)


class RowwiseAdagrad(torch.optim.Optimizer):
    def __init__(self, params, lr=0.01, eps=1e-8):
        super().__init__(params, {"lr": lr, "eps": eps})

    def load_state_dict(self, state_dict):
        """torch 的 Optimizer.load_state_dict 会把浮点状态转成参数的 dtype：bf16 的 value 表会让 fp32 累计量
        在续跑时被截成 bf16。这里在父类加载之后把原始 fp32 累计量放回去。"""
        sums = {int(k): v["sum"] for k, v in state_dict["state"].items() if "sum" in v}
        super().load_state_dict(state_dict)
        params = [p for g in self.param_groups for p in g["params"]]
        for k, s in sums.items():
            self.state[params[k]]["sum"] = s.to(device=params[k].device, dtype=torch.float32).clone()

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, eps = group["lr"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if not p.grad.is_sparse:
                    raise ValueError("RowwiseAdagrad expects a sparse gradient (embedding_bag sparse=True)")
                g = p.grad.coalesce()   # 合并同一行的多次读取
                all_rows, all_vals = g.indices()[0], g.values()
                state = self.state[p]
                if "sum" not in state:
                    state["sum"] = torch.zeros(p.shape[0], dtype=torch.float32, device=p.device)
                acc = state["sum"]
                # 按行分块：一步读到的行可达几十万行，一次性转 fp32、随机舍入的临时张量要几 GB（本机 8 GB 卡会 OOM）。
                # 每行的更新互不依赖，分块与一次算完数学上相同（随机舍入的噪声按块依次生成，同样可由存档的 RNG 复现）。
                chunk = max(1, (1 << 24) // p.shape[1])
                for s in range(0, all_rows.numel(), chunk):
                    rows, gv = all_rows[s:s + chunk], all_vals[s:s + chunk].float()
                    acc_rows = acc.index_select(0, rows) + gv.pow(2).mean(1)
                    acc.index_copy_(0, rows, acc_rows)
                    new = p.index_select(0, rows).float() - lr * gv / (acc_rows.sqrt() + eps).unsqueeze(1)
                    if p.dtype == torch.bfloat16:
                        new = stochastic_round_bf16(new)
                    p.index_copy_(0, rows, new.to(p.dtype))


class MultiOptimizer:
    """把几个优化器包成一个：step / zero_grad / state_dict / load_state_dict / param_groups。
    每个 param group 带 base_lr；学习率日程按 g["lr"] = g["base_lr"] × 日程系数 统一缩放。"""

    def __init__(self, optimizers):
        self.optimizers = optimizers
        for o in optimizers:
            for g in o.param_groups:
                g.setdefault("base_lr", g["lr"])

    @property
    def param_groups(self):
        return [g for o in self.optimizers for g in o.param_groups]

    def step(self):
        for o in self.optimizers:
            o.step()

    def zero_grad(self, set_to_none=True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state):
        if len(state["optimizers"]) != len(self.optimizers):
            raise ValueError("checkpoint optimizer layout does not match")
        for o, s in zip(self.optimizers, state["optimizers"]):
            o.load_state_dict(s)
