"""训练并评测一组（frozen / lora / const_bias / oracle / shift_strict / shift_rescore / shift_rescore_sum）。

所有组同一份数据、同一数据顺序（同 seed）、同样步数、同一批评测窗口。frozen 只评测。
不用 autocast：底座本身就是 bf16，记忆模块内部用 fp32，LoRA 按输入 dtype 转换。

  python -m slm.train --arm oracle --data data/prepared --out runs/oracle
  python -m slm.train --arm oracle --data data/prepared --out runs/bench-oracle --bench 20   # 只量吞吐

输出（--out）：
  config.json、metrics.jsonl（训练曲线）、final.json（评测 NLL、吞吐、峰值显存、记忆诊断）、
  eval_windows.npy（每个窗口的 NLL 和与 token 数，配对 bootstrap 用）、eval_token_nll.npy（float16 逐 token NLL）、
  trainable.pt（只含可训练参数，--save-dtype）
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import random
import time

import numpy as np
import torch

from slm.data import TokenStream
from slm.memory import GATE, MODES, P_BINS, effective_rank, new_route_stats, routing_stats
from slm.model import ARMS, QWEN, QWEN_REVISION, MemoryLM, load_qwen
from slm.sparse_optim import MultiOptimizer, RowwiseAdagrad

DEFAULT_LR = {"lora": 2e-4}   # 记忆组默认 1e-3


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default=QWEN)
    p.add_argument("--revision", default=QWEN_REVISION)
    p.add_argument("--layer", type=int, default=14)
    p.add_argument("--n-sub", type=int, default=512, help="条目数 N = n_sub²")
    p.add_argument("--d-q", type=int, default=512)
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--hier-sides", default="",
                   help="分级 value 表的各粗层边长，逗号分隔（空 = 关闭），如 1,8,16,32 配 --n-sub 64："
                        "value = V64[i,j] + Σ_s V_s[粗格]，s=1 为全局共享层。最小的 s>1 层随机初始化，其余零初始化。"
                        "只支持 attn_sink 读出")
    p.add_argument("--hier-lr-scale", type=float, default=1.0,
                   help="分级时每一层 value 表的学习率 = --value-lr × 此值（逐行 Adagrad 每层首步约为 lr，"
                        "取 1/层数 时各层合计的首步与单表相当）")
    p.add_argument("--readout", choices=("softmax", "attn_sink"), default="softmax",
                   help="记忆读出：softmax = 选择打分 softmax 加权求和；attn_sink = 仿 Lngram v2，取回的 value 各自算 key，"
                        "h_t 的 query 逐条注意力加权，外加零值 sink（见 slm/memory.py attn_sink_read）")
    p.add_argument("--no-gate", action="store_true", help="记忆组不加双看逐通道门，直接 h + m")
    p.add_argument("--route-grad-beta", type=float, default=0.0,
                   help="低权重候选的预取梯度补偿指数 β（HANDOFF_EXPLORE.md §1）：前向不变，反向按头把打分梯度乘 "
                        "min(cap, p^−β)、逐 token 等范数，只传给预取的 W_q 和子键；0 = 原反向。只支持 shift_strict + attn_sink")
    p.add_argument("--route-grad-cap", type=float, default=32.0, help="补偿增益在等范数缩放前的上限")
    p.add_argument("--explore-k", type=int, default=0,
                   help="训练期探索：top-(topk−k) 加从精确 top-pool 的其余名次里均匀抽 k 条；评测仍是确定性 top-k。0 = 关闭")
    p.add_argument("--explore-pool", type=int, default=128, help="探索的候选池大小（精确 top-pool）")
    p.add_argument("--probe-step", type=int, default=100,
                   help="探索组：在这一步的第一个 micro batch 记下抽到的候选，训练结束后对同一批上下文做无探索 top-k，"
                        "统计抽到且原排名 > topk 的行的入选率（对照：同上下文、同名次段未抽中的行）；0 = 不做")
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=float, default=128)
    p.add_argument("--lr", type=float, default=None, help="默认：记忆组 1e-3，LoRA 2e-4")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--min-lr-ratio", type=float, default=0.1, help="余弦衰减终点 = lr × 此值")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8, help="每个优化步的窗口数")
    p.add_argument("--micro", type=int, default=8, help="每次前向的窗口数（梯度累积 = batch/micro）")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=None, help="覆盖 --epochs")
    p.add_argument("--stop-after", type=int, default=None,
                   help="短程：学习率按完整长度（--steps/--epochs）的日程走，但只训练这么多步就停下评测")
    p.add_argument("--balance-weight", type=float, default=0.1,
                   help="记忆组的负载均衡辅助损失权重（Switch 式，均匀时值为 1）；0 = 不加。"
                        "N=256² 短程：0.01 时前 1% 占比停在 0.09（离 0.10 太近），0.1 时 0.056，NLL 几乎不变")
    p.add_argument("--entropy-weight", type=float, default=0.1,
                   help="记忆组的查询谱熵正则权重：loss += w × (−log 参与率)，两半平均（见 slm/memory.py spectral_loss）；0 = 不加。"
                        "N=512²、500 步（runs/ent500）：0 时有效秩 174 → 90、前 1% 占比 0.125 不过关；0.01 时 221、0.090；0.1 时 239、0.080，NLL 不变")
    p.add_argument("--value-optim", choices=("adam", "rowwise_adagrad"), default="adam",
                   help="记忆 value 表的优化器：adam = 稠密 AdamW（与其他参数同组，kill-test 用的）；"
                        "rowwise_adagrad = 稀疏更新，只更新被读到的行，每行一个状态标量（见 slm/sparse_optim.py）")
    p.add_argument("--value-lr", type=float, default=None,
                   help="value 表的学习率（按同一个 warmup + 余弦日程缩放）；默认 adam 时 = --lr，rowwise_adagrad 时 0.1"
                        "（runs/sparse500：512²、500 步，0.003 / 0.01 / 0.03 / 0.1 / 0.3 → 0.1 起收益变小、0.3 时门控 α 掉到 0.45）")
    p.add_argument("--value-dtype", choices=("fp32", "bf16"), default="fp32",
                   help="value 表的存储精度；bf16 只能配 rowwise_adagrad（更新在 fp32 里算、随机舍入写回）")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-windows-periodic", type=int, default=128, help="训练中途评测只用前 N 个窗口")
    p.add_argument("--eval-windows", type=int, default=None, help="最终评测的窗口数；默认全部")
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--calib-windows", type=int, default=64, help="计算查询标准化 μ、σ 用的训练窗口数")
    p.add_argument("--diag-windows", type=int, default=32, help="路由统计（覆盖率等）用的评测窗口数，各测量点相同")
    p.add_argument("--ce-chunk", type=int, default=512)
    p.add_argument("--fused-ce", action="store_true",
                   help="训练时用融合 CE（前向里算好 dh，lm_head 2 次 GEMM、不落 fp32 logits）；评测不变")
    p.add_argument("--compile", action="store_true", help="对每个 decoder 层的 forward 做 torch.compile")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bench", type=int, default=0, help=">0：只量吞吐（预热 3 步后计时这么多步），写 bench.json")
    p.add_argument("--save-dtype", choices=("bf16", "fp32", "none"), default="bf16")
    p.add_argument("--ckpt-dir", type=Path, default=None,
                   help="中途存档目录（Colab 上放 Drive）。里面有存档就自动续跑；两个槽位轮换写，掉线不会写坏唯一的存档")
    p.add_argument("--ckpt-every", type=int, default=1000, help="每多少步存一次档（须是 --log-every 的倍数）")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-gpu-gb", type=float, default=None,
                   help="PyTorch 显存硬上限（GB）。Windows 驱动默认把超出显存的部分挪到系统内存（Sysmem Fallback），"
                        "缓存分配器碎片一多就会吃掉几十 GB 内存卡死机器；设了上限，到顶先清缓存重试，仍不够就直接 OOM")
    args = p.parse_args(argv)
    if args.batch % args.micro:
        raise ValueError("--batch must be a multiple of --micro")
    if args.lr is None:
        args.lr = DEFAULT_LR.get(args.arm, 1e-3)
    if args.ckpt_dir is not None and (args.ckpt_every <= 0 or args.ckpt_every % args.log_every):
        raise ValueError("--ckpt-every must be a positive multiple of --log-every")
    if args.route_grad_beta < 0 or args.route_grad_cap < 1:
        raise ValueError("--route-grad-beta must be >= 0 and --route-grad-cap >= 1")
    if not 0 <= args.explore_k < args.topk:
        raise ValueError("--explore-k must be in [0, --topk)")
    if args.explore_k and not (args.topk <= args.explore_pool <= args.n_sub ** 2
                               and args.explore_pool - (args.topk - args.explore_k) >= args.explore_k):
        raise ValueError("--explore-pool must be in [--topk, n_sub²] and leave at least --explore-k rows to sample")
    if (args.route_grad_beta > 0 or args.explore_k > 0) and (args.arm != "shift_strict" or args.readout != "attn_sink"):
        raise ValueError("--route-grad-beta / --explore-k are only implemented for --arm shift_strict --readout attn_sink")
    return args


CKPT_SLOTS = ("ckpt-a.pt", "ckpt-b.pt")
# 后加的开关：取默认值时不写进续跑指纹，旧存档（指纹里没有这些键）照样能接上
FINGERPRINT_DEFAULTS = {"readout": "softmax", "no_gate": False, "route_grad_beta": 0.0, "route_grad_cap": 32.0,
                        "explore_k": 0, "explore_pool": 128, "fused_ce": False, "compile": False, "hier_sides": "",
                        "hier_lr_scale": 1.0}


def save_ckpt(args, step, model, opt, t_train, routing_init, metrics_path, diag=None):
    """存完整训练状态：可训练参数（fp32）、优化器状态、已完成步数、RNG、累计训练时间、metrics.jsonl 全文。
    写到比当前最新存档旧的那个槽位：先写 .tmp 再改名，掉线时另一个槽位仍完好。"""
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    slots = [(p, _ckpt_step(p)) for p in (args.ckpt_dir / s for s in CKPT_SLOTS)]
    target = min(slots, key=lambda s: -1 if s[1] is None else s[1])[0]
    state = {
        "step": step,
        "trainable": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
        "buffers": {n: b.detach().cpu() for n, b in model.named_buffers() if not n.startswith("base.")},
        "opt": opt.state_dict(),
        "rng": {"torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(), "python": random.getstate()},
        "t_train": t_train,
        "routing_init": routing_init,
        "diag": diag,   # 新增诊断状态：探针候选、补偿诊断的累计量（续跑后接着累计）
        "metrics": metrics_path.read_text(encoding="utf-8") if metrics_path.exists() else "",
        "fingerprint": run_fingerprint(args),
    }
    t0 = time.time()
    tmp = target.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(target)
    (args.ckpt_dir / (target.stem + ".step")).write_text(str(step), encoding="utf-8")
    print(f"  checkpoint step {step} -> {target} ({time.time() - t0:.0f}s)", flush=True)


def _ckpt_step(path):
    marker = path.with_name(path.stem + ".step")
    if not path.exists() or not marker.exists():
        return None
    try:
        return int(marker.read_text(encoding="utf-8").strip())
    except ValueError:
        return None


def run_fingerprint(args):
    """决定训练轨迹的全部设置（含数据哈希）；续跑时必须完全一致，否则拒绝接上旧存档。"""
    skip = {"out", "ckpt_dir", "ckpt_every", "device", "log_every", "max_gpu_gb"}
    keep = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            if k not in skip and not (k in FINGERPRINT_DEFAULTS and v == FINGERPRINT_DEFAULTS[k])}
    if args.explore_k == 0:   # 不探索时探针不运行，不影响轨迹
        keep.pop("probe_step", None)
    keep["data"] = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))["splits"]["train"]["tokens_sha256"]
    return json.dumps(keep, sort_keys=True)


def load_latest_ckpt(args):
    """按步数从新到旧尝试两个槽位，返回第一个能完整读出、且和本次运行匹配的存档；没有则 None。"""
    if args.ckpt_dir is None or not args.ckpt_dir.exists():
        return None
    slots = sorted(((s, p) for p in (args.ckpt_dir / n for n in CKPT_SLOTS) if (s := _ckpt_step(p)) is not None),
                   reverse=True)
    for step, path in slots:
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:   # 写到一半掉线的槽位
            print(f"  checkpoint {path} unreadable ({type(e).__name__}); trying the other slot", flush=True)
            continue
        if state["step"] != step or state["fingerprint"] != run_fingerprint(args):
            raise ValueError(f"checkpoint {path} was written by a run with different settings; "
                             f"delete {args.ckpt_dir} to start over")
        return state
    return None


def lr_at(step, total, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, total - args.warmup)
    return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_gb(device):
    return torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0


def reserved_gb(device):
    """缓存分配器实际占着的显存（含碎片）；比 peak_gb 大很多说明碎片严重。"""
    return torch.cuda.memory_reserved(device) / 2**30 if device.type == "cuda" else 0.0


@torch.no_grad()
def evaluate(model, data, args, device, max_windows=None, full=False):
    """评测 NLL；记忆组同时给出诊断：
    - routing：覆盖率 / 前 1% 条目读取占比 / 熵，只在前 args.diag_windows 个评测窗口上统计，
      所以初始化、训练中、最终各测量点的读取量相同、可以直接比较；
    - adjacent_overlap：topk(q_{t-1}) 与 topk(q_t) 的重合率，在全部评测窗口上平均（不含位置 0）。"""
    starts = data.eval_starts()[:max_windows]
    sums, counts, token_nll = [], [], []
    mem = model.memory
    diag = {"alpha": 0.0, "top1_weight": 0.0, "positions": 0, "overlap": 0.0, "overlap_n": 0}
    if mem is not None:
        mem.record = True
        usage = torch.zeros(mem.n_sub ** 2, device=device)
        d_half = mem.w_q.out_features // 2
        q_sum = torch.zeros(2, d_half, dtype=torch.float64, device=device)      # 查询有效秩：每一半的一阶、二阶矩
        q_outer = torch.zeros(2, d_half, d_half, dtype=torch.float64, device=device)
        q_n = 0
    for i in range(0, len(starts), args.eval_batch):
        x = data.batch(starts[i:i + args.eval_batch]).to(device)
        nll = model.token_nll(x, chunk=args.ce_chunk, fp32_logits=True)
        sums.append(nll.double().sum(1).cpu())
        counts.append(torch.full((len(x),), nll.shape[1], dtype=torch.float64))
        if full:
            token_nll.append(nll.half().cpu())
        if model.const is not None:
            diag["alpha"] += model.const.alpha_mean.item() * x.shape[0] * x.shape[1]
            diag["positions"] += x.shape[0] * x.shape[1]
        if mem is not None:
            last = mem.last
            lo = 1 if mem.shifted else 0      # shift 组在位置 0 没有记忆，统计时去掉
            diag["alpha"] += last["alpha"][:, lo:].sum().item()
            diag["top1_weight"] += last["weights"][:, lo:].max(-1).values.sum().item()
            if last.get("sink") is not None:   # attn_sink 读出：sink 占的注意力（头、位置平均）
                diag["sink"] = diag.get("sink", 0.0) + last["sink"].item() * last["alpha"][:, lo:].numel()
            diag["positions"] += last["alpha"][:, lo:].numel()
            diag["overlap"] += last["overlap"][:, 1:].sum().item()
            diag["overlap_n"] += last["overlap"][:, 1:].numel()
            keep = max(0, min(len(x), args.diag_windows - i))
            if keep:
                flat = last["idx"][:keep, lo:].reshape(-1)
                usage.index_add_(0, flat, torch.ones_like(flat, dtype=usage.dtype))
                q = last["q"][:keep].reshape(-1, 2, d_half).double()
                q_sum += q.sum(0)
                q_outer += torch.einsum("nhi,nhj->hij", q, q)
                q_n += q.shape[0]
    if mem is not None:
        mem.record = False
        mem.last = {}
    sums, counts = torch.cat(sums), torch.cat(counts)
    result = {"nll": (sums.sum() / counts.sum()).item(), "tokens": int(counts.sum()), "windows": len(starts)}
    result["ppl"] = math.exp(result["nll"])
    if model.const is not None:   # 不放进 "memory"：报告和闸门把 "memory" 当 PKM 读路由统计
        result["const"] = {"alpha_mean": diag["alpha"] / max(1, diag["positions"]),
                           "value_norm": model.const.value.norm().item()}
    if mem is not None:
        n = max(1, diag["positions"])
        result["memory"] = {
            "alpha_mean": diag["alpha"] / n,
            "top1_weight_mean": diag["top1_weight"] / n,
            "adjacent_overlap": diag["overlap"] / max(1, diag["overlap_n"]),
            "routing": {**routing_stats(usage), "windows": min(len(starts), args.diag_windows)},
        }
        if "sink" in diag:
            result["memory"]["sink_mean"] = diag["sink"] / n
        mean = q_sum / max(1, q_n)
        cov = q_outer / max(1, q_n) - mean.unsqueeze(-1) * mean.unsqueeze(-2)
        result["memory"]["query_erank"] = [effective_rank(cov[i]) for i in range(2)]   # 每一半，满秩 = d_q/2
    arrays = None
    if full:
        arrays = (torch.stack([sums, counts], 1).numpy(), torch.cat(token_nll).numpy())
    return result, arrays


@torch.no_grad()
def calibrate(model, train, args, device):
    """在训练数据上均匀间隔取 args.calib_windows 个窗口，一次算好 μ、σ（与训练的数据顺序无关，所有组相同）。"""
    starts = np.linspace(0, len(train.tokens) - args.seq - 1, args.calib_windows).astype(np.int64).tolist()
    batches = (train.batch(starts[i:i + args.eval_batch]).to(device) for i in range(0, len(starts), args.eval_batch))
    n = model.calibrate(batches)
    mem = model.memory
    print(f"  calibrated query stats on {n:,} train tokens: max |μ| {mem.q_mu.abs().max():.2f}, "
          f"σ range [{mem.q_sigma.min():.3f}, {mem.q_sigma.max():.3f}]", flush=True)
    return n


@torch.no_grad()
def routing_at_init(model, evals, args, device):
    """初始化时（已校准、未训练）的路由诊断；同时测不做标准化（μ=0, σ=1）时的对照，看修复是否有效。"""
    mem = model.memory
    out = {}
    saved = mem.q_mu.clone(), mem.q_sigma.clone()
    for name, (mu, sigma) in (("raw", (torch.zeros_like(saved[0]), torch.ones_like(saved[1]))), ("standardized", saved)):
        mem.q_mu.copy_(mu)
        mem.q_sigma.copy_(sigma)
        res, _ = evaluate(model, evals, args, device, max_windows=args.diag_windows)
        out[name] = {**res["memory"]["routing"], "adjacent_overlap": res["memory"]["adjacent_overlap"], "nll": res["nll"],
                     "query_erank": res["memory"]["query_erank"]}
    for name, r in out.items():
        print(f"  init routing [{name:12s}] coverage {r['coverage']:.3f}  top1% share {r['top1pct_share']:.3f}  "
              f"entropy {r['entropy']:.3f}  adjacent overlap {r['adjacent_overlap']:.3f}  "
              f"query erank {r['query_erank'][0]:.1f}/{r['query_erank'][1]:.1f}", flush=True)
    return out


def main(argv=None):
    args = parse(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows 控制台默认 GBK，报告里有 ⇒ 等字符
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if args.max_gpu_gb and device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        total = torch.cuda.get_device_properties(idx).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gpu_gb * 2**30 / total), idx)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    meta = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    train = TokenStream(args.data / "train.bin", args.seq)
    evals = TokenStream(args.data / "eval.bin", args.seq)
    base = load_qwen(args.model, args.revision, device=device)
    if args.value_dtype == "bf16" and args.value_optim != "rowwise_adagrad":
        raise ValueError("--value-dtype bf16 needs --value-optim rowwise_adagrad")
    if args.value_lr is None:
        args.value_lr = args.lr if args.value_optim == "adam" else 0.1
    sparse_values = args.value_optim != "adam"
    model = MemoryLM(base, args.arm, layer=args.layer, n_sub=args.n_sub, d_q=args.d_q, topk=args.topk,
                     lora_r=args.lora_r, lora_alpha=args.lora_alpha, seed=args.seed, sparse_values=sparse_values,
                     value_dtype=torch.bfloat16 if args.value_dtype == "bf16" else torch.float32,
                     readout=args.readout, use_gate=not args.no_gate, route_grad_beta=args.route_grad_beta,
                     route_grad_cap=args.route_grad_cap, explore_k=args.explore_k, explore_pool=args.explore_pool,
                     hier_sides=[int(x) for x in args.hier_sides.split(",") if x.strip()])
    model.fused_ce = args.fused_ce
    if args.compile:
        model.compile_layers()
    params = model.trainable_parameters()
    n_trainable = sum(p.numel() for p in params)
    accum = args.batch // args.micro
    steps = args.steps if args.steps is not None else int(args.epochs * train.epoch_windows()) // args.batch
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "steps_resolved": steps, "steps_run": min(steps, args.stop_after or steps),
              "accum": accum, "trainable_params": n_trainable, "learn_wq": True,
              "gate": "none" if args.no_gate and args.arm in MODES else GATE,
              "tokens_per_step": args.batch * args.seq, "data_tokens_sha256": meta["splits"]["train"]["tokens_sha256"],
              "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[{args.arm}] trainable {n_trainable / 1e6:.1f}M params, {steps} steps × {args.batch}×{args.seq} tokens, "
          f"lr {args.lr}", flush=True)

    rng = random.Random(args.seed)
    starts = train.epoch_starts(rng)
    opt = None
    sparse_params = model.memory.value_tables() if sparse_values and model.memory is not None else []
    dense_params = [p for p in params if all(p is not s for s in sparse_params)]
    if params:
        fused = device.type == "cuda"
        dense_groups = [{"params": dense_params, "lr": args.lr}]
        if model.memory is not None and args.value_optim == "adam" and args.value_lr != args.lr:
            vals = model.memory.values
            dense_groups = [{"params": [p for p in dense_params if p is not vals], "lr": args.lr},
                            {"params": [vals], "lr": args.value_lr}]
        opts = [torch.optim.AdamW(dense_groups, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0, fused=fused)]
        if sparse_params:
            lr_v = args.value_lr * (args.hier_lr_scale if args.hier_sides else 1.0)
            opts.append(RowwiseAdagrad(sparse_params, lr=lr_v))
        opt = MultiOptimizer(opts)

    calib_tokens = calibrate(model, train, args, device) if model.memory is not None else 0
    config["calib_tokens"] = calib_tokens
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    if args.bench:
        if model.memory is not None:
            model.memory.track_usage = True   # 与正式训练同样的开销
            model.memory.balance = args.balance_weight > 0
            model.memory.spectral = args.entropy_weight > 0
            model.memory.explore_seed = args.seed
        bench(model, train, starts, opt, params, accum, args, device)
        return

    mem = model.memory
    routing_init = None
    resume = load_latest_ckpt(args) if opt is not None else None
    if mem is not None:
        model.eval()
        routing_init = resume["routing_init"] if resume else routing_at_init(model, evals, args, device)
        mem.track_usage = True     # 训练中持续统计读取分布（塌缩可能在训练中才出现）
        mem.usage.zero_()
        mem.balance = args.balance_weight > 0   # 只在训练模式下生效（评测时 model.eval()，不算）
        mem.spectral = args.entropy_weight > 0
        if args.route_grad_beta > 0:
            mem.route_stats = new_route_stats(device)
    route_total = new_route_stats(device) if mem is not None and args.route_grad_beta > 0 else None
    probe_on = mem is not None and args.explore_k > 0 and 0 < args.probe_step <= min(steps, args.stop_after or steps)
    probe = None
    if resume and resume.get("diag"):
        probe = resume["diag"]["probe"]
        if route_total is not None and resume["diag"]["route_total"] is not None:
            for key, v in resume["diag"]["route_total"].items():
                route_total[key] = v.to(device) if torch.is_tensor(v) else v

    metrics_path = args.out / "metrics.jsonl"
    if resume:
        metrics_path.write_text(resume["metrics"], encoding="utf-8")
    metrics = metrics_path.open("a", encoding="utf-8")
    if routing_init and not resume:
        metrics.write(json.dumps({"step": 0, "routing_init": routing_init}) + "\n")
    t_train, window_loss, window_aux, window_spec, window_tokens, t_log = 0.0, [], [], [], 0, time.time()
    window_gn, window_wq_gn, window_key_gn, window_explore = [], [], [], []
    run_steps = min(steps, args.stop_after or steps)
    start_step = 0
    if resume:
        start_step, t_train = resume["step"], resume["t_train"]
        named = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        with torch.no_grad():
            for n, v in resume["trainable"].items():
                named[n].copy_(v.to(device))
            for n, v in resume["buffers"].items():
                buffers[n].copy_(v.to(device))
        opt.load_state_dict(resume["opt"])
        torch.set_rng_state(resume["rng"]["torch"])
        if resume["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(resume["rng"]["cuda"])
        np.random.set_state(resume["rng"]["numpy"])
        random.setstate(resume["rng"]["python"])
        for _ in range(start_step * args.batch):   # 数据顺序接上：跳过已经训练过的窗口
            next(starts)
        if mem is not None:
            mem.usage.zero_()
        config.setdefault("resumed_from", []).append(start_step)
        (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        print(f"  resumed from checkpoint at step {start_step}/{steps}", flush=True)
        del resume
    if opt is not None:
        model.train()
        for step in range(start_step, run_steps):
            t0 = time.time()
            lr = lr_at(step, steps, args)
            for g in opt.param_groups:   # 每组按自己的 base_lr 走同一个日程
                g["lr"] = g["base_lr"] * lr / args.lr
            loss_sum = torch.zeros((), device=device)
            aux_sum = torch.zeros((), device=device)
            spec_sum = torch.zeros((), device=device)
            for i in range(accum):
                batch_starts = [next(starts) for _ in range(args.micro)]
                x = train.batch(batch_starts).to(device, non_blocking=True)
                if mem is not None and args.explore_k > 0:   # 探索抽样的独立随机流：只由 seed、全局步、微步决定
                    mem.explore_seed = (args.seed * 1_000_003 + step * accum + i) % (1 << 62)
                    mem.probe_capture = probe_on and probe is None and step + 1 == args.probe_step and i == 0
                nll, aux, spec = micro_step(model, x, args, accum)
                if mem is not None and mem.probe_capture:
                    probe = {"step": step + 1, "starts": [int(s) for s in batch_starts], **mem.probe_data}
                    mem.probe_capture, mem.probe_data = False, None
                if mem is not None and mem.explore_mass is not None:
                    window_explore.append(mem.explore_mass)
                loss_sum += nll
                if aux is not None:
                    aux_sum += aux
                if spec is not None:
                    spec_sum += spec
            # 稀疏梯度（value 表）不参与裁剪：RowwiseAdagrad 自己按行归一化步长；grad_norm 只含稠密参数
            if mem is not None:   # 预取参数的梯度范数（裁剪前；含负载均衡、谱熵两项）
                window_wq_gn.append(mem.w_q.weight.grad.norm())
                window_key_gn.append(mem.keys.grad.norm())
            grad_norm = torch.nn.utils.clip_grad_norm_(dense_params, args.grad_clip)
            window_gn.append(grad_norm)
            opt.step()
            opt.zero_grad(set_to_none=True)
            window_loss.append(loss_sum)
            window_aux.append(aux_sum)
            window_spec.append(spec_sum)
            window_tokens += args.batch * args.seq
            if (step + 1) % args.log_every == 0 or step + 1 == min(steps, args.stop_after or steps):
                sync(device)
                now = time.time()
                rec = {"step": step + 1, "loss": torch.stack(window_loss).mean().item(), "lr": lr,
                       "grad_norm": grad_norm.item(), "tok_per_s": window_tokens / (now - t_log),
                       "peak_gb": peak_gb(device), "reserved_gb": reserved_gb(device)}
                extra = ""
                if model.const is not None:
                    rec["alpha_mean"] = model.const.alpha_mean.item()
                    rec["value_norm"] = model.const.value.norm().item()
                    extra = f" α {rec['alpha_mean']:.3f} |v| {rec['value_norm']:.3f}"
                if mem is not None:
                    rec["alpha_mean"] = mem.alpha_mean.item()
                    rec["temperature"] = mem.log_temp.exp().item()
                    if mem.sink_mean is not None:
                        rec["sink_mean"] = mem.sink_mean.item()
                    if mem.balance:
                        rec["balance_loss"] = torch.stack(window_aux).mean().item()
                    if mem.spectral:   # 训练批次上 query 的参与率（Rényi-2 有效秩，两半的几何平均）
                        rec["query_pr"] = math.exp(-torch.stack(window_spec).mean().item())
                    # 这段日志窗口内训练批次的读取分布（读取量随窗口长度变，和评测时的路由统计不直接可比）
                    rec["train_routing"] = routing_stats(mem.usage)
                    mem.usage.zero_()
                    r = rec["train_routing"]
                    extra = (f" sink {rec['sink_mean']:.3f}" if "sink_mean" in rec else "") + \
                        f" α {rec['alpha_mean']:.3f} τ {rec['temperature']:.2f} cov {r['coverage']:.3f} top1% {r['top1pct_share']:.3f} H {r['entropy']:.3f}"
                    if "balance_loss" in rec:
                        extra += f" bal {rec['balance_loss']:.3f}"
                    if "query_pr" in rec:
                        extra += f" qPR {rec['query_pr']:.1f}"
                    rec["clip_rate"] = (torch.stack(window_gn) > args.grad_clip).float().mean().item()
                    rec["wq_grad_norm"] = torch.stack(window_wq_gn).mean().item()
                    rec["keys_grad_norm"] = torch.stack(window_key_gn).mean().item()
                    extra += f" |gWq| {rec['wq_grad_norm']:.3g} |gK| {rec['keys_grad_norm']:.3g} clip {rec['clip_rate']:.2f}"
                    if window_explore:
                        rec["explore_mass"] = torch.stack(window_explore).mean().item()
                        extra += f" expl {rec['explore_mass']:.3f}"
                    if mem.route_stats is not None:
                        rec["route_comp"] = summarize_route_stats(mem.route_stats)
                        for key in ("bins", "tokens", "fallback", "u_norm", "v_norm"):
                            route_total[key] += mem.route_stats[key]
                            mem.route_stats[key].zero_()
                        rc = rec["route_comp"]
                        extra += f" comp fb {rc['fallback_rate']:.3f} cap {rc['cap_rate']:.3f}"
                metrics.write(json.dumps(rec) + "\n")
                metrics.flush()
                eta = (steps - step - 1) * (now - t_log) / len(window_loss) / 60
                print(f"step {step + 1}/{steps} loss {rec['loss']:.4f} gn {rec['grad_norm']:.2f} "
                      f"{rec['tok_per_s']:.0f} tok/s peak {rec['peak_gb']:.1f}GB rsv {rec['reserved_gb']:.1f}GB eta {eta:.0f}min" + extra, flush=True)
                window_loss, window_aux, window_spec, window_tokens, t_log = [], [], [], 0, now
                window_gn, window_wq_gn, window_key_gn, window_explore = [], [], [], []
            t_train += time.time() - t0
            if args.eval_every and (step + 1) % args.eval_every == 0 and step + 1 < min(steps, args.stop_after or steps):
                model.eval()
                res, _ = evaluate(model, evals, args, device, max_windows=args.eval_windows_periodic)
                model.train()
                rec = {"step": step + 1, "eval_nll_partial": res["nll"]}
                msg = ""
                if "memory" in res:
                    rec["eval_routing"] = res["memory"]["routing"]
                    rec["adjacent_overlap"] = res["memory"]["adjacent_overlap"]
                    rec["query_erank"] = res["memory"]["query_erank"]
                    r = rec["eval_routing"]
                    msg = (f"; routing cov {r['coverage']:.3f} top1% {r['top1pct_share']:.3f} H {r['entropy']:.3f}"
                           f", adjacent overlap {rec['adjacent_overlap']:.3f}"
                           f", query erank {rec['query_erank'][0]:.1f}/{rec['query_erank'][1]:.1f}")
                metrics.write(json.dumps(rec) + "\n")
                metrics.flush()
                print(f"  eval@{step + 1} (first {res['windows']} windows) nll {res['nll']:.4f}{msg}", flush=True)
                t_log = time.time()
            if args.ckpt_dir is not None and (step + 1) % args.ckpt_every == 0 and step + 1 < run_steps:
                metrics.flush()
                diag = {"probe": probe, "route_total": None if route_total is None else
                        {key: v.cpu() if torch.is_tensor(v) else v for key, v in route_total.items()}}
                save_ckpt(args, step + 1, model, opt, t_train, routing_init, metrics_path, diag)
                t_log = time.time()
    if mem is not None:
        mem.track_usage = False
        mem.balance = False
        mem.spectral = False
        mem.route_stats = None
    model.eval()
    probe_result = probe_eval(model, train, probe, args, device) if probe is not None else None
    t0 = time.time()
    result, (windows, token_nll) = evaluate(model, evals, args, device, max_windows=args.eval_windows, full=True)
    eval_seconds = time.time() - t0
    np.save(args.out / "eval_windows.npy", windows)
    np.save(args.out / "eval_token_nll.npy", token_nll)
    if params and args.save_dtype != "none":
        dtype = torch.bfloat16 if args.save_dtype == "bf16" else torch.float32
        state = {n: p.detach().to(dtype).cpu() for n, p in model.named_parameters() if p.requires_grad}
        if mem is not None:   # 固定的查询标准化统计量也要存，否则载回后查询不对
            state["memory.q_mu"], state["memory.q_sigma"] = mem.q_mu.cpu(), mem.q_sigma.cpu()
        torch.save(state, args.out / "trainable.pt")
    steps_run = config["steps_run"] if opt else 0
    final = {"arm": args.arm, "eval": result, "routing_init": routing_init, "steps": steps_run,
             "schedule_steps": steps, "train_tokens": steps_run * args.batch * args.seq,
             "train_seconds": t_train, "train_tok_per_s": (steps_run * args.batch * args.seq / t_train) if t_train else None,
             "eval_seconds": eval_seconds, "peak_gb": peak_gb(device), "trainable_params": n_trainable,
             "config": config}
    if mem is not None:   # 报告据此核对所有记忆组用的是同一个 W_q
        final["w_q_sha256"] = hashlib.sha256(mem.w_q.weight.detach().cpu().numpy().tobytes()).hexdigest()
        final["temperature"] = mem.log_temp.exp().item()
        if route_total is not None:
            final["route_comp"] = summarize_route_stats(route_total)
        if probe_result is not None:
            final["probe"] = probe_result
        elif probe_on:
            final["probe"] = None
    (args.out / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[{args.arm}] eval nll {result['nll']:.4f} (ppl {result['ppl']:.3f}) on {result['tokens']:,} tokens; "
          f"train {t_train / 60:.1f} min; peak {final['peak_gb']:.1f} GB", flush=True)
    if "memory" in result:
        print("  memory:", json.dumps(result["memory"]), flush=True)
    if "const" in result:
        print("  const:", json.dumps(result["const"]), flush=True)


def summarize_route_stats(st):
    """补偿诊断累加器 → 可读的字典：按单头行权重 p 分桶的条目数、补偿前后平均 |G|（及其比值）、增益触顶率；
    退回 u 的 token 比例；Σ‖v‖/Σ‖u‖（缩放前，补偿把打分梯度放大了多少）。"""
    bins = st["bins"].double().cpu()
    edges = (0.0, *P_BINS, 1.0)
    out = {"bins": []}
    for b in range(bins.shape[0]):
        n, before, after, cap = bins[b].tolist()
        out["bins"].append({"p_range": [edges[b], edges[b + 1]], "entries": int(n),
                            "mean_abs_g_before": before / max(n, 1), "mean_abs_g_after": after / max(n, 1),
                            "gain_effective": after / before if before > 0 else None, "cap_rate": cap / max(n, 1)})
    tokens = st["tokens"].item()
    out["tokens"] = int(tokens)
    out["fallback_rate"] = st["fallback"].item() / max(tokens, 1)
    out["cap_rate"] = bins[:, 3].sum().item() / max(bins[:, 0].sum().item(), 1)
    out["v_over_u_norm"] = st["v_norm"].item() / max(st["u_norm"].item(), 1e-30)
    return out


@torch.no_grad()
def probe_eval(model, train, probe, args, device):
    """探针（HANDOFF_EXPLORE.md §5 机制验证）：第 probe_step 步第一个 micro batch 记下了精确 top-pool 候选和抽中的名次；
    训练结束后对同一批上下文做无探索 top-k（评测模式），统计各名次段的行现在是否入选。
    sampled = 抽中且原名次 ≥ topk（0 起算，即原排名 > topk）；control = 同上下文、同名次段未抽中的行。
    位置 0 不计（shift 组没有 q_{-1}）。不消耗任何随机数。"""
    mem = model.memory
    x = train.batch(probe["starts"]).to(device)
    mem.record = True
    model.hidden(x)
    final_idx = mem.last["idx"].cpu()
    mem.record, mem.last = False, {}
    top, picked = probe["top"], probe["picked"]
    k, pool = args.topk, top.shape[-1]
    sampled = torch.zeros(top.shape, dtype=torch.bool).scatter_(-1, picked, True)
    in_final = (top.unsqueeze(-1) == final_idx.unsqueeze(-2)).any(-1)
    rank = torch.arange(pool).expand_as(top)
    sampled, in_final, rank = sampled[:, 1:], in_final[:, 1:], rank[:, 1:]

    def rate(mask):
        n = int(mask.sum())
        return {"n": n, "now_in_topk": (in_final & mask).sum().item() / max(n, 1)}

    keep = k - args.explore_k
    out = {"step": probe["step"], "windows": len(probe["starts"]), "pool": pool,
           "top_keep_ranks": rate(rank < keep),
           "ranks_keep_to_k": {"sampled": rate(sampled & (rank >= keep) & (rank < k)),
                               "control": rate(~sampled & (rank >= keep) & (rank < k))},
           "beyond_k": {"sampled": rate(sampled & (rank >= k)), "control": rate(~sampled & (rank >= k))},
           "beyond_k_by_rank": []}
    edges = torch.linspace(k, pool, 5).round().long().tolist()
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = (rank >= lo) & (rank < hi)
        out["beyond_k_by_rank"].append({"rank_range_1based": [lo + 1, hi], "sampled": rate(sampled & band),
                                        "control": rate(~sampled & band)})
    b = out["beyond_k"]
    print(f"  probe@{probe['step']}: beyond-top{k} rows now in top{k}: sampled {b['sampled']['now_in_topk']:.4f} "
          f"(n={b['sampled']['n']}) vs control {b['control']['now_in_topk']:.4f} (n={b['control']['n']})", flush=True)
    return out


def micro_step(model, x, args, accum):
    """一个 micro batch 的前向 + 反向。
    loss = NLL + balance_weight × 负载均衡辅助损失 + entropy_weight × 查询谱熵正则（后两项只有记忆组有）。
    返回（NLL, 辅助损失, 谱熵正则）三个已 detach 的标量（没有的是 None），都已除以 accum；记录的训练 loss 只含 NLL。"""
    nll = model.token_nll(x, chunk=args.ce_chunk).mean() / accum
    mem = model.memory
    aux = mem.aux_loss / accum if mem is not None and mem.aux_loss is not None else None
    spec = mem.spec_loss / accum if mem is not None and mem.spec_loss is not None else None
    total = nll
    if aux is not None:
        total = total + args.balance_weight * aux
    if spec is not None:
        total = total + args.entropy_weight * spec
    total.backward()
    return nll.detach(), (aux.detach() if aux is not None else None), (spec.detach() if spec is not None else None)


def bench(model, train, starts, opt, params, accum, args, device):
    """只测量：预热 3 步，再计时 args.bench 步。frozen 只量前向（它也只跑前向）。"""
    def one_step():
        if opt is None:
            with torch.no_grad():
                for _ in range(accum):
                    model.token_nll(train.batch([next(starts) for _ in range(args.micro)]).to(device), chunk=args.ce_chunk)
            return
        for _ in range(accum):
            micro_step(model, train.batch([next(starts) for _ in range(args.micro)]).to(device), args, accum)
        torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is None or not p.grad.is_sparse], args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)

    model.train(opt is not None)
    for _ in range(3):
        one_step()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    for _ in range(args.bench):
        one_step()
    sync(device)
    seconds = (time.time() - t0) / args.bench
    tokens = args.batch * args.seq
    epoch_tokens = train.epoch_windows() * args.seq
    out = {"arm": args.arm, "s_per_step": seconds, "tok_per_s": tokens / seconds, "peak_gb": peak_gb(device),
           "tokens_per_step": tokens, "micro": args.micro, "n_sub": args.n_sub,
           "est_hours_one_epoch": epoch_tokens / (tokens / seconds) / 3600,
           "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    (args.out / "bench.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
