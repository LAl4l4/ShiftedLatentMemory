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
from slm.memory import effective_rank, routing_stats
from slm.model import ARMS, QWEN, QWEN_REVISION, MemoryLM, load_qwen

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
    p.add_argument("--learn-wq", action="store_true", help="W_q 可学习（默认冻结在随机初始化）")
    p.add_argument("--gate", choices=("scalar", "channel"), default="scalar",
                   help="注入门控：scalar = 每个 token 一个标量 σ(RMSNorm(h)·RMSNorm(m)/√d)（kill-test 用的）；"
                        "channel = SwiGLU 式逐通道门 σ(W_g·RMSNorm(h_t)+b)，W_g、b 零初始化（后续实验用，见 slm/memory.py）")
    p.add_argument("--balance-weight", type=float, default=0.1,
                   help="记忆组的负载均衡辅助损失权重（Switch 式，均匀时值为 1）；0 = 不加。"
                        "N=256² 短程：0.01 时前 1% 占比停在 0.09（离 0.10 太近），0.1 时 0.056，NLL 几乎不变")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-windows-periodic", type=int, default=128, help="训练中途评测只用前 N 个窗口")
    p.add_argument("--eval-windows", type=int, default=None, help="最终评测的窗口数；默认全部")
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--calib-windows", type=int, default=64, help="计算查询标准化 μ、σ 用的训练窗口数")
    p.add_argument("--diag-windows", type=int, default=32, help="路由统计（覆盖率等）用的评测窗口数，各测量点相同")
    p.add_argument("--ce-chunk", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bench", type=int, default=0, help=">0：只量吞吐（预热 3 步后计时这么多步），写 bench.json")
    p.add_argument("--save-dtype", choices=("bf16", "fp32", "none"), default="bf16")
    p.add_argument("--ckpt-dir", type=Path, default=None,
                   help="中途存档目录（Colab 上放 Drive）。里面有存档就自动续跑；两个槽位轮换写，掉线不会写坏唯一的存档")
    p.add_argument("--ckpt-every", type=int, default=1000, help="每多少步存一次档（须是 --log-every 的倍数）")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if args.batch % args.micro:
        raise ValueError("--batch must be a multiple of --micro")
    if args.lr is None:
        args.lr = DEFAULT_LR.get(args.arm, 1e-3)
    if args.ckpt_dir is not None and (args.ckpt_every <= 0 or args.ckpt_every % args.log_every):
        raise ValueError("--ckpt-every must be a positive multiple of --log-every")
    return args


CKPT_SLOTS = ("ckpt-a.pt", "ckpt-b.pt")


def save_ckpt(args, step, model, opt, t_train, routing_init, metrics_path):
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
    skip = {"out", "ckpt_dir", "ckpt_every", "device", "log_every"}
    keep = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in skip}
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
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    meta = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    train = TokenStream(args.data / "train.bin", args.seq)
    evals = TokenStream(args.data / "eval.bin", args.seq)
    base = load_qwen(args.model, args.revision, device=device)
    model = MemoryLM(base, args.arm, layer=args.layer, n_sub=args.n_sub, d_q=args.d_q, topk=args.topk,
                     lora_r=args.lora_r, lora_alpha=args.lora_alpha, learn_wq=args.learn_wq, seed=args.seed,
                     gate=args.gate)
    params = model.trainable_parameters()
    n_trainable = sum(p.numel() for p in params)
    accum = args.batch // args.micro
    steps = args.steps if args.steps is not None else int(args.epochs * train.epoch_windows()) // args.batch
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "steps_resolved": steps, "steps_run": min(steps, args.stop_after or steps),
              "accum": accum, "trainable_params": n_trainable,
              "tokens_per_step": args.batch * args.seq, "data_tokens_sha256": meta["splits"]["train"]["tokens_sha256"],
              "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[{args.arm}] trainable {n_trainable / 1e6:.1f}M params, {steps} steps × {args.batch}×{args.seq} tokens, "
          f"lr {args.lr}", flush=True)

    rng = random.Random(args.seed)
    starts = train.epoch_starts(rng)
    opt = None
    if params:
        fused = device.type == "cuda"
        opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0, fused=fused)

    calib_tokens = calibrate(model, train, args, device) if model.memory is not None else 0
    config["calib_tokens"] = calib_tokens
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    if args.bench:
        if model.memory is not None:
            model.memory.track_usage = True   # 与正式训练同样的开销
            model.memory.balance = args.balance_weight > 0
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

    metrics_path = args.out / "metrics.jsonl"
    if resume:
        metrics_path.write_text(resume["metrics"], encoding="utf-8")
    metrics = metrics_path.open("a", encoding="utf-8")
    if routing_init and not resume:
        metrics.write(json.dumps({"step": 0, "routing_init": routing_init}) + "\n")
    t_train, window_loss, window_aux, window_tokens, t_log = 0.0, [], [], 0, time.time()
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
            for g in opt.param_groups:
                g["lr"] = lr
            loss_sum = torch.zeros((), device=device)
            aux_sum = torch.zeros((), device=device)
            for _ in range(accum):
                x = train.batch([next(starts) for _ in range(args.micro)]).to(device, non_blocking=True)
                nll, aux = micro_step(model, x, args, accum)
                loss_sum += nll
                if aux is not None:
                    aux_sum += aux
            grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            window_loss.append(loss_sum)
            window_aux.append(aux_sum)
            window_tokens += args.batch * args.seq
            if (step + 1) % args.log_every == 0 or step + 1 == min(steps, args.stop_after or steps):
                sync(device)
                now = time.time()
                rec = {"step": step + 1, "loss": torch.stack(window_loss).mean().item(), "lr": lr,
                       "grad_norm": grad_norm.item(), "tok_per_s": window_tokens / (now - t_log),
                       "peak_gb": peak_gb(device)}
                extra = ""
                if model.const is not None:
                    rec["alpha_mean"] = model.const.alpha_mean.item()
                    rec["value_norm"] = model.const.value.norm().item()
                    extra = f" α {rec['alpha_mean']:.3f} |v| {rec['value_norm']:.3f}"
                if mem is not None:
                    rec["alpha_mean"] = mem.alpha_mean.item()
                    rec["temperature"] = mem.log_temp.exp().item()
                    if mem.balance:
                        rec["balance_loss"] = torch.stack(window_aux).mean().item()
                    # 这段日志窗口内训练批次的读取分布（读取量随窗口长度变，和评测时的路由统计不直接可比）
                    rec["train_routing"] = routing_stats(mem.usage)
                    mem.usage.zero_()
                    r = rec["train_routing"]
                    extra = f" α {rec['alpha_mean']:.3f} τ {rec['temperature']:.2f} cov {r['coverage']:.3f} top1% {r['top1pct_share']:.3f} H {r['entropy']:.3f}"
                    if "balance_loss" in rec:
                        extra += f" bal {rec['balance_loss']:.3f}"
                metrics.write(json.dumps(rec) + "\n")
                metrics.flush()
                eta = (steps - step - 1) * (now - t_log) / len(window_loss) / 60
                print(f"step {step + 1}/{steps} loss {rec['loss']:.4f} gn {rec['grad_norm']:.2f} "
                      f"{rec['tok_per_s']:.0f} tok/s peak {rec['peak_gb']:.1f}GB eta {eta:.0f}min" + extra, flush=True)
                window_loss, window_aux, window_tokens, t_log = [], [], 0, now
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
                save_ckpt(args, step + 1, model, opt, t_train, routing_init, metrics_path)
                t_log = time.time()
    if mem is not None:
        mem.track_usage = False
        mem.balance = False
    model.eval()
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
    (args.out / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[{args.arm}] eval nll {result['nll']:.4f} (ppl {result['ppl']:.3f}) on {result['tokens']:,} tokens; "
          f"train {t_train / 60:.1f} min; peak {final['peak_gb']:.1f} GB", flush=True)
    if "memory" in result:
        print("  memory:", json.dumps(result["memory"]), flush=True)
    if "const" in result:
        print("  const:", json.dumps(result["const"]), flush=True)


def micro_step(model, x, args, accum):
    """一个 micro batch 的前向 + 反向。loss = NLL + balance_weight × 负载均衡辅助损失（只有记忆组有）。
    返回（NLL, 辅助损失）两个已 detach 的标量，都已除以 accum；记录的训练 loss 只含 NLL。"""
    nll = model.token_nll(x, chunk=args.ce_chunk).mean() / accum
    mem = model.memory
    aux = mem.aux_loss / accum if mem is not None and mem.aux_loss is not None else None
    (nll if aux is None else nll + args.balance_weight * aux).backward()
    return nll.detach(), (aux.detach() if aux is not None else None)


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
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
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
