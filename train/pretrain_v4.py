"""
Unified V4 Pretraining Script (Single-GPU RTX 4060 8GB AND Multi-GPU `torchrun` DDP ready!).

Supports ALL V4 presets in `ime/config_v4.py`:
  - `mini_14m`      (13.68M Dense,  ~11.8 MB Q4) -> 4060 exploration & Mobile/WASM
  - `mid_36m`       (36.20M Dense,  ~25.9 MB Q4) -> Dense ablation
  - `moe_proto_32m` (32M MoE 8e-k2)              -> 4060 MoE routing validation
  - `moe_137m`      (136.55M MoE 16e-k2, ~86 MB) -> Cloud platform alternative
  - `moe_148m`      (148.39M MoE 24e-k2, ~93 MB) -> Cloud platform flagship (<= 100 MB)

Features:
  - Native Causal LM + Cursor FIM (baked into uint16 memmap shards) + MTP (t+2, t+3) auxiliary loss
  - DeepSeek-style Aux-Loss-Free MoE load balancing + router z-loss logging
  - WSD (Warmup-Stable-Decay) LR schedule + optional final-phase QAT (`Q4_G32` + `W8_Emb`)
  - Exact zero-leakage 500-case V4 Benchmark periodic evaluation (`eval/bench_v4_500.json`, strictly `lp=0.0`!)
  - Automatic checkpoint resume (`--resume`) and multi-GPU DDP (`torchrun --nproc_per_node=N`)
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ime.config_v4 import (
    APP_IM_ID,
    BOS_ID,
    DOMAIN_TO_TOKEN_ID_V4,
    IMEConfigV4,
    MID_ID,
    PRE_ID,
    PRESETS_V4,
    SUF_ID,
)
from ime.model_v4 import IMETransformerV4
from train.train_teacher import MemmapBlockSampler, get_wsd_lr


def build_param_groups_v4(model: IMETransformerV4, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "token_emb" in name or "bias" in name or "router" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


@torch.no_grad()
def eval_val_ppl(model: IMETransformerV4, val_bin: str, seq_len: int, batch_size: int, device: torch.device, max_batches: int = 64) -> dict:
    model.eval()
    data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    n_blocks = (len(data) - seq_len - 3) // seq_len
    n_eval = min(max_batches, max(1, n_blocks // batch_size))
    tot_loss = 0.0
    tot_top1 = 0
    tot_top5 = 0
    tot_toks = 0
    for b in range(n_eval):
        starts = np.arange(b * batch_size, (b + 1) * batch_size, dtype=np.int64) * seq_len
        offsets = starts[:, None] + np.arange(seq_len + 1, dtype=np.int64)[None, :]
        arr = torch.from_numpy(data[offsets].astype(np.int64)).to(device)
        x, y = arr[:, :-1], arr[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.forward_hidden(x)
            logits = model.project_logits(h)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        tot_loss += loss.item()
        top5 = logits.topk(5, dim=-1).indices
        tot_top1 += (top5[..., 0] == y).sum().item()
        tot_top5 += (top5 == y.unsqueeze(-1)).any(dim=-1).sum().item()
        tot_toks += y.numel()
    model.train()
    avg = tot_loss / max(1, tot_toks)
    return {
        "val_loss": round(avg, 4),
        "val_ppl": round(math.exp(min(avg, 20.0)), 2),
        "top1": round(tot_top1 / max(1, tot_toks), 4),
        "top5": round(tot_top5 / max(1, tot_toks), 4),
    }


@torch.no_grad()
def eval_bench_500_lp0(model: IMETransformerV4, tok: Tokenizer, bench_items: list[dict], device: torch.device) -> dict:
    """Fast exact chain-rule (lp=0.0) evaluation on the 500-case V4 benchmark!"""
    model.eval()
    cats = {}
    ok1_all = 0
    ok3_all = 0
    for it in bench_items:
        dom_id = DOMAIN_TO_TOKEN_ID_V4.get(it["domain"], APP_IM_ID)
        l_ids = tok.encode(it["before"]).ids if it["before"] else []
        if it["after"]:
            r_ids = tok.encode(it["after"]).ids
            ctx = [BOS_ID, dom_id, PRE_ID] + l_ids + [SUF_ID] + r_ids + [MID_ID]
        else:
            ctx = [BOS_ID, dom_id] + l_ids

        # Batch all candidate variants for this item in 1 single GPU forward!
        seqs = []
        owner = []
        cands = it["candidates"]
        for ci, c in enumerate(cands):
            variants = [c]
            if it["before"] and c and all(ord(ch) < 128 for ch in c) and any(ch.isalpha() for ch in c):
                variants.append(" " + c)
            for v in variants:
                ct = tok.encode(v).ids
                if ct:
                    seqs.append(ctx + ct)
                    owner.append(ci)

        max_len = max(len(s) for s in seqs)
        B = len(seqs)
        inp = torch.zeros((B, max_len - 1), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            inp[i, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.forward_hidden(inp)
            # Only project logits from len(ctx)-1 onward!
            sl = h[:, len(ctx) - 1 :, :]
            lp = F.log_softmax(model.project_logits(sl).float(), dim=-1)

        scores = [-1e9] * len(cands)
        cl = len(ctx)
        for i, s in enumerate(seqs):
            ct = s[cl:]
            tgt = torch.tensor(ct, dtype=torch.long, device=device)
            sc = float(lp[i, : len(ct)].gather(-1, tgt.unsqueeze(-1)).sum().item())
            if sc > scores[owner[i]]:
                scores[owner[i]] = sc

        order = sorted(range(len(cands)), key=lambda j: -scores[j])
        accepted = set(it.get("accepted_set", [it["expected"]]))
        ok1 = 1 if cands[order[0]] in accepted else 0
        ok3 = 1 if any(cands[j] in accepted for j in order[:3]) else 0
        ok1_all += ok1
        ok3_all += ok3
        cs = cats.setdefault(it["category"], [0, 0])
        cs[0] += ok1
        cs[1] += 1

    model.train()
    return {
        "bench500_top1_pct": round(100.0 * ok1_all / len(bench_items), 2),
        "bench500_top3_pct": round(100.0 * ok3_all / len(bench_items), 2),
        "by_cat": {k: round(100.0 * v[0] / v[1], 1) for k, v in cats.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS_V4.keys()), default="mini_14m")
    ap.add_argument("--train_bin", default="artifacts/v4/tokens/train.bin")
    ap.add_argument("--val_bin", default="artifacts/v4/tokens/val.bin")
    ap.add_argument("--tokenizer", default="artifacts/v4/tokenizer_v4.json")
    ap.add_argument("--bench", default="eval/bench_v4_500.json")
    ap.add_argument("--out_dir", default="artifacts/v4/mini_14m_pretrain")
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--total_tokens", type=int, default=600_000_000)
    ap.add_argument("--peak_lr", type=float, default=1.0e-3)
    ap.add_argument("--min_lr", type=float, default=5.0e-5)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--mtp1_weight", type=float, default=0.20)
    ap.add_argument("--mtp2_weight", type=float, default=0.10)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--eval_interval", type=int, default=500)
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    # Optional multi-GPU DDP setup (works identically on single GPU!)
    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = torch.device("cuda")
    is_master = rank == 0

    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(args.tokenizer)
    cfg = PRESETS_V4[args.preset](vocab_size=tok.get_vocab_size())
    raw_model = IMETransformerV4(cfg).to(device)
    if args.grad_ckpt:
        raw_model.gradient_checkpointing = True

    start_step = 0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["state_dict"])
        start_step = int(ck.get("step", 0))
        if is_master:
            print(f"[PretrainV4] Resumed from {args.resume} at step {start_step}", flush=True)

    model = DDP(raw_model, device_ids=[local_rank]) if ddp else raw_model
    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len * world_size
    total_steps = max(200, args.total_tokens // tokens_per_step)
    out_dir = Path(args.out_dir)
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[PretrainV4] preset={args.preset} | params={raw_model.num_parameters()/1e6:.2f}M | "
            f"world={world_size} | tok/step={tokens_per_step:,} | steps={total_steps:,} ({total_steps*tokens_per_step/1e6:.1f}M tok)",
            flush=True,
        )

    bench_items = json.loads(Path(args.bench).read_text(encoding="utf-8")) if (is_master and Path(args.bench).exists()) else []
    sampler = MemmapBlockSampler(args.train_bin, seq_len=args.seq_len, extra_tokens=3, seed=args.seed + rank * 97)
    opt = torch.optim.AdamW(build_param_groups_v4(raw_model, args.weight_decay), lr=args.peak_lr, betas=(0.9, 0.95), fused=True)

    best_val = float("inf")
    best_b500 = 0.0
    metrics_path = out_dir / "metrics.jsonl"
    t0 = time.perf_counter()
    t_log = t0
    r_lm = r_mtp = r_z = 0.0
    log_n = 0
    chunk_toks = 2048

    for step in range(start_step, total_steps):
        lr = get_wsd_lr(step, total_steps, args.peak_lr, args.min_lr, warmup_frac=0.04, decay_frac=0.20)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_lm = step_mtp = step_z = 0.0

        for ga in range(args.grad_accum):
            if ddp:
                model.require_backward_grad_sync = (ga == args.grad_accum - 1)
            x, y_all = sampler.next_batch(args.micro_batch, device)
            y1 = y_all[:, : args.seq_len].reshape(-1)
            y2 = y_all[:, 1 : args.seq_len + 1].reshape(-1)
            y3 = y_all[:, 2 : args.seq_len + 2].reshape(-1)
            n_toks = y1.numel()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, z_loss = (model.module.forward_hidden(x) if ddp else model.forward_hidden(x))
                h_flat = h.reshape(-1, cfg.hidden_dim)
                ce_sum = torch.zeros((), device=device, dtype=torch.float32)
                mtp_sum = torch.zeros((), device=device, dtype=torch.float32)
                for s in range(0, n_toks, chunk_toks):
                    e = min(s + chunk_toks, n_toks)
                    hc = h_flat[s:e]
                    ce_sum = ce_sum + F.cross_entropy(raw_model.project_logits(hc), y1[s:e], reduction="sum")
                    if cfg.mtp_heads >= 1:
                        mtp_sum = mtp_sum + args.mtp1_weight * F.cross_entropy(raw_model.project_mtp_logits(hc, 0), y2[s:e], reduction="sum")
                    if cfg.mtp_heads >= 2:
                        mtp_sum = mtp_sum + args.mtp2_weight * F.cross_entropy(raw_model.project_mtp_logits(hc, 1), y3[s:e], reduction="sum")
                loss_lm = ce_sum / n_toks
                loss_mtp = mtp_sum / n_toks
                loss_total = (loss_lm + loss_mtp + cfg.router_z_loss_coef * z_loss) / args.grad_accum

            loss_total.backward()
            step_lm += loss_lm.item() / args.grad_accum
            step_mtp += loss_mtp.item() / args.grad_accum
            step_z += z_loss.item() / args.grad_accum

        gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item()
        opt.step()
        raw_model.update_moe_biases()

        r_lm += step_lm
        r_mtp += step_mtp
        r_z += step_z
        log_n += 1

        if is_master and ((step + 1) % 50 == 0 or step == start_step):
            now = time.perf_counter()
            tps = (log_n * tokens_per_step) / max(now - t_log, 1e-6)
            eta_m = ((total_steps - step - 1) * tokens_per_step) / max(tps, 1.0) / 60.0
            moe_s = ""
            ms = raw_model.moe_load_stats()
            if ms:
                moe_s = f" | moe_load=[{ms['avg_min_load']:.3f}..{ms['avg_max_load']:.3f}] z={r_z/log_n:.2f}"
            print(
                f"step {step+1:5d}/{total_steps} ({(step+1)*tokens_per_step/1e6:6.1f}M tok) | "
                f"lm={r_lm/log_n:.4f} mtp={r_mtp/log_n:.4f} lr={lr:.2e} gn={gnorm:.2f} "
                f"tok/s={tps:,.0f} ETA={eta_m:.1f}m{moe_s}",
                flush=True,
            )
            r_lm = r_mtp = r_z = 0.0
            log_n = 0
            t_log = now

        if is_master and ((step + 1) % args.eval_interval == 0 or (step + 1) == total_steps):
            ev = eval_val_ppl(raw_model, args.val_bin, args.seq_len, args.micro_batch, device)
            b5 = eval_bench_500_lp0(raw_model, tok, bench_items, device) if bench_items else {}
            rec = {"step": step + 1, "tokens": (step + 1) * tokens_per_step, "lr": lr, **ev, **b5}
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"  >>> [EVAL step {step+1}] val_ppl={ev['val_ppl']:.2f} top1={ev['top1']*100:.2f}% | "
                f"bench500={b5.get('bench500_top1_pct', 0):.2f}% {b5.get('by_cat', {})}",
                flush=True,
            )
            ckpt_obj = {"config": cfg.to_dict(), "state_dict": raw_model.state_dict(), "eval": rec, "step": step + 1}
            torch.save(ckpt_obj, out_dir / "latest.pt")
            if ev["val_loss"] < best_val:
                best_val = ev["val_loss"]
                torch.save(ckpt_obj, out_dir / "best_ppl.pt")
            if b5.get("bench500_top1_pct", 0.0) >= best_b500:
                best_b500 = b5.get("bench500_top1_pct", 0.0)
                torch.save(ckpt_obj, out_dir / "best_bench500.pt")

    if ddp:
        dist.destroy_process_group()
    if is_master:
        print(f"[PretrainV4 DONE] best_val_loss={best_val:.4f} | best_bench500={best_b500:.2f}% in {(time.perf_counter()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
