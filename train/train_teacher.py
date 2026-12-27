"""
Train the Same-Tokenizer Bridge Teacher (Teacher-61M) on RTX 5060 GPU (BF16).
Uses WSD (Warmup-Stable-Decay) LR schedule, QK-Norm, GQA, fused AdamW, and
uniform shuffled block sampling over uint16 memmap tokens.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ime.config import IMEConfig, teacher_config
from ime.model import IMETransformer


class MemmapBlockSampler:
    """Epoch-shuffled non-overlapping block sampler with per-epoch offset jitter."""

    def __init__(self, bin_path: str, seq_len: int, extra_tokens: int = 1, seed: int = 42):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.n = len(self.data)
        self.seq_len = seq_len
        self.win = seq_len + extra_tokens
        self.seed = seed
        self.epoch = 0
        self.cursor = 0
        self._reset_epoch()

    def _reset_epoch(self):
        rng = np.random.default_rng(self.seed + self.epoch * 9973)
        jitter = int(rng.integers(0, self.seq_len))
        n_blocks = (self.n - jitter - self.win) // self.seq_len
        assert n_blocks > 0, f"Dataset too small ({self.n} tokens) for seq_len={self.seq_len}"
        self.starts = jitter + np.arange(n_blocks, dtype=np.int64) * self.seq_len
        rng.shuffle(self.starts)
        self.cursor = 0
        self.epoch += 1

    def next_batch(self, batch_size: int, device: torch.device):
        if self.cursor + batch_size > len(self.starts):
            self._reset_epoch()
        idx = self.starts[self.cursor : self.cursor + batch_size]
        self.cursor += batch_size
        # Vectorized gather
        offsets = idx[:, None] + np.arange(self.win, dtype=np.int64)[None, :]
        arr = self.data[offsets].astype(np.int64)
        t = torch.from_numpy(arr).to(device, non_blocking=True)
        return t[:, : self.seq_len], t[:, 1:]


def get_wsd_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup_frac=0.04, decay_frac=0.20) -> float:
    warmup_steps = max(1, int(total_steps * warmup_frac))
    decay_steps = max(1, int(total_steps * decay_frac))
    stable_end = total_steps - decay_steps
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    if step < stable_end:
        return peak_lr
    progress = min(1.0, (step - stable_end) / max(1, decay_steps))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_param_groups(model: IMETransformer, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "token_emb" in name or "bias" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


@torch.no_grad()
def evaluate(model: IMETransformer, val_bin: str, seq_len: int, batch_size: int, device: torch.device, max_batches: int = 80):
    model.eval()
    data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    n_blocks = (len(data) - seq_len - 1) // seq_len
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total_toks = 0
    n_eval = min(max_batches, n_blocks // batch_size)
    for b in range(n_eval):
        starts = (np.arange(b * batch_size, (b + 1) * batch_size, dtype=np.int64)) * seq_len
        offsets = starts[:, None] + np.arange(seq_len + 1, dtype=np.int64)[None, :]
        arr = torch.from_numpy(data[offsets].astype(np.int64)).to(device)
        x, y = arr[:, :-1], arr[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += loss.item()
        top5 = logits.topk(5, dim=-1).indices
        total_top1 += (top5[..., 0] == y).sum().item()
        total_top5 += (top5 == y.unsqueeze(-1)).any(dim=-1).sum().item()
        total_toks += y.numel()
    model.train()
    avg_loss = total_loss / max(1, total_toks)
    return {
        "val_loss": round(avg_loss, 4),
        "val_ppl": round(math.exp(min(avg_loss, 20.0)), 2),
        "top1": round(total_top1 / max(1, total_toks), 4),
        "top5": round(total_top5 / max(1, total_toks), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_bin", default="artifacts/tokens/train.bin")
    ap.add_argument("--val_bin", default="artifacts/tokens/val.bin")
    ap.add_argument("--out_dir", default="artifacts/teacher")
    ap.add_argument("--vocab_size", type=int, default=12288)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--micro_batch", type=int, default=64)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--total_tokens", type=int, default=350_000_000)
    ap.add_argument("--peak_lr", type=float, default=6e-4)
    ap.add_argument("--min_lr", type=float, default=3e-5)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--eval_interval", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = teacher_config(vocab_size=args.vocab_size)
    model = IMETransformer(cfg).to(device)
    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_steps = max(100, args.total_tokens // tokens_per_step)

    print(
        f"[Teacher] params={model.num_parameters()/1e6:.2f}M | tokens/step={tokens_per_step:,} | "
        f"total_steps={total_steps:,} ({total_steps*tokens_per_step/1e6:.1f}M tokens)",
        flush=True,
    )

    sampler = MemmapBlockSampler(args.train_bin, seq_len=args.seq_len, extra_tokens=1, seed=args.seed)
    opt = torch.optim.AdamW(build_param_groups(model, args.weight_decay), lr=args.peak_lr, betas=(0.9, 0.95), fused=True)

    best_val = float("inf")
    metrics_path = out_dir / "metrics.jsonl"
    t_start = time.perf_counter()
    t_log = t_start
    running_loss = 0.0
    log_steps = 0

    for step in range(total_steps):
        lr = get_wsd_lr(step, total_steps, args.peak_lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        chunk_toks = 2048
        for _ in range(args.grad_accum):
            x, y = sampler.next_batch(args.micro_batch, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(x)
                h_flat = h.reshape(-1, cfg.hidden_dim)
                y_flat = y.reshape(-1)
                n_toks = y_flat.numel()
                loss = torch.zeros((), device=device, dtype=torch.float32)
                for s in range(0, n_toks, chunk_toks):
                    e = min(s + chunk_toks, n_toks)
                    logits_c = model.project_logits(h_flat[s:e])
                    loss = loss + F.cross_entropy(logits_c, y_flat[s:e], reduction="sum")
                loss = loss / (n_toks * args.grad_accum)
            loss.backward()
            step_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()

        running_loss += step_loss
        log_steps += 1

        if (step + 1) % 50 == 0 or step == 0:
            now = time.perf_counter()
            dt = now - t_log
            tps = (log_steps * tokens_per_step) / max(dt, 1e-6)
            eta_min = ((total_steps - step - 1) * tokens_per_step) / max(tps, 1.0) / 60.0
            print(
                f"step {step+1:5d}/{total_steps} ({(step+1)*tokens_per_step/1e6:6.1f}M tok) | "
                f"loss={running_loss/log_steps:.4f} lr={lr:.2e} gnorm={grad_norm:.2f} "
                f"tok/s={tps:,.0f} ETA={eta_min:.1f}m",
                flush=True,
            )
            running_loss = 0.0
            log_steps = 0
            t_log = now

        if (step + 1) % args.eval_interval == 0 or (step + 1) == total_steps:
            ev = evaluate(model, args.val_bin, args.seq_len, args.micro_batch, device)
            rec = {"step": step + 1, "tokens": (step + 1) * tokens_per_step, "lr": lr, **ev}
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(
                f"  >>> [EVAL step {step+1}] val_loss={ev['val_loss']:.4f} val_ppl={ev['val_ppl']:.2f} "
                f"top1={ev['top1']*100:.2f}% top5={ev['top5']*100:.2f}%",
                flush=True,
            )
            if ev["val_loss"] < best_val:
                best_val = ev["val_loss"]
                torch.save(
                    {"config": cfg.to_dict(), "state_dict": model.state_dict(), "eval": ev, "step": step + 1},
                    out_dir / "teacher_best.pt",
                )

    elapsed = (time.perf_counter() - t_start) / 60.0
    print(f"[Teacher DONE] Best val_loss={best_val:.4f} (PPL={math.exp(best_val):.2f}) in {elapsed:.1f} min", flush=True)


if __name__ == "__main__":
    main()
