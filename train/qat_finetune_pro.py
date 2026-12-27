"""
Fast QAT (Q4_G32 backbone + W8 embedding) cooldown fine-tuning for IME-32.5M-Pro
from teacher_best.pt, yielding a near-lossless ~22.8 MB desktop/flagship .imebin model
that runs on the exact same 90.6 KB C11 SIMD / JS runtime!
"""

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ime.config import IMEConfig
from ime.model import IMETransformer
from ime.quantize import QUANT_Q4_G32, export_imebin, load_dequantized_to_pytorch
from train.train_teacher import MemmapBlockSampler, build_param_groups, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="artifacts/teacher/teacher_best.pt")
    ap.add_argument("--train_bin", default="artifacts/tokens/train.bin")
    ap.add_argument("--val_bin", default="artifacts/tokens/val.bin")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--out_dir", default="artifacts/pro_qat")
    ap.add_argument("--export_path", default="artifacts/export/ime_32m_pro_q4.imebin")
    ap.add_argument("--total_tokens", type=int, default=25_000_000)
    ap.add_argument("--micro_batch", type=int, default=64)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--peak_lr", type=float, default=1.5e-4)
    ap.add_argument("--min_lr", type=float, default=1e-5)
    args = ap.parse_args()

    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = IMEConfig.from_dict(ckpt["config"])
    model = IMETransformer(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])

    ev_fp = evaluate(model, args.val_bin, args.seq_len, args.micro_batch, device)
    model.enable_qat(backbone_mode="q4_g32", emb_mode="w8")
    ev_ptq = evaluate(model, args.val_bin, args.seq_len, args.micro_batch, device)
    print(f"[Pro-QAT] FP  baseline: val_loss={ev_fp['val_loss']} ppl={ev_fp['val_ppl']} top1={ev_fp['top1']*100:.2f}%", flush=True)
    print(f"[Pro-QAT] PTQ Q4_G32  : val_loss={ev_ptq['val_loss']} ppl={ev_ptq['val_ppl']} top1={ev_ptq['top1']*100:.2f}%", flush=True)

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_steps = max(100, args.total_tokens // tokens_per_step)
    sampler = MemmapBlockSampler(args.train_bin, seq_len=args.seq_len, extra_tokens=1, seed=777)
    opt = torch.optim.AdamW(build_param_groups(model, 0.05), lr=args.peak_lr, betas=(0.9, 0.95), fused=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = ev_ptq["val_loss"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    t0 = time.perf_counter()
    t_log = t0
    run_loss = 0.0
    log_n = 0
    chunk_toks = 2048

    for step in range(total_steps):
        warmup = max(1, int(total_steps * 0.05))
        if step < warmup:
            lr = args.peak_lr * (step + 1) / warmup
        else:
            p = (step - warmup) / max(1, total_steps - warmup)
            lr = args.min_lr + 0.5 * (args.peak_lr - args.min_lr) * (1.0 + math.cos(math.pi * p))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = sampler.next_batch(args.micro_batch, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(x).reshape(-1, cfg.hidden_dim)
                yf = y.reshape(-1)
                loss = torch.zeros((), device=device, dtype=torch.float32)
                for s in range(0, yf.numel(), chunk_toks):
                    e = min(s + chunk_toks, yf.numel())
                    loss = loss + F.cross_entropy(model.project_logits(h[s:e]), yf[s:e], reduction="sum")
                loss = loss / (yf.numel() * args.grad_accum)
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        run_loss += step_loss
        log_n += 1
        if (step + 1) % 50 == 0 or step == 0:
            now = time.perf_counter()
            tps = (log_n * tokens_per_step) / max(now - t_log, 1e-6)
            eta = ((total_steps - step - 1) * tokens_per_step) / max(tps, 1.0) / 60.0
            print(f"[Pro-QAT] step {step+1:4d}/{total_steps} | loss={run_loss/log_n:.4f} lr={lr:.2e} tok/s={tps:,.0f} ETA={eta:.1f}m", flush=True)
            run_loss = 0.0
            log_n = 0
            t_log = now

        if (step + 1) % 300 == 0 or (step + 1) == total_steps:
            ev = evaluate(model, args.val_bin, args.seq_len, args.micro_batch, device)
            print(f"  >>> [EVAL-Pro-QAT step {step+1}] val_loss={ev['val_loss']} ppl={ev['val_ppl']} top1={ev['top1']*100:.2f}% top5={ev['top5']*100:.2f}%", flush=True)
            if ev["val_loss"] < best_val:
                best_val = ev["val_loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    torch.save({"config": cfg.to_dict(), "state_dict": best_state, "val_loss": best_val}, out_dir / "pro_qat_best.pt")

    model.cpu().eval()
    info = export_imebin(model, args.tokenizer, args.export_path, quant_mode=QUANT_Q4_G32)
    print("[Pro-QAT Exported]", info, flush=True)

    # Parity check
    test_ids = torch.tensor([[1, 6, 100, 200, 300, 400, 500]], dtype=torch.long)
    with torch.no_grad():
        model.enable_qat("q4_g32", "w8")
        ql, _ = model(test_ids)
        dm, _ = load_dequantized_to_pytorch(args.export_path)
        dl, _ = dm(test_ids)
    print(f"[Pro-QAT Parity] max |QAT_STE - Q4_imebin| = {(ql - dl).abs().max().item():.6e}", flush=True)
    print("PRO_QAT_DONE", flush=True)


if __name__ == "__main__":
    main()
