"""
Train IME-5.5M Student with:
  1. Online Full-Vocab KL Distillation from frozen BF16 Teacher-61M (same 12K tokenizer)
  2. Multi-Token Prediction (MTP t+2 and t+3 auxiliary heads)
  3. WSD (Warmup-Stable-Decay) LR schedule
  4. Automatic QAT (Q4_G32 backbone + W8 embedding/proj) activated during the final 20% cooldown!

Also supports `--no_teacher` mode for clean ablation comparisons.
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
from ime.config import IMEConfig, student_config
from ime.model import IMETransformer
from train.train_teacher import MemmapBlockSampler, build_param_groups, get_wsd_lr


@torch.no_grad()
def evaluate_student(
    model: IMETransformer,
    val_bin: str,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    max_batches: int = 80,
):
    model.eval()
    data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    n_blocks = (len(data) - seq_len - 3) // seq_len
    total_loss = 0.0
    total_mtp1_loss = 0.0
    total_top1 = 0
    total_top3 = 0
    total_top5 = 0
    total_toks = 0
    total_mtp1_toks = 0
    n_eval = min(max_batches, n_blocks // batch_size)

    for b in range(n_eval):
        starts = np.arange(b * batch_size, (b + 1) * batch_size, dtype=np.int64) * seq_len
        offsets = starts[:, None] + np.arange(seq_len + 3, dtype=np.int64)[None, :]
        arr = torch.from_numpy(data[offsets].astype(np.int64)).to(device)
        x = arr[:, :seq_len]
        y1 = arr[:, 1 : seq_len + 1]
        y2 = arr[:, 2 : seq_len + 2]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, mtp = model(x, return_mtp=(model.cfg.mtp_heads > 0))
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y1.reshape(-1), reduction="sum")
            if mtp:
                m1 = F.cross_entropy(mtp[0].reshape(-1, logits.size(-1)), y2.reshape(-1), reduction="sum")
                total_mtp1_loss += m1.item()
                total_mtp1_toks += y2.numel()
        total_loss += loss.item()
        top5 = logits.topk(5, dim=-1).indices
        total_top1 += (top5[..., 0] == y1).sum().item()
        total_top3 += (top5[..., :3] == y1.unsqueeze(-1)).any(dim=-1).sum().item()
        total_top5 += (top5 == y1.unsqueeze(-1)).any(dim=-1).sum().item()
        total_toks += y1.numel()

    model.train()
    avg_loss = total_loss / max(1, total_toks)
    res = {
        "val_loss": round(avg_loss, 4),
        "val_ppl": round(math.exp(min(avg_loss, 20.0)), 2),
        "top1": round(total_top1 / max(1, total_toks), 4),
        "top3": round(total_top3 / max(1, total_toks), 4),
        "top5": round(total_top5 / max(1, total_toks), 4),
    }
    if total_mtp1_toks > 0:
        res["mtp1_loss"] = round(total_mtp1_loss / total_mtp1_toks, 4)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_bin", default="artifacts/tokens/train.bin")
    ap.add_argument("--val_bin", default="artifacts/tokens/val.bin")
    ap.add_argument("--teacher_ckpt", default="artifacts/teacher/teacher_best.pt")
    ap.add_argument("--no_teacher", action="store_true")
    ap.add_argument("--out_dir", default="artifacts/student")
    ap.add_argument("--vocab_size", type=int, default=12288)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--micro_batch", type=int, default=128)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--total_tokens", type=int, default=600_000_000)
    ap.add_argument("--peak_lr", type=float, default=1.5e-3)
    ap.add_argument("--min_lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.08)
    ap.add_argument("--kd_alpha", type=float, default=0.75, help="Weight on KL distillation loss")
    ap.add_argument("--kd_temp", type=float, default=2.0, help="Distillation temperature")
    ap.add_argument("--mtp1_weight", type=float, default=0.20)
    ap.add_argument("--mtp2_weight", type=float, default=0.10)
    ap.add_argument("--qat_start_frac", type=float, default=0.80, help="Activate Q4_G32+W8 QAT at this fraction of training")
    ap.add_argument("--eval_interval", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen Teacher in BF16 (only ~122 MB VRAM!)
    teacher = None
    if not args.no_teacher and Path(args.teacher_ckpt).exists():
        ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True)
        t_cfg = IMEConfig.from_dict(ckpt["config"])
        teacher = IMETransformer(t_cfg).to(device=device, dtype=torch.bfloat16)
        teacher.load_state_dict(ckpt["state_dict"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(
            f"[Student] Loaded frozen Teacher ({teacher.num_parameters()/1e6:.2f}M, "
            f"val_ppl={ckpt.get('eval', {}).get('val_ppl', '?')}) for online full-vocab KD (tau={args.kd_temp}, alpha={args.kd_alpha})",
            flush=True,
        )
    else:
        print("[Student] Running WITHOUT teacher (pure CE + MTP baseline)", flush=True)

    cfg = student_config(vocab_size=args.vocab_size)
    student = IMETransformer(cfg).to(device)
    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_steps = max(200, args.total_tokens // tokens_per_step)
    qat_step = int(total_steps * args.qat_start_frac)

    print(
        f"[Student] IME-5.5M params={student.num_parameters()/1e6:.2f}M | tokens/step={tokens_per_step:,} | "
        f"total_steps={total_steps:,} ({total_steps*tokens_per_step/1e6:.1f}M tokens) | QAT starts @ step {qat_step}",
        flush=True,
    )

    sampler = MemmapBlockSampler(args.train_bin, seq_len=args.seq_len, extra_tokens=3, seed=args.seed)
    opt = torch.optim.AdamW(build_param_groups(student, args.weight_decay), lr=args.peak_lr, betas=(0.9, 0.95), fused=True)

    best_fp_val = float("inf")
    best_qat_val = float("inf")
    qat_active = False
    metrics_path = out_dir / "metrics.jsonl"
    t_start = time.perf_counter()
    t_log = t_start
    run_ce = run_kl = run_mtp = 0.0
    log_steps = 0

    for step in range(total_steps):
        # Activate QAT right at the beginning of WSD cooldown
        if not qat_active and step >= qat_step:
            ev_fp = evaluate_student(student, args.val_bin, args.seq_len, args.micro_batch, device)
            torch.save(
                {"config": cfg.to_dict(), "state_dict": student.state_dict(), "eval": ev_fp, "step": step},
                out_dir / "student_pre_qat.pt",
            )
            student.enable_qat(backbone_mode="q4_g32", emb_mode="w8")
            qat_active = True
            print(
                f"\n>>> [QAT ACTIVATED @ step {step}] Pre-QAT FP val_loss={ev_fp['val_loss']:.4f} "
                f"val_ppl={ev_fp['val_ppl']:.2f} | Enabling exact Q4_G32 + W8 STE fake-quant for cooldown!\n",
                flush=True,
            )

        lr = get_wsd_lr(step, total_steps, args.peak_lr, args.min_lr, warmup_frac=0.03, decay_frac=1.0 - args.qat_start_frac)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_ce = step_kl = step_mtp = 0.0

        chunk_toks = 2048
        for _ in range(args.grad_accum):
            x, y_all = sampler.next_batch(args.micro_batch, device)
            # y_all has shape [B, seq_len + 2] -> targets for t+1, t+2, t+3
            y1 = y_all[:, : args.seq_len].reshape(-1)
            y2 = y_all[:, 1 : args.seq_len + 1].reshape(-1)
            y3 = y_all[:, 2 : args.seq_len + 2].reshape(-1)

            h_t_flat = None
            if teacher is not None:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_t_flat = teacher.forward_hidden(x).reshape(-1, teacher.cfg.hidden_dim)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_s_flat = student.forward_hidden(x).reshape(-1, cfg.hidden_dim)
                n_toks = y1.numel()

                ce_sum = torch.zeros((), device=device, dtype=torch.float32)
                kl_sum = torch.zeros((), device=device, dtype=torch.float32)
                mtp_sum = torch.zeros((), device=device, dtype=torch.float32)
                tau = args.kd_temp

                for s in range(0, n_toks, chunk_toks):
                    e = min(s + chunk_toks, n_toks)
                    hs_c = h_s_flat[s:e]
                    s_logits_c = student.project_logits(hs_c)
                    ce_sum = ce_sum + F.cross_entropy(s_logits_c, y1[s:e], reduction="sum")

                    if h_t_flat is not None:
                        with torch.no_grad():
                            t_logits_c = teacher.project_logits(h_t_flat[s:e])
                            log_p_t = F.log_softmax(t_logits_c.float() / tau, dim=-1)
                        log_p_s = F.log_softmax(s_logits_c.float() / tau, dim=-1)
                        kl_sum = kl_sum + F.kl_div(log_p_s, log_p_t, reduction="sum", log_target=True) * (tau * tau)

                    if cfg.mtp_heads >= 1:
                        m1_c = student.project_mtp_logits(hs_c, 0)
                        mtp_sum = mtp_sum + args.mtp1_weight * F.cross_entropy(m1_c, y2[s:e], reduction="sum")
                    if cfg.mtp_heads >= 2:
                        m2_c = student.project_mtp_logits(hs_c, 1)
                        mtp_sum = mtp_sum + args.mtp2_weight * F.cross_entropy(m2_c, y3[s:e], reduction="sum")

                loss_ce = ce_sum / n_toks
                loss_kl = kl_sum / n_toks
                loss_mtp = mtp_sum / n_toks
                base_loss = ((1.0 - args.kd_alpha) * loss_ce + args.kd_alpha * loss_kl) if h_t_flat is not None else loss_ce
                total_loss = (base_loss + loss_mtp) / args.grad_accum

            total_loss.backward()
            step_ce += loss_ce.item() / args.grad_accum
            step_kl += loss_kl.item() / args.grad_accum
            step_mtp += loss_mtp.item() / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item()
        opt.step()

        run_ce += step_ce
        run_kl += step_kl
        run_mtp += step_mtp
        log_steps += 1

        if (step + 1) % 50 == 0 or step == 0:
            now = time.perf_counter()
            dt = now - t_log
            tps = (log_steps * tokens_per_step) / max(dt, 1e-6)
            eta_min = ((total_steps - step - 1) * tokens_per_step) / max(tps, 1.0) / 60.0
            tag = "QAT" if qat_active else "FP "
            print(
                f"[{tag}] step {step+1:5d}/{total_steps} ({(step+1)*tokens_per_step/1e6:6.1f}M tok) | "
                f"ce={run_ce/log_steps:.4f} kl={run_kl/log_steps:.4f} mtp={run_mtp/log_steps:.4f} "
                f"lr={lr:.2e} gnorm={grad_norm:.2f} tok/s={tps:,.0f} ETA={eta_min:.1f}m",
                flush=True,
            )
            run_ce = run_kl = run_mtp = 0.0
            log_steps = 0
            t_log = now

        if (step + 1) % args.eval_interval == 0 or (step + 1) == total_steps:
            ev = evaluate_student(student, args.val_bin, args.seq_len, args.micro_batch, device)
            rec = {"step": step + 1, "tokens": (step + 1) * tokens_per_step, "qat": qat_active, "lr": lr, **ev}
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            tag = "QAT-Q4" if qat_active else "FP"
            print(
                f"  >>> [EVAL-{tag} step {step+1}] val_loss={ev['val_loss']:.4f} val_ppl={ev['val_ppl']:.2f} "
                f"top1={ev['top1']*100:.2f}% top3={ev['top3']*100:.2f}% top5={ev['top5']*100:.2f}% "
                f"mtp1={ev.get('mtp1_loss', 0):.4f}",
                flush=True,
            )
            if not qat_active and ev["val_loss"] < best_fp_val:
                best_fp_val = ev["val_loss"]
                torch.save(
                    {"config": cfg.to_dict(), "state_dict": student.state_dict(), "eval": ev, "step": step + 1},
                    out_dir / "student_fp_best.pt",
                )
            elif qat_active and ev["val_loss"] < best_qat_val:
                best_qat_val = ev["val_loss"]
                torch.save(
                    {"config": cfg.to_dict(), "state_dict": student.state_dict(), "eval": ev, "step": step + 1},
                    out_dir / "student_qat_best.pt",
                )

    elapsed = (time.perf_counter() - t_start) / 60.0
    print(
        f"[Student DONE] Best FP val_loss={best_fp_val:.4f} (PPL={math.exp(best_fp_val):.2f}) | "
        f"Best QAT-Q4 val_loss={best_qat_val:.4f} (PPL={math.exp(best_qat_val):.2f}) in {elapsed:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
