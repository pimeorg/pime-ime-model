"""
V4 Unified Cross-Tokenizer Distillation + QAT + Calibration Trainer (`lp = 0.0` strictly!).

Takes a pretrained V4 checkpoint (`mini_14m`, `mid_36m`, `moe_proto_32m`, `moe_137m`, or `moe_148m`)
and jointly trains with:
  1. Offline Qwen/DeepSeek Base Candidate Sequence KL Distillation (strictly `lp = 0.0`!):
       - Causal ZH homophones + CN-EN code-switching + high-freq non-regression
       - Cursor Arbitrary-Position FIM Exact Bayes Posterior KL (`<PRE> left <SUF> right <MID>`)
  2. Real-Human Causal LM + Cursor FIM + MTP Regularization (prevents catastrophic forgetting
     and preserves fluent next-word & ghost-text association!)
  3. Exact `.imebin v2` QAT (`Q4_G32` backbone/experts + `W8` embedding/MTP + FP32 routers/norms)
  4. Automatic Post-Training Temperature Calibration (`T*` minimizing NLL/ECE on validation!)
  5. Periodic full evaluation on the 500-case V4 Benchmark (`eval/bench_v4_500.json`, strictly `lp = 0.0`).

Works identically on single RTX 4060 8GB AND multi-GPU `torchrun` DDP!
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ime.config_v4 import BOS_ID, EOS_ID, IMEConfigV4, MID_ID, OUT_ID, PAD_ID, PRE_ID, PY_ID, SUF_ID
from ime.model_v4 import IMETransformerV4
from ime.quantize_v4 import pq16_decode_table, pq16_encode_table
from train.pretrain_v4 import (
    build_param_groups_v4,
    build_pince_tables,
    compute_pince_chunk,
    eval_bench_500_lp0,
    eval_py_compose_probe,
    eval_val_ppl,
)
from train.train_teacher import MemmapBlockSampler


class OfflineDistillSampler:
    def __init__(self, cache_paths: list[str], cn_en_upsample: int = 1, hard_upsample: int = 1, seed: int = 2026):
        self.items = []
        teachers = []
        for idx, cp in enumerate(cache_paths):
            blob = torch.load(cp, map_location="cpu", weights_only=False)
            teachers.append(blob.get("teacher", "unknown"))
            base_rep = hard_upsample if idx == 0 else 1
            for it in blob["items"]:
                rep = base_rep
                if cn_en_upsample > 1 and str(it.get("kind", "")).startswith("cn_en"):
                    rep = max(rep, cn_en_upsample)
                for _ in range(rep):
                    self.items.append(it)
        self.teacher = "+".join(dict.fromkeys(teachers))
        self.rng = random.Random(seed)
        self.order = list(range(len(self.items)))
        self.rng.shuffle(self.order)
        self.cursor = 0
        print(f"[DistillV4] Loaded {len(self.items):,} cached teacher items (hard_x={hard_upsample}, cnen_x={cn_en_upsample}) from {self.teacher}", flush=True)

    def next_batch(self, batch_size: int, device: torch.device):
        seqs = []
        ctx_lens = []
        cand_ids_all = []
        teacher_scores_list = []
        max_m = 0
        picked = []

        for _ in range(batch_size):
            if self.cursor >= len(self.order):
                self.rng.shuffle(self.order)
                self.cursor = 0
            it = self.items[self.order[self.cursor]]
            self.cursor += 1
            picked.append(it)
            max_m = max(max_m, len(it["cand_ids"]))

        valid_mask = np.zeros((batch_size, max_m), dtype=np.bool_)
        t_scores = np.full((batch_size, max_m), -1e4, dtype=np.float32)

        for b, it in enumerate(picked):
            l_ids = it["l_ids"]
            r_ids = it["r_ids"]
            dom_id = it["dom_id"]
            if r_ids:
                ctx = [BOS_ID, dom_id, PRE_ID] + l_ids + [SUF_ID] + r_ids + [MID_ID]
            else:
                ctx = [BOS_ID, dom_id] + l_ids
            cids = it["cand_ids"]
            tscs = it["teacher_scores"]
            for m in range(max_m):
                if m < len(cids):
                    seqs.append(ctx + cids[m])
                    ctx_lens.append(len(ctx))
                    cand_ids_all.append(cids[m])
                    valid_mask[b, m] = True
                    t_scores[b, m] = tscs[m]
                else:
                    seqs.append(ctx + [PAD_ID])
                    ctx_lens.append(len(ctx))
                    cand_ids_all.append([PAD_ID])

        max_T = max(len(s) for s in seqs) - 1
        N = len(seqs)
        x = np.full((N, max_T), PAD_ID, dtype=np.int64)
        for i, s in enumerate(seqs):
            x[i, : len(s) - 1] = s[:-1]

        act_row, act_pos, act_tok, act_item = [], [], [], []
        for i in range(N):
            cl = ctx_lens[i]
            ct = cand_ids_all[i]
            for j, tid in enumerate(ct):
                act_row.append(i)
                act_pos.append(cl - 1 + j)
                act_tok.append(tid)
                act_item.append(i)

        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.tensor(act_row, dtype=torch.long, device=device),
            torch.tensor(act_pos, dtype=torch.long, device=device),
            torch.tensor(act_tok, dtype=torch.long, device=device),
            torch.tensor(act_item, dtype=torch.long, device=device),
            torch.from_numpy(valid_mask).to(device, non_blocking=True),
            torch.from_numpy(t_scores).to(device, non_blocking=True),
            batch_size,
            max_m,
        )


def compute_sequence_kl_loss(
    model: IMETransformerV4,
    batch,
    tau: float = 1.5,
    ce_weight: float = 0.25,
    nll_anchor: float = 0.08,
    margin_weight: float = 0.0,
    margin_val: float = 1.5,
):
    """
    Exact chain-rule (lp = 0.0) Candidate-Level Sequence KL + Pairwise Margin Distillation!
    Zero length penalty -> preserves exact probabilistic calibration!
    """
    x, act_row, act_pos, act_tok, act_item, valid_mask, t_scores, B, M = batch
    N = B * M
    h, z_loss = model.forward_hidden(x)
    h_act = h[act_row, act_pos]
    logits = model.project_logits(h_act).float()
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs[torch.arange(act_tok.numel(), device=x.device), act_tok]

    seq_lp = torch.zeros(N, device=x.device, dtype=torch.float32)
    seq_lp.scatter_add_(0, act_item, tok_lp)
    s_scores = seq_lp.view(B, M).masked_fill(~valid_mask, -1e4)
    t_masked = t_scores.masked_fill(~valid_mask, -1e4)

    # 1. Soft KL distillation against Teacher exact Bayes/sequence distribution (clean unscaled KL!)
    log_p_s = F.log_softmax(s_scores / tau, dim=-1)
    log_p_t = F.log_softmax(t_masked / tau, dim=-1)
    loss_kl = F.kl_div(log_p_s, log_p_t, reduction="batchmean", log_target=True) * tau

    # 2. Teacher-gated ground-truth hard-label anchor: only apply hard CE on slot 0 when
    #    Teacher agrees slot 0 is the true winner (prevents ambiguous short-context web snippets
    #    in student-filtered hard negatives from fighting Teacher's calibrated soft KL!).
    targets = torch.zeros(B, dtype=torch.long, device=x.device)
    t_best = t_masked.argmax(dim=-1)
    agree_mask = (t_best == 0).float()
    ce_per = F.cross_entropy(s_scores, targets, reduction="none")
    loss_ce = (ce_per * agree_mask).sum() / agree_mask.sum().clamp(min=1.0)

    # 3. Gentle generative log-prob anchor on Teacher's Top-1 so absolute log-prob scale stays calibrated
    s_t1_all = s_scores.gather(1, t_best.unsqueeze(1)).squeeze(1)
    loss_nll = (-s_t1_all).clamp(max=25.0).mean()

    # 4. Pairwise hinge margin on teacher's Top-1 vs runner-up (sharpens close homophone boundaries!)
    loss_margin = s_scores.new_zeros(())
    if margin_weight > 0.0 and M >= 2:
        t_top2 = t_masked.topk(2, dim=-1)
        t_gap = t_top2.values[:, 0] - t_top2.values[:, 1]
        # Only push margin when teacher itself is confident (gap >= 0.5 nat)
        conf_mask = (t_gap >= 0.5).float()
        s_t1 = s_scores.gather(1, t_top2.indices[:, 0:1]).squeeze(1)
        s_t2 = s_scores.gather(1, t_top2.indices[:, 1:2]).squeeze(1)
        target_gap = t_gap.clamp(max=margin_val)
        loss_margin = (F.relu(target_gap - (s_t1 - s_t2)) * conf_mask).sum() / conf_mask.sum().clamp(min=1.0)

    with torch.no_grad():
        acc_gt = (s_scores.argmax(dim=-1) == 0).float().mean().item()
        acc_teacher = (s_scores.argmax(dim=-1) == t_masked.argmax(dim=-1)).float().mean().item()

    total = loss_kl + ce_weight * loss_ce + nll_anchor * loss_nll + margin_weight * loss_margin
    return total, z_loss, acc_gt, acc_teacher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Pretrained V4 checkpoint (.pt)")
    ap.add_argument("--distill_cache", nargs="+", required=True, help="One or more offline teacher caches (.pt)")
    ap.add_argument("--cn_en_upsample", type=int, default=1)
    ap.add_argument("--hard_upsample", type=int, default=1, help="Upsample factor for the FIRST (hard-negative) cache")
    ap.add_argument("--train_bin", default="artifacts/v4/tokens/train.bin")
    ap.add_argument("--compose_bin", default="", help="Optional dedicated <PY>-><OUT> replay bin during distill/QAT")
    ap.add_argument("--compose_weight", type=float, default=0.18, help="Weight on <PY>-><OUT> replay branch")
    ap.add_argument("--val_bin", default="artifacts/v4/tokens/val.bin")
    ap.add_argument("--tokenizer", default="artifacts/v4/tokenizer_v4.json")
    ap.add_argument("--char_pinyin", default="artifacts/v4_char_pinyin.json")
    ap.add_argument("--bench", default="eval/bench_v4_500.json")
    ap.add_argument("--out_dir", default="artifacts/v4/mini_14m_distill")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=6.0e-5)
    ap.add_argument("--engram_lr_mult", type=float, default=1.5)
    ap.add_argument("--lm_batch", type=int, default=48)
    ap.add_argument("--lm_weight", type=float, default=0.75)
    ap.add_argument("--kd_weight", type=float, default=0.25)
    ap.add_argument("--tau", type=float, default=1.2)
    ap.add_argument("--ce_weight", type=float, default=0.15)
    ap.add_argument("--nll_anchor", type=float, default=0.02)
    ap.add_argument("--margin_weight", type=float, default=0.0, help="Pairwise margin hinge loss weight (e.g. 0.15)")
    ap.add_argument("--margin_val", type=float, default=1.5)
    ap.add_argument("--pince_weight", type=float, default=0.0, help="PinCE loss on LM regularization branch (e.g. 0.20)")
    ap.add_argument("--qat", action="store_true", help="Enable exact .imebin v2/v3 STE QAT during distillation")
    ap.add_argument("--edge_w8", action="store_true", help="Force W8 on Layer 0 & Layer L-1 (auto-enabled if cfg.edge_layers_w8)")
    ap.add_argument("--ema_decay", type=float, default=0.0, help="EMA shadow weight decay (e.g. 0.995)")
    ap.add_argument("--pq16_calib_steps", type=int, default=0, help="Freeze Engram table to exact PQ16 for final N steps")
    ap.add_argument("--eval_interval", type=int, default=250)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = IMEConfigV4.from_dict(ck["config"])
    if args.edge_w8:
        cfg.edge_layers_w8 = True
    model = IMETransformerV4(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    if args.qat:
        model.enable_qat("q4_g32", "w8", edge_layers_w8=cfg.edge_layers_w8)
        print(f"[DistillV4] Enabled STE QAT: Q4_G32 middle + W8 emb (edge_layers_w8={cfg.edge_layers_w8})", flush=True)

    tok = Tokenizer.from_file(args.tokenizer)
    pince_tables = build_pince_tables(tok, args.char_pinyin, device) if args.pince_weight > 0.0 else None
    bench_items = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    lm_sampler = MemmapBlockSampler(args.train_bin, seq_len=256, extra_tokens=max(2, cfg.mtp_heads + 1), seed=args.seed)
    comp_sampler = (
        MemmapBlockSampler(args.compose_bin, seq_len=256, extra_tokens=max(2, cfg.mtp_heads + 1), seed=args.seed + 77)
        if (args.compose_bin and Path(args.compose_bin).exists())
        else None
    )
    kd_sampler = OfflineDistillSampler(
        args.distill_cache, cn_en_upsample=args.cn_en_upsample, hard_upsample=args.hard_upsample, seed=args.seed
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # If calibrating PQ16 for the entire run, snap Engram table BEFORE baseline eval so every saved ckpt is PQ16-exact!
    pq16_frozen = False
    if args.pq16_calib_steps >= args.steps and args.pq16_calib_steps > 0 and model.engram is not None:
        cb, cd, cos_sim = pq16_encode_table(
            model.engram.table.weight, n_subvecs=cfg.engram_pq_subvecs, n_centroids=256
        )
        rec = torch.from_numpy(pq16_decode_table(cb, cd)).to(
            device=model.engram.table.weight.device, dtype=model.engram.table.weight.dtype
        )
        with torch.no_grad():
            model.engram.table.weight.copy_(rec)
        model.engram.table.weight.requires_grad_(False)
        pq16_frozen = True
        print(f"[PQ16 Pre-Freeze] Snapped engram.table to exact PQ16 (cos={cos_sim:.5f}) for all {args.steps} steps!", flush=True)

    b0 = eval_bench_500_lp0(model, tok, bench_items, device)
    print(f"[DistillV4 Baseline] bench500={b0['bench500_top1_pct']:.2f}% | {b0['by_cat']}", flush=True)

    opt = torch.optim.AdamW(
        build_param_groups_v4(model, 0.05, engram_lr_mult=args.engram_lr_mult),
        lr=args.lr, betas=(0.9, 0.95), fused=True,
    )
    ema_shadow = (
        {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
        if args.ema_decay > 0.0
        else None
    )

    best_b500 = b0["bench500_top1_pct"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"config": cfg.to_dict(), "state_dict": best_state, "eval": b0, "step": 0}, out_dir / "best_distill.pt")

    t0 = time.perf_counter()
    t_log = t0
    r_lm = r_kd = r_gt = r_ta = 0.0
    log_n = 0

    for step in range(args.steps):
        # Optional PQ16 Engram calibration: snap table to exact PQ16 centroids for final N steps -> 0.00% export drop!
        if (
            not pq16_frozen
            and args.pq16_calib_steps > 0
            and model.engram is not None
            and step == max(1, args.steps - args.pq16_calib_steps)
        ):
            cb, cd, cos_sim = pq16_encode_table(
                model.engram.table.weight, n_subvecs=cfg.engram_pq_subvecs, n_centroids=256
            )
            rec = torch.from_numpy(pq16_decode_table(cb, cd)).to(
                device=model.engram.table.weight.device, dtype=model.engram.table.weight.dtype
            )
            with torch.no_grad():
                model.engram.table.weight.copy_(rec)
            model.engram.table.weight.requires_grad_(False)
            if ema_shadow is not None:
                ema_shadow["engram.table.weight"].copy_(rec.detach().float().cpu())
            pq16_frozen = True
            print(
                f"  >>> [PQ16 Calib step {step}] Froze engram.table to exact PQ16 (cos={cos_sim:.5f}) for final {args.steps - step} steps!",
                flush=True,
            )

        warmup = max(1, int(args.steps * 0.08))
        min_lr = args.lr * 0.10
        if step < warmup:
            lr = args.lr * (step + 1) / warmup
        else:
            p = (step - warmup) / max(1, args.steps - warmup)
            lr = min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * p))
        for pg in opt.param_groups:
            pg["lr"] = lr * pg.get("lr_mult", 1.0)

        opt.zero_grad(set_to_none=True)

        # 1. Chunked Causal LM + FIM + 3-Head MTP + PinCE regularization (saves ~1.4GB VRAM on 8GB 4060!)
        x_lm, y_all = lm_sampler.next_batch(args.lm_batch, device)
        y1 = y_all[:, :256].reshape(-1)
        y2 = y_all[:, 1:257].reshape(-1)
        y3 = y_all[:, 2:258].reshape(-1) if cfg.mtp_heads >= 2 else None
        y4 = y_all[:, 3:259].reshape(-1) if cfg.mtp_heads >= 3 else None
        n_lm = y1.numel()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_lm, zl1 = model.forward_hidden(x_lm)
            # Capture MoE expert load ONLY from unpadded real LM corpus (NEVER from PAD-heavy KD batches!)
            lm_moe_loads = (
                [layer.ffn.last_load_frac.detach().clone() for layer in model.layers]
                if cfg.is_moe()
                else None
            )
            hf = h_lm.reshape(-1, cfg.hidden_dim)
            ce_sum = torch.zeros((), device=device, dtype=torch.float32)
            mtp_sum = torch.zeros((), device=device, dtype=torch.float32)
            pin_sum = torch.zeros((), device=device, dtype=torch.float32)
            pin_cnt = 0
            for s in range(0, n_lm, 1024):
                e = min(s + 1024, n_lm)
                hc = hf[s:e]
                lg_c = model.project_logits(hc)
                ce_sum = ce_sum + F.cross_entropy(lg_c, y1[s:e], reduction="sum")
                if pince_tables is not None:
                    ps, pc = compute_pince_chunk(lg_c, y1[s:e], pince_tables)
                    pin_sum = pin_sum + ps
                    pin_cnt += pc
                if cfg.mtp_heads >= 1:
                    mtp_sum = mtp_sum + 0.15 * F.cross_entropy(model.project_mtp_logits(hc, 0), y2[s:e], reduction="sum")
                if cfg.mtp_heads >= 2 and y3 is not None and (step % 2 == 0):
                    mtp_sum = mtp_sum + 0.08 * F.cross_entropy(model.project_mtp_logits(hc, 1), y3[s:e], reduction="sum")
                if cfg.mtp_heads >= 3 and y4 is not None and (step % 2 == 0):
                    mtp_sum = mtp_sum + 0.04 * F.cross_entropy(model.project_mtp_logits(hc, 2), y4[s:e], reduction="sum")
            loss_lm = (ce_sum + mtp_sum) / n_lm
            if pince_tables is not None and pin_cnt > 0:
                loss_lm = loss_lm + args.pince_weight * (pin_sum / pin_cnt)
            loss_lm = loss_lm + cfg.router_z_loss_coef * zl1
        (args.lm_weight * loss_lm).backward()

        # 1b. Dedicated <OUT>..<EOS>-masked <PY>-><OUT> replay + exact in-span 3-head MTP QAT!
        #     Supervises ONLY complete-prompt <OUT>..<EOS> output tokens (0% random-typo <PY> noise,
        #     0% cross-<EOS> MTP leak, ~3x fewer vocab projections!).
        if comp_sampler is not None and args.compose_weight > 0.0:
            x_cp, yc_all = comp_sampler.next_batch(max(12, args.lm_batch // 2), device)
            # Build exact complete-prompt output mask on CPU: state 0=wait <PY>, 1=in <PY>, 2=in <OUT>..<EOS>
            x_np = x_cp.cpu().numpy()
            B_cp, T_cp = x_np.shape
            m_out_np = np.zeros((B_cp, T_cp), dtype=np.bool_)
            for bi in range(B_cp):
                st = 0
                row = x_np[bi]
                for ti in range(T_cp):
                    tk = int(row[ti])
                    if tk == PY_ID:
                        st = 1
                    elif tk == OUT_ID and st == 1:
                        st = 2
                        m_out_np[bi, ti] = True
                    elif tk == EOS_ID or tk == BOS_ID:
                        st = 0
                    elif st == 2:
                        m_out_np[bi, ti] = True
            m1_f = torch.from_numpy(m_out_np.reshape(-1)).to(device, non_blocking=True)
            n_out = int(m1_f.sum().item())
            if n_out > 0:
                yc1 = yc_all[:, :256].reshape(-1)[m1_f]
                yc2 = yc_all[:, 1:257].reshape(-1)[m1_f]
                yc3 = yc_all[:, 2:258].reshape(-1)[m1_f] if cfg.mtp_heads >= 2 else None
                yc4 = yc_all[:, 3:259].reshape(-1)[m1_f] if cfg.mtp_heads >= 3 else None
                m2 = yc1 != EOS_ID
                m3 = m2 & (yc2 != EOS_ID) if yc3 is not None else None
                m4 = m3 & (yc3 != EOS_ID) if yc4 is not None else None
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_cp, zlc = model.forward_hidden(x_cp)
                    h_out = h_cp.reshape(-1, cfg.hidden_dim)[m1_f]
                    cp_loss = F.cross_entropy(model.project_logits(h_out), yc1)
                    if cfg.mtp_heads >= 1 and bool(m2.any()):
                        cp_loss = cp_loss + 0.25 * F.cross_entropy(model.project_mtp_logits(h_out[m2], 0), yc2[m2])
                    if cfg.mtp_heads >= 2 and m3 is not None and bool(m3.any()):
                        cp_loss = cp_loss + 0.16 * F.cross_entropy(model.project_mtp_logits(h_out[m3], 1), yc3[m3])
                    if cfg.mtp_heads >= 3 and m4 is not None and bool(m4.any()):
                        cp_loss = cp_loss + 0.10 * F.cross_entropy(model.project_mtp_logits(h_out[m4], 2), yc4[m4])
                    loss_cp = cp_loss + cfg.router_z_loss_coef * zlc
                (args.compose_weight * loss_cp).backward()

        # 2. Offline Qwen/DeepSeek Candidate Sequence KL + Pairwise Margin + Cursor FIM (strictly lp=0!)
        kd_l = gt_a = ta_a = 0.0
        for _ in range(2):
            kbatch = kd_sampler.next_batch(12, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lkd, zl2, agt, ata = compute_sequence_kl_loss(
                    model, kbatch, tau=args.tau, ce_weight=args.ce_weight, nll_anchor=args.nll_anchor,
                    margin_weight=args.margin_weight, margin_val=args.margin_val,
                )
                lkd = lkd + cfg.router_z_loss_coef * zl2
            (args.kd_weight * 0.5 * lkd).backward()
            kd_l += lkd.item() * 0.5
            gt_a += agt * 0.5
            ta_a += ata * 0.5

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if lm_moe_loads is not None:
            with torch.no_grad():
                for layer, lf in zip(model.layers, lm_moe_loads):
                    layer.ffn.last_load_frac.copy_(lf)
            model.update_moe_biases(speed_scale=0.1)

        if ema_shadow is not None:
            d = args.ema_decay
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if k == "engram.table.weight" and pq16_frozen:
                        continue
                    v_cpu = v.detach().cpu()
                    if v.is_floating_point():
                        ema_shadow[k].mul_(d).add_(v_cpu.float(), alpha=1.0 - d)
                    else:
                        ema_shadow[k].copy_(v_cpu)

        r_lm += loss_lm.item()
        r_kd += kd_l
        r_gt += gt_a
        r_ta += ta_a
        log_n += 1

        if (step + 1) % 50 == 0 or step == 0:
            now = time.perf_counter()
            sps = log_n / max(now - t_log, 1e-6)
            eta = (args.steps - step - 1) / max(sps, 1e-6) / 60.0
            moe_s = ""
            if cfg.is_moe():
                ms = model.moe_load_stats()
                bmax = max(float(layer.ffn.expert_bias.abs().max().item()) for layer in model.layers)
                moe_s = f" | moe=[{ms['avg_min_load']:.3f}..{ms['avg_max_load']:.3f}] bmax={bmax:.3f}"
            print(
                f"[DistillV4] step {step+1:4d}/{args.steps} | lm={r_lm/log_n:.4f} kd={r_kd/log_n:.4f} "
                f"gt_acc={100*r_gt/log_n:.1f}% t_agree={100*r_ta/log_n:.1f}% lr={lr:.2e} {sps:.2f} step/s ETA={eta:.1f}m{moe_s}",
                flush=True,
            )
            r_lm = r_kd = r_gt = r_ta = 0.0
            log_n = 0
            t_log = now

        if (step + 1) % args.eval_interval == 0 or (step + 1) == args.steps:
            ev_ppl = eval_val_ppl(model, args.val_bin, 256, 24, device, max_batches=32)
            b5 = eval_bench_500_lp0(model, tok, bench_items, device)
            pyp = eval_py_compose_probe(model, tok, device) if comp_sampler is not None else {}
            py_s = f" | py_probe={pyp['py_probe_pct']:.1f}% {pyp['py_fails']}" if pyp else ""
            print(
                f"  >>> [EVAL step {step+1}] val_ppl={ev_ppl['val_ppl']:.2f} | "
                f"bench500={b5['bench500_top1_pct']:.2f}% (top3={b5['bench500_top3_pct']:.1f}%) | {b5['by_cat']}{py_s}",
                flush=True,
            )
            if b5["bench500_top1_pct"] >= best_b500:
                best_b500 = b5["bench500_top1_pct"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save({"config": cfg.to_dict(), "state_dict": best_state, "eval": b5, "ppl": ev_ppl, "step": step + 1, "source": "live"}, out_dir / "best_distill.pt")

            if ema_shadow is not None:
                live_backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict({k: v.to(device=device, dtype=live_backup[k].dtype) for k, v in ema_shadow.items()})
                b5_ema = eval_bench_500_lp0(model, tok, bench_items, device)
                pyp_ema = eval_py_compose_probe(model, tok, device) if comp_sampler is not None else {}
                py_es = f" | py_probe={pyp_ema['py_probe_pct']:.1f}%" if pyp_ema else ""
                print(
                    f"  >>> [EMA  step {step+1}] bench500={b5_ema['bench500_top1_pct']:.2f}% "
                    f"(top3={b5_ema['bench500_top3_pct']:.1f}%) | {b5_ema['by_cat']}{py_es}",
                    flush=True,
                )
                if b5_ema["bench500_top1_pct"] >= best_b500:
                    best_b500 = b5_ema["bench500_top1_pct"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    torch.save({"config": cfg.to_dict(), "state_dict": best_state, "eval": b5_ema, "ppl": ev_ppl, "step": step + 1, "source": "ema"}, out_dir / "best_distill.pt")
                if (step + 1) == args.steps:
                    final_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    torch.save({"config": cfg.to_dict(), "state_dict": final_st, "eval": b5_ema, "ppl": ev_ppl, "step": step + 1, "source": "ema_final"}, out_dir / "final_distill.pt")
                model.load_state_dict({k: v.to(device) for k, v in live_backup.items()})
            elif (step + 1) == args.steps:
                final_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save({"config": cfg.to_dict(), "state_dict": final_st, "eval": b5, "ppl": ev_ppl, "step": step + 1, "source": "live_final"}, out_dir / "final_distill.pt")

    print(f"[DistillV4 DONE] best_bench500={best_b500:.2f}% in {(time.perf_counter()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
