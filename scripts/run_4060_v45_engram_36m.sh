#!/usr/bin/env bash
# =============================================================================
# IME V4.5-Engram-36M Overnight RTX 4060 8GB Pipeline (~6.5-7.5 hours total!)
#   Zero extra compute params (same 36M compute backbone!), ~37.2 MB .imebin v3:
#     - Stage 0 (~30s):  FVT Vocab Expansion (10,240 -> 14,336) + Zero-Shock Engram Init
#                        + Instant Re-Tokenization of 370K existing Qwen3-4B / Qwen2.5-3B caches
#     - Stage 1 (~4m):   Re-Tokenize medium corpus with Word-Boundary FIM + 2x Mixed CN-EN upsample
#     - Stage 2 (~4.2h): Continued Pretrain 1.2B tokens (`torch.compile` + Engram 500K×64 +
#                        PinCE 0.35 + MTP-1 every 4 + 3x Engram LR)
#     - Stage 3a (~1.4h): Mine 500K contexts -> Stage-2 Student Hard-Negative Pre-Filter (~4m) ->
#                        Qwen3-4B-Base:w8 labels top 85K pure hard negatives + 80-group modern CN-EN
#     - Stage 3b (~45m): 3,500-step High-Intensity Distillation (85K hard×3 + 370K broad) +
#                        Pairwise Margin + PinCE + Exact STE QAT (W8 Edge + Q4_G32 Mid) + EMA +
#                        Final 300-step Exact PQ16 Calibration!
#     - Stage 4 (~2m):   Export `v45_engram_36m_q4.imebin` (IMEB0003) + 500-case Q4 Gate!
# Crash-resumable: skips completed stages automatically!
# =============================================================================
set -euo pipefail

cd ~/ime-model
export TRITON_DEFAULT_FP_FUSION=1
PY="$HOME/venvs/torch/bin/python"
BASE_OUT="artifacts/v4_mid36m"
OUT="artifacts/v45_engram_36m"
TOK="${OUT}/tokenizer_v45.json"
INIT_CKPT="${OUT}/mid36m_v45_fvt_engram_init.pt"
mkdir -p "${OUT}"

echo "================================================================="
echo "[$(date '+%F %T')] STARTING IME-V4.5-Engram-36M OVERNIGHT PIPELINE"
echo "================================================================="

# -----------------------------------------------------------------------------
# STAGE 0: FVT Vocab Expansion (10,240 -> 14,336) + Engram Zero-Init + Cache Retok
# -----------------------------------------------------------------------------
if [ ! -f "${INIT_CKPT}" ] || [ ! -f "${OUT}/retok_qwen3_4b_250k.pt" ]; then
  echo "[$(date '+%F %T')] [STAGE 0] Building 14.3K tokenizer, FVT+Engram warm-start & re-tokenizing 370K caches..."
  "${PY}" tools/build_v45_fvt_init.py \
    --base_tok artifacts/v4/tokenizer_v4.json \
    --en_words artifacts/v4/en_words.tsv \
    --out_tok "${TOK}" \
    --target_vocab 14336 \
    --base_ckpt "${BASE_OUT}/mid_36m_pretrain/best_ppl.pt" \
    --out_ckpt "${INIT_CKPT}" \
    --engram_rows 500009 \
    --engram_dim 64 \
    --retok_cache "${BASE_OUT}/distill_qwen3_4b_250k.pt" "${OUT}/retok_qwen3_4b_250k.pt" \
    --retok_cache artifacts/v4/distill_qwen25_3b_100k.pt "${OUT}/retok_qwen25_3b_100k.pt" \
    --retok_cache artifacts/v4/distill_qwen25_3b_cnen20k.pt "${OUT}/retok_qwen25_3b_cnen20k.pt"
else
  echo "[$(date '+%F %T')] [STAGE 0] FVT init & re-tokenized caches already exist, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 1: Pack uint16 Token Shards (14.3K vocab + Word-Boundary FIM + 2x Mixed)
# -----------------------------------------------------------------------------
if [ ! -f "${OUT}/tokens/meta.json" ]; then
  echo "[$(date '+%F %T')] [STAGE 1] Packing uint16 shards (14.3K vocab, Word-Boundary FIM 38%, 2x mixed CN-EN)..."
  "${PY}" train/prepare_tokens_v4.py \
    --corpus_dir "${BASE_OUT}/corpus" \
    --tokenizer "${TOK}" \
    --out_dir "${OUT}/tokens" \
    --seg_vocab artifacts/wetype_seg_vocab.json \
    --fim_ratio 0.38 \
    --mixed_upsample 2
else
  echo "[$(date '+%F %T')] [STAGE 1] Token shards already packed, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 2: Continued Pretrain V4.5-Engram-36M (1.2B tokens, torch.compile + PinCE!)
# -----------------------------------------------------------------------------
PRE_DIR="${OUT}/pretrain"
if [ ! -f "${OUT}/v45_engram_36m_pretrain_q4.imebin" ]; then
  echo "[$(date '+%F %T')] [STAGE 2] Continued Pretraining V4.5-Engram-36M for 1.0B tokens (compile + PinCE + Engram)..."
  RESUME_ARG="--init_ckpt ${INIT_CKPT}"
  if [ -f "${PRE_DIR}/latest.pt" ]; then
    echo "  Resuming from existing ${PRE_DIR}/latest.pt"
    RESUME_ARG="--resume ${PRE_DIR}/latest.pt"
  fi
  "${PY}" train/pretrain_v4.py \
    --preset mid_36m_engram \
    --train_bin "${OUT}/tokens/train.bin" \
    --val_bin "${OUT}/tokens/val.bin" \
    --tokenizer "${TOK}" \
    --char_pinyin artifacts/v4_char_pinyin.json \
    --bench eval/bench_v4_500.json \
    --out_dir "${PRE_DIR}" \
    --seq_len 512 --micro_batch 16 --grad_accum 16 \
    --total_tokens 1000000000 \
    --peak_lr 3.5e-4 --min_lr 3.0e-5 \
    --engram_lr_mult 3.0 \
    --pince_weight 0.35 \
    --mtp_every 4 \
    --compile \
    --eval_interval 500 \
    ${RESUME_ARG}

  echo "[$(date '+%F %T')] [STAGE 2b] Exporting Pretrain-only IMEB0003 Q4+PQ16 checkpoint & 500-case baseline..."
  PRE_BEST="${PRE_DIR}/best_bench500.pt"
  if [ ! -f "${PRE_BEST}" ]; then PRE_BEST="${PRE_DIR}/best_ppl.pt"; fi
  "${PY}" eval/export_and_eval_v4.py \
    --ckpt "${PRE_BEST}" \
    --tokenizer "${TOK}" \
    --char_pinyin artifacts/v4_char_pinyin.json \
    --en_dict artifacts/english_30k.dict \
    --bench eval/bench_v4_500.json \
    --out_imebin "${OUT}/v45_engram_36m_pretrain_q4.imebin" \
    --out_json "${OUT}/eval_v45_pretrain_q4.json"
else
  echo "[$(date '+%F %T')] [STAGE 2] Continued pretrain & export already complete, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 3a: 10x Density Student-Filtered Hard-Negative Qwen3-4B-Base (W8) Cache
# -----------------------------------------------------------------------------
HARD_CACHE="${OUT}/distill_qwen3_4b_hard85k.pt"
if [ ! -f "${HARD_CACHE}" ]; then
  echo "[$(date '+%F %T')] [STAGE 3a] Mining 500K -> Student Hard-Negative Filter -> Qwen3-4B-Base:w8 labeling 85K..."
  PRE_BEST="${PRE_DIR}/best_bench500.pt"
  if [ ! -f "${PRE_BEST}" ]; then PRE_BEST="${PRE_DIR}/best_ppl.pt"; fi
  "${PY}" train/build_distill_cache_v4.py \
    --teacher "Qwen/Qwen3-4B-Base:w8" \
    --corpus_jsonl "${BASE_OUT}/corpus/train.jsonl" \
    --homophones_json artifacts/wetype_homophones.json \
    --seg_vocab_json artifacts/wetype_seg_vocab.json \
    --tokenizer "${TOK}" \
    --bench eval/bench_v4_500.json \
    --out "${HARD_CACHE}" \
    --max_examples 500000 \
    --cn_en_quota 100000 \
    --max_per_word 220 \
    --max_docs_scan 16000000 \
    --student_filter_ckpt "${PRE_BEST}" \
    --student_margin_thresh 2.0 \
    --student_keep_target 85000 \
    --easy_replay_frac 0.10 \
    --batch_ex 8
else
  echo "[$(date '+%F %T')] [STAGE 3a] Hard-negative 85K cache already built, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 3b: High-Intensity Hard-Negative + Multi-Teacher Distillation + STE QAT + EMA + PQ16 Calib
# -----------------------------------------------------------------------------
DIST_DIR="${OUT}/distill_qat"
if [ ! -f "${DIST_DIR}/final_distill.pt" ]; then
  echo "[$(date '+%F %T')] [STAGE 3b] Distilling (85K hard x3 + 370K broad) + Margin + PinCE + STE QAT + EMA + PQ16 Calib..."
  PRE_BEST="${PRE_DIR}/best_bench500.pt"
  if [ ! -f "${PRE_BEST}" ]; then PRE_BEST="${PRE_DIR}/best_ppl.pt"; fi
  "${PY}" train/distill_v4.py \
    --ckpt "${PRE_BEST}" \
    --distill_cache "${HARD_CACHE}" "${OUT}/retok_qwen3_4b_250k.pt" "${OUT}/retok_qwen25_3b_100k.pt" "${OUT}/retok_qwen25_3b_cnen20k.pt" \
    --hard_upsample 3 \
    --cn_en_upsample 2 \
    --train_bin "${OUT}/tokens/train.bin" \
    --val_bin "${OUT}/tokens/val.bin" \
    --tokenizer "${TOK}" \
    --char_pinyin artifacts/v4_char_pinyin.json \
    --bench eval/bench_v4_500.json \
    --out_dir "${DIST_DIR}" \
    --steps 3500 --lr 4.0e-5 --engram_lr_mult 1.5 --lm_batch 32 \
    --lm_weight 0.72 --kd_weight 0.28 --tau 1.2 \
    --margin_weight 0.15 --margin_val 1.5 \
    --pince_weight 0.20 \
    --qat --edge_w8 \
    --ema_decay 0.995 \
    --pq16_calib_steps 350 \
    --eval_interval 250
else
  echo "[$(date '+%F %T')] [STAGE 3b] Distillation + QAT already complete, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 4: Final Export (.imebin v3: Edge W8 + Mid Q4_G32 + Engram PQ16) + 500-Case Gate
# -----------------------------------------------------------------------------
echo "[$(date '+%F %T')] [STAGE 4] Exporting Final v45_engram_36m_q4.imebin (IMEB0003) & Running 500-Case Gate..."
# Export BOTH best_distill and final_distill (PQ16-calibrated) and pick the highest Q4 Top-1!
"${PY}" eval/export_and_eval_v4.py \
  --ckpt "${DIST_DIR}/final_distill.pt" \
  --tokenizer "${TOK}" \
  --char_pinyin artifacts/v4_char_pinyin.json \
  --en_dict artifacts/english_30k.dict \
  --bench eval/bench_v4_500.json \
  --out_imebin "${OUT}/v45_engram_36m_final_q4.imebin" \
  --out_json "${OUT}/eval_v45_engram_36m_final_q4.json"

"${PY}" eval/export_and_eval_v4.py \
  --ckpt "${DIST_DIR}/best_distill.pt" \
  --tokenizer "${TOK}" \
  --char_pinyin artifacts/v4_char_pinyin.json \
  --en_dict artifacts/english_30k.dict \
  --bench eval/bench_v4_500.json \
  --out_imebin "${OUT}/v45_engram_36m_best_q4.imebin" \
  --out_json "${OUT}/eval_v45_engram_36m_best_q4.json"

# Pick the winner by real exported Q4 Top-1 accuracy!
"${PY}" -c "
import json, shutil
f1 = json.load(open('${OUT}/eval_v45_engram_36m_final_q4.json', encoding='utf-8'))
f2 = json.load(open('${OUT}/eval_v45_engram_36m_best_q4.json', encoding='utf-8'))
s1, s2 = f1['q4']['top1_pct'], f2['q4']['top1_pct']
if s1 >= s2:
    shutil.copy2('${OUT}/v45_engram_36m_final_q4.imebin', '${OUT}/v45_engram_36m_q4.imebin')
    shutil.copy2('${OUT}/eval_v45_engram_36m_final_q4.json', '${OUT}/eval_v45_engram_36m_q4.json')
    print(f'[WINNER] final_pq16_distill Q4={s1:.2f}% (vs best={s2:.2f}%) -> v45_engram_36m_q4.imebin')
else:
    shutil.copy2('${OUT}/v45_engram_36m_best_q4.imebin', '${OUT}/v45_engram_36m_q4.imebin')
    shutil.copy2('${OUT}/eval_v45_engram_36m_best_q4.json', '${OUT}/eval_v45_engram_36m_q4.json')
    print(f'[WINNER] best_distill Q4={s2:.2f}% (vs final={s1:.2f}%) -> v45_engram_36m_q4.imebin')
"

echo "================================================================="
echo "[$(date '+%F %T')] IME-V4.5-Engram-36M OVERNIGHT PIPELINE COMPLETE!"
echo "================================================================="
