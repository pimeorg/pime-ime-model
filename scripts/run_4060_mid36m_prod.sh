#!/usr/bin/env bash
# =============================================================================
# IME V4 Production-Grade 1-Day RTX 4060 8GB Run: `IME-Mid-36M` (~25.6 MB Q4)
#   Stage 1 (~35m): Build ~2.4B-2.8B unique-token medium real-human corpus + uint16 shards
#   Stage 2 (~18h): Pretrain `mid_36m` (36.2M Dense, D=512, L=10, seq=512) for 3.0B tokens
#   Stage 3 (~2.5h): Qwen3-4B-Base (W8, 96.6% teacher) 250k cache + 370k multi-teacher distill
#   Stage 4 (~2m):  Export `mid_36m_v4_q4.imebin` + full 500-case Q4 gate & T* calibration
# Crash-resumable: skips completed stages automatically!
# =============================================================================
set -euo pipefail

cd ~/ime-model
PY="$HOME/venvs/torch/bin/python"
OUT="artifacts/v4_mid36m"
TOK="artifacts/v4/tokenizer_v4.json"
mkdir -p "${OUT}"

echo "================================================================="
echo "[$(date '+%F %T')] STARTING IME-Mid-36M 1-DAY PRODUCTION PIPELINE"
echo "================================================================="

# -----------------------------------------------------------------------------
# STAGE 1: Build ~2.4B-2.8B Unique-Token Real-Human Medium Corpus + FIM Shards
# -----------------------------------------------------------------------------
if [ ! -f "${OUT}/corpus/corpus_v4_stats.json" ]; then
  echo "[$(date '+%F %T')] [STAGE 1a] Building medium real-human corpus (zero 500-case leakage)..."
  "${PY}" data/build_corpus_v4.py \
    --scale medium \
    --out_dir "${OUT}/corpus" \
    --cache_dir artifacts/ms_datasets \
    --bench eval/bench_v4_500.json \
    --workers 4
else
  echo "[$(date '+%F %T')] [STAGE 1a] Corpus already built, skipping."
fi

if [ ! -f "${OUT}/tokens/meta.json" ]; then
  echo "[$(date '+%F %T')] [STAGE 1b] Tokenizing & packing uint16 shards with 38% Cursor FIM..."
  "${PY}" train/prepare_tokens_v4.py \
    --corpus_dir "${OUT}/corpus" \
    --tokenizer "${TOK}" \
    --out_dir "${OUT}/tokens" \
    --fim_ratio 0.38
else
  echo "[$(date '+%F %T')] [STAGE 1b] Token shards already packed, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 2: Pretrain IME-Mid-36M (36.2M Dense, D=512, L=10, seq=512, 3.0B tokens)
# -----------------------------------------------------------------------------
PRE_DIR="${OUT}/mid_36m_pretrain"
if [ ! -f "${OUT}/mid_36m_pretrain_q4.imebin" ]; then
  echo "[$(date '+%F %T')] [STAGE 2] Pretraining IME-Mid-36M for 3.0B tokens (seq_len=512)..."
  RESUME_ARG=""
  if [ -f "${PRE_DIR}/latest.pt" ]; then
    echo "  Resuming from existing ${PRE_DIR}/latest.pt"
    RESUME_ARG="--resume ${PRE_DIR}/latest.pt"
  fi
  "${PY}" train/pretrain_v4.py \
    --preset mid_36m \
    --train_bin "${OUT}/tokens/train.bin" \
    --val_bin "${OUT}/tokens/val.bin" \
    --tokenizer "${TOK}" \
    --bench eval/bench_v4_500.json \
    --out_dir "${PRE_DIR}" \
    --seq_len 512 --micro_batch 16 --grad_accum 16 \
    --total_tokens 3000000000 \
    --peak_lr 8e-4 --min_lr 4e-5 \
    --eval_interval 1000 \
    ${RESUME_ARG}

  echo "[$(date '+%F %T')] [STAGE 2b] Exporting Pretrain-only Q4 checkpoint & 500-case baseline..."
  "${PY}" eval/export_and_eval_v4.py \
    --ckpt "${PRE_DIR}/best_ppl.pt" \
    --tokenizer "${TOK}" \
    --char_pinyin artifacts/v4_char_pinyin.json \
    --en_dict artifacts/english_30k.dict \
    --bench eval/bench_v4_500.json \
    --out_imebin "${OUT}/mid_36m_pretrain_q4.imebin" \
    --out_json "${OUT}/eval_mid_36m_pretrain_q4.json"
else
  echo "[$(date '+%F %T')] [STAGE 2] Pretrain & pretrain export already complete, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 3a: Build 250,000 Offline Soft-Label Cache with Qwen3-4B-Base (W8, 96.6%!)
# -----------------------------------------------------------------------------
Q3_CACHE="${OUT}/distill_qwen3_4b_250k.pt"
if [ ! -f "${Q3_CACHE}" ]; then
  echo "[$(date '+%F %T')] [STAGE 3a] Building 250k soft-label cache with Qwen3-4B-Base (W8)..."
  "${PY}" train/build_distill_cache_v4.py \
    --teacher "Qwen/Qwen3-4B-Base:w8" \
    --corpus_jsonl "${OUT}/corpus/train.jsonl" \
    --homophones_json artifacts/wetype_homophones.json \
    --seg_vocab_json artifacts/wetype_seg_vocab.json \
    --tokenizer "${TOK}" \
    --bench eval/bench_v4_500.json \
    --out "${Q3_CACHE}" \
    --max_examples 250000 \
    --cn_en_quota 50000 \
    --max_per_word 150 \
    --max_docs_scan 16000000 \
    --batch_ex 8
else
  echo "[$(date '+%F %T')] [STAGE 3a] Qwen3-4B 250k cache already built, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 3b: Multi-Teacher Clean BF16 Sequence KL + Cursor FIM Distillation (370k!)
# -----------------------------------------------------------------------------
DIST_DIR="${OUT}/mid_36m_distill_bf16"
if [ ! -f "${DIST_DIR}/best_distill.pt" ]; then
  echo "[$(date '+%F %T')] [STAGE 3b] Multi-Teacher Distillation (Qwen3-4B 250k + Qwen2.5-3B 120k = 370k)..."
  "${PY}" train/distill_v4.py \
    --ckpt "${PRE_DIR}/best_ppl.pt" \
    --distill_cache "${Q3_CACHE}" artifacts/v4/distill_qwen25_3b_100k.pt artifacts/v4/distill_qwen25_3b_cnen20k.pt \
    --train_bin "${OUT}/tokens/train.bin" \
    --val_bin "${OUT}/tokens/val.bin" \
    --tokenizer "${TOK}" \
    --bench eval/bench_v4_500.json \
    --out_dir "${DIST_DIR}" \
    --steps 3000 --lr 4.0e-5 --lm_batch 32 \
    --lm_weight 0.78 --kd_weight 0.22 --tau 1.2 \
    --eval_interval 250
else
  echo "[$(date '+%F %T')] [STAGE 3b] Distillation already complete, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 4: Final Export (.imebin v2 Q4) + 500-Case Gate + Temperature Calibration
# -----------------------------------------------------------------------------
echo "[$(date '+%F %T')] [STAGE 4] Exporting Final mid_36m_v4_q4.imebin & Running 500-Case Q4 Gate..."
"${PY}" eval/export_and_eval_v4.py \
  --ckpt "${DIST_DIR}/best_distill.pt" \
  --tokenizer "${TOK}" \
  --char_pinyin artifacts/v4_char_pinyin.json \
  --en_dict artifacts/english_30k.dict \
  --bench eval/bench_v4_500.json \
  --out_imebin "${OUT}/mid_36m_v4_q4.imebin" \
  --out_json "${OUT}/eval_mid_36m_v4_q4.json"

echo "================================================================="
echo "[$(date '+%F %T')] IME-Mid-36M 1-DAY PRODUCTION PIPELINE COMPLETE!"
echo "================================================================="
