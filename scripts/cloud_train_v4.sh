#!/usr/bin/env bash
# =============================================================================
# IME V4 Cloud Multi-GPU Training Pipeline (`torchrun` DDP)
# Target Flagship: `IME-MoE-148M-A23M` (148.39M total / 23.40M active, 91.2 MB Q4 .imebin v2)
# Verified End-to-End on RTX 4060 8GB; scales linearly on 4x/8x A100/H100/4090!
#
# Usage (example on 8x A100-80G or 8x RTX 4090):
#   NGPU=8 PRESET=moe_148m TOTAL_TOKENS=10000000000 bash scripts/cloud_train_v4.sh
# =============================================================================
set -euo pipefail

NGPU="${NGPU:-8}"
PRESET="${PRESET:-moe_148m}"
TOTAL_TOKENS="${TOTAL_TOKENS:-10000000000}"       # 10B tokens (~70x active params!)
TEACHER="${TEACHER:-Qwen/Qwen3-14B-Base:bf16}"    # Or Qwen/Qwen2.5-14B:bf16 (or Qwen3-4B-Base:bf16 on 1x24GB)
DISTILL_EXAMPLES="${DISTILL_EXAMPLES:-1000000}"   # 1M teacher-scored homophone/CN-EN/FIM examples
OUT_ROOT="${OUT_ROOT:-artifacts/v4_cloud}"
PYTHON="${PYTHON:-python3}"

mkdir -p "${OUT_ROOT}"

echo "=== [1/5] Build Clean Real-Human Corpus (ModelScope CDN, zero bench_v4_500 leakage) ==="
if [ ! -f "${OUT_ROOT}/corpus/train.jsonl" ]; then
  ${PYTHON} data/build_corpus_v4.py \
    --out_dir "${OUT_ROOT}/corpus" \
    --bench eval/bench_v4_500.json \
    --scale cloud
fi

echo "=== [2/5] Train Pure Single-Char CJK (6500) + EN-BPE (V=10240) Tokenizer ==="
if [ ! -f "${OUT_ROOT}/tokenizer_v4.json" ]; then
  ${PYTHON} data/train_tokenizer_v4.py \
    --corpus "${OUT_ROOT}/corpus/train.jsonl" \
    --out "${OUT_ROOT}/tokenizer_v4.json" \
    --vocab_size 10240 --n_cjk 6500 --max_lines 4000000
fi

echo "=== [3/5] Tokenize & Pack uint16 Memmap Shards (with 38% Native Cursor FIM) ==="
if [ ! -f "${OUT_ROOT}/tokens/train.bin" ]; then
  ${PYTHON} train/prepare_tokens_v4.py \
    --corpus_dir "${OUT_ROOT}/corpus" \
    --tokenizer "${OUT_ROOT}/tokenizer_v4.json" \
    --out_dir "${OUT_ROOT}/tokens" \
    --fim_ratio 0.38
fi

echo "=== [4/5] Multi-GPU DDP Pretraining (${PRESET}, ${TOTAL_TOKENS} tokens, ${NGPU} GPUs) ==="
# Effective batch size = NGPU * micro_batch(32) * grad_accum(2) * seq_len(512) = 262,144 tok/step on 8 GPUs
torchrun --standalone --nproc_per_node="${NGPU}" train/pretrain_v4.py \
  --preset "${PRESET}" \
  --train_bin "${OUT_ROOT}/tokens/train.bin" \
  --val_bin "${OUT_ROOT}/tokens/val.bin" \
  --tokenizer "${OUT_ROOT}/tokenizer_v4.json" \
  --bench eval/bench_v4_500.json \
  --out_dir "${OUT_ROOT}/${PRESET}_pretrain" \
  --seq_len 512 --micro_batch 32 --grad_accum 2 \
  --total_tokens "${TOTAL_TOKENS}" \
  --peak_lr 8e-4 --min_lr 4e-5 \
  --eval_interval 1000

echo "=== [5a/5] Offline Open-Source Base Teacher Distillation Cache (${TEACHER}) ==="
if [ ! -f "${OUT_ROOT}/distill_cache.pt" ]; then
  ${PYTHON} train/build_distill_cache_v4.py \
    --teacher "${TEACHER}" \
    --corpus_jsonl "${OUT_ROOT}/corpus/train.jsonl" \
    --homophones_json artifacts/wetype_homophones.json \
    --seg_vocab_json artifacts/wetype_seg_vocab.json \
    --tokenizer "${OUT_ROOT}/tokenizer_v4.json" \
    --bench eval/bench_v4_500.json \
    --out "${OUT_ROOT}/distill_cache.pt" \
    --max_examples "${DISTILL_EXAMPLES}" --cn_en_quota $((DISTILL_EXAMPLES / 5)) \
    --max_per_word 400 --batch_ex 24
fi

echo "=== [5b/5] Strictly lp=0 Sequence KL + Cursor FIM Bayes Distillation (BF16, <=1.5 epochs for MoE!) ==="
${PYTHON} train/distill_v4.py \
  --ckpt "${OUT_ROOT}/${PRESET}_pretrain/best_ppl.pt" \
  --distill_cache "${OUT_ROOT}/distill_cache.pt" \
  --train_bin "${OUT_ROOT}/tokens/train.bin" \
  --val_bin "${OUT_ROOT}/tokens/val.bin" \
  --tokenizer "${OUT_ROOT}/tokenizer_v4.json" \
  --bench eval/bench_v4_500.json \
  --out_dir "${OUT_ROOT}/${PRESET}_distill_bf16" \
  --steps 2000 --lr 4.0e-5 --lm_batch 64 --lm_weight 0.80 --kd_weight 0.20 --tau 1.2 --eval_interval 250

echo "=== [EXPORT & GATE] Export .imebin v2 + Q4 500-Case Gate + ECE* Calibration ==="
${PYTHON} eval/export_and_eval_v4.py \
  --ckpt "${OUT_ROOT}/${PRESET}_distill_bf16/best_distill.pt" \
  --tokenizer "${OUT_ROOT}/tokenizer_v4.json" \
  --char_pinyin artifacts/v4_char_pinyin.json \
  --en_dict artifacts/english_30k.dict \
  --bench eval/bench_v4_500.json \
  --out_imebin "${OUT_ROOT}/${PRESET}_v4_q4.imebin" \
  --out_json "${OUT_ROOT}/${PRESET}_v4_report.json"

echo "=== CLOUD V4 PIPELINE COMPLETE ==="
