#!/usr/bin/env bash
# =============================================================================
# IME V5-Apex-MoE-50M RTX 4060 8GB Cutting-Edge Training Pipeline (~3-3.5h total!)
#   Strictly <= 50M Compute MoE (49.33M compute / 15.42M active backbone!):
#     - 10L d=512, GQA 8Q/2KV, QK-Norm, V=16,384 (6.5K single-char CJK + 9.5K EN/tech)
#     - DeepSeek-V3 Fine-Grained Aux-Loss-Free MoE: 1 Shared(256) + 12 Routed Top-2(160)
#     - 3 MTP Speculative Decoding Heads + 1,000,003x64 PQ16 Conditional Engram Memory
#     - Cutting-Edge Training Stack:
#         * Fine-Grained Sparse Upcycling from converged 2.5B-token V4.5-36M + FVT 16.3K
#         * Zero-Sync CUTLASS FastGroupedMM (`F.grouped_mm`) + `torch.compile`
#         * Hybrid Muon (Newton-Schulz BF16 5-step) + Fused AdamW Optimizer
#         * 4-Task Joint Training: Causal + Word-Boundary FIM + 6-Style <PY>-><OUT> Compose + PinCE
#         * Hard-Negative + Modern CN-EN Qwen3-4B-Base Distillation + STE QAT + EMA + PQ16 Calib
# Crash-resumable: skips completed stages automatically!
# =============================================================================
set -euo pipefail

cd ~/ime-model
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="$HOME/venvs/torch/bin/python"
V45_OUT="artifacts/v45_engram_36m"
BASE_CORPUS="artifacts/v4_mid36m/corpus"
OUT="artifacts/v5_apex_moe50m"
TOK="${OUT}/tokenizer_v5.json"
INIT_CKPT="${OUT}/v5_moe50m_upcycle_init.pt"
mkdir -p "${OUT}"

echo "================================================================="
echo "[$(date '+%F %T')] STARTING IME-V5-Apex-MoE-50M RTX 4060 PIPELINE"
echo "================================================================="

# -----------------------------------------------------------------------------
# STAGE 0 (~45s): FVT Vocab (14.3K -> 16.3K) + Fine-Grained Sparse Upcycling + Cache Retok
# -----------------------------------------------------------------------------
if [ ! -f "${INIT_CKPT}" ] || [ ! -f "${OUT}/retok_qwen3_4b_hard85k.pt" ]; then
  echo "[$(date '+%F %T')] [STAGE 0] Building 16.3K tokenizer, Sparse-Upcycled 49.33M MoE & re-tokenizing 455K caches..."
  "${PY}" tools/build_v5_upcycle.py \
    --base_tok "${V45_OUT}/tokenizer_v45.json" \
    --en_words artifacts/v4/en_words.tsv \
    --out_tok "${TOK}" \
    --target_vocab 16384 \
    --base_ckpt "${V45_OUT}/pretrain/best_ppl.pt" \
    --out_ckpt "${INIT_CKPT}" \
    --engram_rows 1000003 \
    --engram_dim 64 \
    --retok_cache "${V45_OUT}/distill_qwen3_4b_hard85k.pt" "${OUT}/retok_qwen3_4b_hard85k.pt" \
    --retok_cache "${V45_OUT}/retok_qwen3_4b_250k.pt" "${OUT}/retok_qwen3_4b_250k.pt" \
    --retok_cache "${V45_OUT}/retok_qwen25_3b_100k.pt" "${OUT}/retok_qwen25_3b_100k.pt" \
    --retok_cache "${V45_OUT}/retok_qwen25_3b_cnen20k.pt" "${OUT}/retok_qwen25_3b_cnen20k.pt"
else
  echo "[$(date '+%F %T')] [STAGE 0] Upcycled init & re-tokenized caches already exist, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 1 (~12m): Pack Multi-Task uint16 Shards (Causal + FIM + 6-Style <PY>-><OUT> + Modern CN-EN)
# -----------------------------------------------------------------------------
if [ ! -f "${OUT}/tokens/meta.json" ]; then
  echo "[$(date '+%F %T')] [STAGE 1] Packing V5 multi-task shards (Causal 42% + FIM 26% + <PY>-><OUT> 32% + 120K modern CN-EN)..."
  "${PY}" train/prepare_v5_multitask.py \
    --corpus_dir "${BASE_CORPUS}" \
    --tokenizer "${TOK}" \
    --char_pinyin artifacts/v4_char_pinyin.json \
    --seg_vocab artifacts/wetype_seg_vocab.json \
    --bench eval/bench_v4_500.json \
    --out_dir "${OUT}/tokens" \
    --fim_ratio 0.26 \
    --compose_ratio 0.32 \
    --mixed_upsample 2 \
    --synth_cnen_docs 120000
else
  echo "[$(date '+%F %T')] [STAGE 1] V5 multi-task shards already packed, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 2 (~2.2h): Multi-Task Sparse MoE Pretraining (650M tokens, FastGroupedMM + Muon + PinCE + 3-MTP!)
# -----------------------------------------------------------------------------
PRE_DIR="${OUT}/pretrain"
if [ ! -f "${OUT}/v5_apex_moe50m_pretrain_q4.imebin" ]; then
  echo "[$(date '+%F %T')] [STAGE 2] Multi-Task Pretraining V5-Apex-MoE-50M (650M tok, FastGroupedMM + Muon + 1M Engram + 3-MTP)..."
  RESUME_ARG="--init_ckpt ${INIT_CKPT}"
  if [ -f "${PRE_DIR}/latest.pt" ]; then
    echo "  Resuming from existing ${PRE_DIR}/latest.pt"
    RESUME_ARG="--resume ${PRE_DIR}/latest.pt"
  fi
  "${PY}" train/pretrain_v4.py \
    --preset moe_50m_engram \
    --train_bin "${OUT}/tokens/train.bin" \
    --val_bin "${OUT}/tokens/val.bin" \
    --tokenizer "${TOK}" \
    --char_pinyin artifacts/v4_char_pinyin.json \
    --bench eval/bench_v4_500.json \
    --out_dir "${PRE_DIR}" \
    --seq_len 512 --micro_batch 16 --grad_accum 16 \
    --total_tokens 550000000 \
    --optimizer muon --muon_lr_mult 1.4 \
    --peak_lr 4.0e-4 --min_lr 3.5e-5 \
    --engram_lr_mult 3.5 \
    --pince_weight 0.35 \
    --mtp1_weight 0.20 --mtp2_weight 0.10 --mtp3_weight 0.05 \
    --mtp_every 4 \
    --compile \
    --py_probe \
    --eval_interval 400 \
    ${RESUME_ARG}

  echo "[$(date '+%F %T')] [STAGE 2b] Exporting Pretrain-only V5 IMEB0003 checkpoint & 500-case baseline..."
  PRE_BEST="${PRE_DIR}/best_ppl.pt"
  if [ ! -f "${PRE_BEST}" ]; then PRE_BEST="${PRE_DIR}/best_bench500.pt"; fi
  "${PY}" eval/export_and_eval_v4.py \
    --ckpt "${PRE_BEST}" \
    --tokenizer "${TOK}" \
    --char_pinyin artifacts/v4_char_pinyin.json \
    --en_dict artifacts/english_30k.dict \
    --bench eval/bench_v4_500.json \
    --out_imebin "${OUT}/v5_apex_moe50m_pretrain_q4.imebin" \
    --out_json "${OUT}/eval_v5_pretrain_q4.json"
else
  echo "[$(date '+%F %T')] [STAGE 2] Multi-task pretrain already complete, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 3a (~25m): Targeted Modern CN-EN + Student-Filtered Hard-Negative Qwen3-4B-Base Cache
# -----------------------------------------------------------------------------
V5_HARD_CACHE="${OUT}/distill_qwen3_4b_v5_hard40k.pt"
if [ ! -f "${V5_HARD_CACHE}" ]; then
  echo "[$(date '+%F %T')] [STAGE 3a] Mining + 16K Modern CN-EN Synth -> Student Hard-Neg Filter -> Qwen3-4B-Base:w8 labeling 40K..."
  PRE_BEST="${PRE_DIR}/best_ppl.pt"
  if [ ! -f "${PRE_BEST}" ]; then PRE_BEST="${PRE_DIR}/best_bench500.pt"; fi
  "${PY}" train/build_distill_cache_v4.py \
    --teacher "Qwen/Qwen3-4B-Base:w8" \
    --corpus_jsonl "${BASE_CORPUS}/train.jsonl" \
    --homophones_json artifacts/wetype_homophones.json \
    --seg_vocab_json artifacts/wetype_seg_vocab.json \
    --tokenizer "${TOK}" \
    --bench eval/bench_v4_500.json \
    --out "${V5_HARD_CACHE}" \
    --max_examples 220000 \
    --cn_en_quota 70000 \
    --synth_cnen_count 16000 \
    --max_per_word 140 \
    --max_docs_scan 10000000 \
    --student_filter_ckpt "${PRE_BEST}" \
    --student_margin_thresh 2.2 \
    --student_keep_target 40000 \
    --easy_replay_frac 0.08 \
    --batch_ex 8
else
  echo "[$(date '+%F %T')] [STAGE 3a] V5 hard-negative + modern CN-EN cache already built, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 3b (~38m): High-Intensity Multi-Task Distillation + <PY>-><OUT> Replay + 3-MTP + STE QAT + EMA + PQ16 Calib
# -----------------------------------------------------------------------------
DIST_DIR="${OUT}/distill_qat"
if [ ! -f "${DIST_DIR}/final_distill.pt" ]; then
  echo "[$(date '+%F %T')] [STAGE 3b] Distilling (40K V5 hard x3 + 455K broad) + <PY>-><OUT> Replay + Margin + PinCE + STE QAT + EMA + PQ16..."
  PRE_BEST="${PRE_DIR}/best_ppl.pt"
  if [ ! -f "${PRE_BEST}" ]; then PRE_BEST="${PRE_DIR}/best_bench500.pt"; fi
  "${PY}" train/distill_v4.py \
    --ckpt "${PRE_BEST}" \
    --distill_cache "${V5_HARD_CACHE}" "${OUT}/retok_qwen3_4b_hard85k.pt" "${OUT}/retok_qwen3_4b_250k.pt" "${OUT}/retok_qwen25_3b_100k.pt" "${OUT}/retok_qwen25_3b_cnen20k.pt" \
    --hard_upsample 3 \
    --cn_en_upsample 3 \
    --train_bin "${OUT}/tokens/train.bin" \
    --compose_bin "${OUT}/tokens/compose_train.bin" \
    --compose_weight 0.22 \
    --val_bin "${OUT}/tokens/val.bin" \
    --tokenizer "${TOK}" \
    --char_pinyin artifacts/v4_char_pinyin.json \
    --bench eval/bench_v4_500.json \
    --out_dir "${DIST_DIR}" \
    --steps 3500 --lr 4.5e-5 --engram_lr_mult 1.8 --lm_batch 24 \
    --lm_weight 0.72 --kd_weight 0.30 --tau 1.2 \
    --margin_weight 0.16 --margin_val 1.5 \
    --pince_weight 0.22 \
    --qat --edge_w8 \
    --ema_decay 0.995 \
    --pq16_calib_steps 350 \
    --eval_interval 250
else
  echo "[$(date '+%F %T')] [STAGE 3b] Distillation + QAT already complete, skipping."
fi

# -----------------------------------------------------------------------------
# STAGE 4 (~3m): Final Export (.imebin v3: Edge W8 + Mid MoE Q4_G32 + 1M Engram PQ16) + 500-Case Gate
# -----------------------------------------------------------------------------
echo "[$(date '+%F %T')] [STAGE 4] Exporting Final v5_apex_moe50m_q4.imebin (IMEB0003) & Running 500-Case Gate..."
"${PY}" eval/export_and_eval_v4.py \
  --ckpt "${DIST_DIR}/final_distill.pt" \
  --tokenizer "${TOK}" \
  --char_pinyin artifacts/v4_char_pinyin.json \
  --en_dict artifacts/english_30k.dict \
  --bench eval/bench_v4_500.json \
  --out_imebin "${OUT}/v5_apex_moe50m_final_q4.imebin" \
  --out_json "${OUT}/eval_v5_apex_moe50m_final_q4.json"

"${PY}" eval/export_and_eval_v4.py \
  --ckpt "${DIST_DIR}/best_distill.pt" \
  --tokenizer "${TOK}" \
  --char_pinyin artifacts/v4_char_pinyin.json \
  --en_dict artifacts/english_30k.dict \
  --bench eval/bench_v4_500.json \
  --out_imebin "${OUT}/v5_apex_moe50m_best_q4.imebin" \
  --out_json "${OUT}/eval_v5_apex_moe50m_best_q4.json"

"${PY}" -c "
import json, shutil
f1 = json.load(open('${OUT}/eval_v5_apex_moe50m_final_q4.json', encoding='utf-8'))
f2 = json.load(open('${OUT}/eval_v5_apex_moe50m_best_q4.json', encoding='utf-8'))
s1, s2 = f1['q4']['top1_pct'], f2['q4']['top1_pct']
if s1 >= s2:
    shutil.copy2('${OUT}/v5_apex_moe50m_final_q4.imebin', '${OUT}/v5_apex_moe50m_q4.imebin')
    shutil.copy2('${OUT}/eval_v5_apex_moe50m_final_q4.json', '${OUT}/eval_v5_apex_moe50m_q4.json')
    print(f'[WINNER] final_pq16_distill Q4={s1:.2f}% (vs best={s2:.2f}%) -> v5_apex_moe50m_q4.imebin')
else:
    shutil.copy2('${OUT}/v5_apex_moe50m_best_q4.imebin', '${OUT}/v5_apex_moe50m_q4.imebin')
    shutil.copy2('${OUT}/eval_v5_apex_moe50m_best_q4.json', '${OUT}/eval_v5_apex_moe50m_q4.json')
    print(f'[WINNER] best_distill Q4={s2:.2f}% (vs final={s1:.2f}%) -> v5_apex_moe50m_q4.imebin')
"

echo "================================================================="
echo "[$(date '+%F %T')] IME-V5-Apex-MoE-50M RTX 4060 PIPELINE COMPLETE!"
echo "================================================================="
