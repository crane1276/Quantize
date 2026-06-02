#!/usr/bin/env bash
# 全量 MMLU：MixQ W4A8 float vs 原生 FP8（fp8_no_outlier / eng_conservative 量化产物）
# 评测：lm_eval tasks=mmlu, 5-shot, batch_size=1（与 run_mmlu_three_way.sh 一致）
set -euo pipefail

SANDBOX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$SANDBOX_ROOT/scripts/mixq_quant_env.sh"

export MODEL_PATH="${MODEL_PATH:-/data/llama-2-7b}"
export W4A8_FLOAT_QUANT_PATH="${W4A8_FLOAT_QUANT_PATH:-$SANDBOX_ROOT/data/w4a8_float/Llama-2-7b/fpfeat_256}"
export NATIVE_FP8_QUANT_PATH="${NATIVE_FP8_QUANT_PATH:-$SANDBOX_ROOT/data/fp8_no_outlier/Llama-2-7b}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MMLU_LIMIT="${MMLU_LIMIT:-0}"
export MMLU_BATCH_SIZE="${MMLU_BATCH_SIZE:-1}"
export MMLU_NTRAIN="${MMLU_NTRAIN:-5}"

mkdir -p "$SANDBOX_ROOT/output/logs"

cd "$SANDBOX_ROOT"
export PYTHONPATH="$SANDBOX_ROOT/MIXQ${PYTHONPATH:+:$PYTHONPATH}"

if [[ "${MMLU_ESTIMATE_ONLY:-0}" == "1" ]]; then
  echo "===== MMLU 用时探测 (1% subset) ====="
  python "$SANDBOX_ROOT/scripts/compare/run_mmlu_w4_native_fp8.py" \
    --model_path "$MODEL_PATH" \
    --w4a8_float_quant_path "$W4A8_FLOAT_QUANT_PATH" \
    --native_fp8_quant_path "$NATIVE_FP8_QUANT_PATH" \
    --estimate_only \
    2>&1 | tee "$SANDBOX_ROOT/output/logs/mmlu_w4_native_fp8_estimate.log"
  exit 0
fi

echo "===== MMLU 全量：W4A8 vs native FP8 ====="
python "$SANDBOX_ROOT/scripts/compare/run_mmlu_w4_native_fp8.py" \
  --model_path "$MODEL_PATH" \
  --w4a8_float_quant_path "$W4A8_FLOAT_QUANT_PATH" \
  --native_fp8_quant_path "$NATIVE_FP8_QUANT_PATH" \
  --tasks "${MMLU_TASKS:-mmlu}" \
  --num_fewshot "$MMLU_NTRAIN" \
  --batch_size "$MMLU_BATCH_SIZE" \
  --limit "$MMLU_LIMIT" \
  ${MMLU_ONLY:+--only "$MMLU_ONLY"} \
  --output_json "${MMLU_OUTPUT_JSON:-$SANDBOX_ROOT/output/mmlu_w4a8_vs_native_fp8_full.json}" \
  2>&1 | tee "$SANDBOX_ROOT/output/logs/mmlu_w4_native_fp8_full.log"
