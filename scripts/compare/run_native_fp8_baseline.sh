#!/usr/bin/env bash
# 原生 FP8 可控基线：fp_features=0 + mixlib FP8 fused（非 PureFP8Linear）
set -euo pipefail

SANDBOX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MIXQ_ROOT="$SANDBOX_ROOT/MIXQ"
source "$SANDBOX_ROOT/scripts/mixq_quant_env.sh"

export MODEL_PATH="${MODEL_PATH:-/data/llama-2-7b}"
export FP8_QUANT_PATH="${FP8_QUANT_PATH:-$SANDBOX_ROOT/data/fp8_no_outlier/Llama-2-7b}"
export BATCH_SIZE="${BATCH_SIZE:-512}"
export SEQ_LENGTH="${SEQ_LENGTH:-128}"
export NATIVE_FP8_PRESET="${NATIVE_FP8_PRESET:-eng_balanced}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

cd "$MIXQ_ROOT"
export PYTHONPATH="$MIXQ_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ ! -f "$FP8_QUANT_PATH/fp8_model.pt" ]]; then
  echo "[quant] fp_features=0 (no act_scales top-k) ..."
  python examples/basic_quant_fp8.py \
    --model_path "$MODEL_PATH" \
    --quant_file "$FP8_QUANT_PATH" \
    --fp_features 0 \
    --use_scaled_mm
fi

py_args=(
  "$MIXQ_ROOT/benchflops_native_fp8_baseline.py"
  --model_path "$MODEL_PATH"
  --fp8_quant_path "$FP8_QUANT_PATH"
  --batch_size "$BATCH_SIZE"
  --seq_length "$SEQ_LENGTH"
  --preset "$NATIVE_FP8_PRESET"
)
[[ "${SWEEP_PRESETS:-0}" == "1" ]] && py_args+=(--sweep_presets)
[[ -n "${OUTPUT_JSON:-}" ]] && py_args+=(--output_json "$OUTPUT_JSON")

python "${py_args[@]}"
