#!/usr/bin/env bash
set -euo pipefail

SANDBOX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MIXQ_ROOT="$SANDBOX_ROOT/MIXQ"
source "$SANDBOX_ROOT/scripts/mixq_quant_env.sh"

export MODEL_PATH="${MODEL_PATH:-/data/llama-2-7b}"
export MIXQ_FP8_QUANT_PATH="${MIXQ_FP8_QUANT_PATH:-$SANDBOX_ROOT/data/quant_fp8_kernel_compact/Llama-2-7b}"
export MIXQ_W4A8_FLOAT_QUANT_PATH="${MIXQ_W4A8_FLOAT_QUANT_PATH:-$SANDBOX_ROOT/data/w4a8_float/Llama-2-7b/fpfeat_256}"
export BATCH_SIZE="${BATCH_SIZE:-512}"
export SEQ_LENGTH="${SEQ_LENGTH:-128}"
export DATASET_PATH="${DATASET_PATH:-wikitext}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

py_args=(
  "$MIXQ_ROOT/benchflops_llama2_w8_w4_plain_fp8_decode.py"
  --model_path "$MODEL_PATH"
  --mixq_fp8_quant_path "$MIXQ_FP8_QUANT_PATH"
  --mixq_w4a8_float_quant_path "$MIXQ_W4A8_FLOAT_QUANT_PATH"
  --batch_size "$BATCH_SIZE"
  --seq_length "$SEQ_LENGTH"
  --dataset_path "$DATASET_PATH"
  --warm_cache_rounds "${WARM_CACHE_ROUNDS:-8}"
  --cuda_alloc_expandable
  --w8a8_compile_layers
)
[[ -n "${OUTPUT_JSON:-}" ]] && py_args+=(--output_json "$OUTPUT_JSON")
[[ "${PLAIN_COMPILE:-0}" == "1" ]] && py_args+=(--plain_compile_layers)

cd "$MIXQ_ROOT"
export PYTHONPATH="$MIXQ_ROOT${PYTHONPATH:+:$PYTHONPATH}"
python "${py_args[@]}"
