#!/usr/bin/env bash
set -euo pipefail

# Unified profiling entry for INT / FP8 routes.
# Keep the same benchmark harness and argument template, only switch route flag.
#
# Example:
#   bash profile_int_fp8_unified.sh \
#     --model_path /data/llama-2-7b \
#     --int_quant_file /home/zhougy/mixq-sandbox/data/quant8/Llama-2-7b \
#     --fp8_quant_path /home/zhougy/mixq-sandbox/data/quant_fp8_kernel_compact/Llama-2-7b \
#     --batch_size 8 --seq_length 8 --cuda 2 --out_dir /home/zhougy/mixq-sandbox/MIXQ/output/nsight

MODEL_PATH=""
INT_QUANT_FILE=""
FP8_QUANT_PATH=""
BATCH_SIZE=8
SEQ_LENGTH=8
INT_BIT=8
CUDA_DEV=0
OUT_DIR="$(pwd)/output/nsight"
TRACE_KIND="both" # nsys|perfetto|both

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model_path) MODEL_PATH="$2"; shift 2 ;;
    --int_quant_file) INT_QUANT_FILE="$2"; shift 2 ;;
    --fp8_quant_path) FP8_QUANT_PATH="$2"; shift 2 ;;
    --batch_size) BATCH_SIZE="$2"; shift 2 ;;
    --seq_length) SEQ_LENGTH="$2"; shift 2 ;;
    --int_bit) INT_BIT="$2"; shift 2 ;;
    --cuda) CUDA_DEV="$2"; shift 2 ;;
    --out_dir) OUT_DIR="$2"; shift 2 ;;
    --trace_kind) TRACE_KIND="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$MODEL_PATH" || -z "$INT_QUANT_FILE" || -z "$FP8_QUANT_PATH" ]]; then
  echo "Missing required args: --model_path --int_quant_file --fp8_quant_path" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

COMMON_ARGS=(
  --model_path "$MODEL_PATH"
  --int_quant_file "$INT_QUANT_FILE"
  --fp8_quant_path "$FP8_QUANT_PATH"
  --int_bit "$INT_BIT"
  --batch_size "$BATCH_SIZE"
  --seq_length "$SEQ_LENGTH"
  --use_scaled_mm
)

run_route() {
  local route="$1" # int|fp8
  local tag="$2"
  local route_flag=""
  if [[ "$route" == "int" ]]; then
    route_flag="--int_only"
  else
    route_flag="--fp8_only"
  fi

  local pycmd=(
    python "$(pwd)/benchflops_w4a8_int_vs_fp8_compare.py"
    "${COMMON_ARGS[@]}"
    "$route_flag"
  )

  if [[ "$TRACE_KIND" == "nsys" || "$TRACE_KIND" == "both" ]]; then
    nsys profile -f true -t cuda,nvtx,osrt,cudnn,cublas \
      -o "$OUT_DIR/${tag}" \
      "${pycmd[@]}"
  fi

  if [[ "$TRACE_KIND" == "perfetto" || "$TRACE_KIND" == "both" ]]; then
    if command -v tracebox >/dev/null 2>&1; then
      tracebox record --output="$OUT_DIR/${tag}.perfetto-trace" -- \
        "${pycmd[@]}"
    else
      echo "tracebox not found; skip perfetto for $tag" >&2
    fi
  fi
}

export CUDA_VISIBLE_DEVICES="$CUDA_DEV"
export PYTHONPATH="$(pwd)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_route "int" "int_w${INT_BIT}_b${BATCH_SIZE}_l${SEQ_LENGTH}"
run_route "fp8" "fp8_b${BATCH_SIZE}_l${SEQ_LENGTH}"

echo "Profiling finished. Output dir: $OUT_DIR"
