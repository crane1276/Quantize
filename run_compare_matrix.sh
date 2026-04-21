#!/usr/bin/env bash
set -euo pipefail

# 按需改成你空闲的 GPU
export CUDA_VISIBLE_DEVICES=3
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "/home/zhougy/mixq-sandbox/MIXQ"
export MIXQ_ROOT="$(pwd)"
export QUIK_HOME="/home/zhougy/mixq-sandbox/QUIK"
export PYTHONPATH="${QUIK_HOME}:${MIXQ_ROOT}"

FP16="/data/llama-2-7b"
MIX8="/home/zhougy/mixq-sandbox/data/quant8/Llama-2-7b"
QUIK4="/home/zhougy/mixq-sandbox/data/quant4/Llama-2-7b"

mkdir -p output/throughput/fp16 output/throughput/mix output/throughput/quik

RUN='conda run -n mixq-sandbox python3 benchflops.py'

for SEQ in 64 128 256; do
  for BS in 32 64 128 256; do
    echo "======== seq=${SEQ} batch=${BS} ========"

    echo "--- fp16 ---"
    ${RUN} --model_type fp16 --model_path "${FP16}" --quant_file "${FP16}" \
      --batch_size "${BS}" --bit 8 --seq_length "${SEQ}" || true

    echo "--- mix 8bit ---"
    ${RUN} --model_type mix --model_path "${MIX8}" --quant_file "${MIX8}" \
      --batch_size "${BS}" --bit 8 --seq_length "${SEQ}" || true

    echo "--- quik 4bit ---"
    ${RUN} --model_type quik --model_path "${QUIK4}" --quant_file "${QUIK4}" \
      --batch_size "${BS}" --bit 4 --seq_length "${SEQ}" || true

    echo
  done
done
