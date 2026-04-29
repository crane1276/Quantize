#!/bin/bash
#SBATCH -J nsys_i8f8_cmp
#SBATCH -p debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:55:00
#SBATCH -o /home/liht/Quantize/slurm-%j.out
#SBATCH -e /home/liht/Quantize/slurm-%j.err

set -euo pipefail

cd /home/liht/Quantize
source /home/liht/.venvs/mixq/bin/activate
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

export PYTHONPATH=/home/liht/Quantize/MIXQ:/home/liht/Quantize/QComplier/quantkernel:${PYTHONPATH:-}
export LD_LIBRARY_PATH="/home/liht/.venvs/mixq/lib/python3.10/site-packages/torch/lib:/home/liht/.venvs/mixq/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
export CUDA_MODULE_LOADING=EAGER

export MODEL_PATH=/data/nfs3/Llama-2-7b-hf
export INT8_PATH=/home/liht/Quantize/runs/fp8_int8_deepgemm_140189/mix_int8
export FP8_PATH=/home/liht/Quantize/runs/fp8_int8_deepgemm_140189/mix_fp8
export MIXQ_FP8_BACKEND=deepgemm
export BATCH_SIZE=8

# compile + graph settings
export COMPILE_FP8=1
export COMPILE_INT8=0
export COMPILE_MODE=max-autotune-no-cudagraphs
# Avoid inductor-owned cudagraph so we can evaluate manual graph stacking explicitly.
export TORCHINDUCTOR_CUDAGRAPHS=0

OUT_DIR=/home/liht/Quantize/runs/nsys_int8_fp8_graph_compile_${SLURM_JOB_ID}
mkdir -p "$OUT_DIR"
export OUT_JSON="$OUT_DIR/int8_fp8_graph_compile.json"
export BATCH=8
export WARM=16
export GRAPH_WARM=8
export SEQ=96

nsys profile --trace=cuda,nvtx,osrt,cublas,cudnn --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true -o "$OUT_DIR/int8_fp8_graph_compile" \
  python /home/liht/Quantize/MIXQ/.tmp_int8_fp8_graph_fair_compare.py

nsys stats -r cuda_api_sum,cuda_gpu_kern_sum,nvtx_sum -f csv -o "$OUT_DIR/int8_fp8_graph_compile" "$OUT_DIR/int8_fp8_graph_compile.nsys-rep"

echo "[done] $OUT_DIR"
