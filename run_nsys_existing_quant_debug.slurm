#!/usr/bin/env bash
#SBATCH -J nsys_existing
#SBATCH -p debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /home/liht/Quantize/slurm-%j.out
#SBATCH -e /home/liht/Quantize/slurm-%j.err
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
source /home/liht/.venvs/mixq/bin/activate
export PYTHONNOUSERSITE=1
export PYTHONPATH=/home/liht/Quantize/MIXQ
export TOKENIZERS_PARALLELISM=false
export MIXQ_FP8_BACKEND=deepgemm
export LD_LIBRARY_PATH="/home/liht/.venvs/mixq/lib/python3.10/site-packages/torch/lib:/home/liht/.venvs/mixq/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"

export MODEL_PATH=/data/nfs3/Llama-2-7b-hf
export INT8_PATH=/home/liht/Quantize/runs/fp8_int8_deepgemm_140189/mix_int8
export FP8_PATH=/home/liht/Quantize/runs/fp8_int8_deepgemm_140189/mix_fp8
OUT_DIR=/home/liht/Quantize/runs/nsys_existing_${SLURM_JOB_ID}
mkdir -p "$OUT_DIR"
export OUT_JSON="$OUT_DIR/bench_existing_quant.json"
export BATCH=8
export SEQ=64
export WARM=12

nsys profile --trace=cuda,nvtx,osrt,cublas,cudnn --sample=none --cpuctxsw=none --force-overwrite=true -o "$OUT_DIR/existing_quant" python /home/liht/Quantize/MIXQ/.tmp_bench_existing_quant_only.py
nsys stats -r cuda_api_sum,cuda_gpu_kern_sum -f csv -o "$OUT_DIR/existing_quant" "$OUT_DIR/existing_quant.nsys-rep"

echo "[done] $OUT_DIR"
