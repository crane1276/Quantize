#!/usr/bin/env bash
#SBATCH -J nsys_fp8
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
export LD_LIBRARY_PATH="/home/liht/.venvs/mixq/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"

which nsys

export MODEL_PATH=/data/nfs3/Llama-2-7b-hf
export FP8_PATH=/home/liht/Quantize/runs/fp8_int8_offline_140145/mix_fp8
export BATCH=8
export SEQ=64
export WARM=12
export BATCH_SIZE=$BATCH
export WORLD_SIZE=1

OUT_DIR=/home/liht/Quantize/runs/nsys_fp8_${SLURM_JOB_ID}
mkdir -p "$OUT_DIR"

nsys profile \
  --trace=cuda,nvtx,osrt,cublas,cudnn \
  --sample=none \
  --cpuctxsw=none \
  --force-overwrite=true \
  -o "$OUT_DIR/fp8_decode" \
  python /home/liht/Quantize/MIXQ/.tmp_profile_fp8_decode.py

nsys stats --report gpu-kern-summary,gpu-kern-exec-time,cuda-api-summary "$OUT_DIR/fp8_decode.nsys-rep" > "$OUT_DIR/fp8_decode.stats.txt"

echo "[done] $OUT_DIR"
