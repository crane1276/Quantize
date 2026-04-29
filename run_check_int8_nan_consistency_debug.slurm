#!/bin/bash
#SBATCH -J check_i8_nan
#SBATCH -p debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -o /home/liht/Quantize/slurm-%j.out
#SBATCH -e /home/liht/Quantize/slurm-%j.err
set -euo pipefail
cd /home/liht/Quantize
source /home/liht/.venvs/mixq/bin/activate
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export PYTHONPATH=/home/liht/Quantize/MIXQ:/home/liht/Quantize/QComplier/quantkernel:${PYTHONPATH:-}
export LD_LIBRARY_PATH="/home/liht/.venvs/mixq/lib/python3.10/site-packages/torch/lib:/home/liht/.venvs/mixq/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
export MODEL_PATH=/data/nfs3/Llama-2-7b-hf
export INT8_PATH=/home/liht/Quantize/runs/fp8_int8_deepgemm_140189/mix_int8
OUT_DIR=/home/liht/Quantize/runs/check_int8_nan_${SLURM_JOB_ID}
mkdir -p "$OUT_DIR"
export OUT_JSON="$OUT_DIR/check_int8_nan.json"
python /home/liht/Quantize/MIXQ/.tmp_check_int8_nan_consistency.py
