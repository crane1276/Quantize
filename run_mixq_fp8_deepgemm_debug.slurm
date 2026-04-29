#!/usr/bin/env bash
#SBATCH -J mixq_fp8_dg
#SBATCH -p debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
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

python -m pip install --no-index /home/liht/Quantize/wheels/flash_attn-2.5.8-cp310-cp310-linux_x86_64.whl >/dev/null

cd /home/liht/Quantize/MIXQ
export MODEL_PATH=/data/nfs3/Llama-2-7b-hf
export RUN_ROOT=/home/liht/Quantize/runs/fp8_int8_deepgemm_${SLURM_JOB_ID}
export INT8_OUT=${RUN_ROOT}/mix_int8
export FP8_OUT=${RUN_ROOT}/mix_fp8
export ACT_SCALES=${RUN_ROOT}/act_scales.pt
mkdir -p "$RUN_ROOT"

python /home/liht/Quantize/MIXQ/.tmp_run_int8_fp8_offline.py
