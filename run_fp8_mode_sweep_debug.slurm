#!/usr/bin/env bash
#SBATCH -J mixq_fp8_sweep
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
export LD_LIBRARY_PATH="/home/liht/.venvs/mixq/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
python -m pip install --no-index /home/liht/Quantize/wheels/flash_attn-2.5.8-cp310-cp310-linux_x86_64.whl >/dev/null
export MODEL_PATH=/data/nfs3/Llama-2-7b-hf
export INT8_PATH=/home/liht/Quantize/runs/fp8_int8_offline_140145/mix_int8
export FP8_PATH=/home/liht/Quantize/runs/fp8_int8_offline_140145/mix_fp8
export OUT_JSON=/home/liht/Quantize/runs/fp8_int8_offline_140145/fp8_mode_sweep.json
python /home/liht/Quantize/MIXQ/.tmp_fp8_mode_sweep.py
