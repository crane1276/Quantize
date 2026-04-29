#!/bin/bash
#SBATCH -J check_graph_num
#SBATCH -p debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:40:00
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
OUT_DIR=/home/liht/Quantize/runs/check_graph_numeric_${SLURM_JOB_ID}
mkdir -p "$OUT_DIR"
export OUT_JSON="$OUT_DIR/check_graph_numeric.json"
export BATCH=8
export WARM=16
export GRAPH_WARM=8
export SEQ=32
python /home/liht/Quantize/MIXQ/.tmp_check_graph_numeric.py
