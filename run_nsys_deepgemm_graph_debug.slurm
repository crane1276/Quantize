#!/usr/bin/env bash
#SBATCH -J nsys_dg_graph
#SBATCH -p debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o /home/liht/Quantize/slurm-%j.out
#SBATCH -e /home/liht/Quantize/slurm-%j.err
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
source /home/liht/.venvs/mixq/bin/activate
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH="/home/liht/.venvs/mixq/lib/python3.10/site-packages/torch/lib:/home/liht/.venvs/mixq/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
cd /home/liht
OUT_DIR=/home/liht/Quantize/runs/nsys_dg_graph_${SLURM_JOB_ID}
mkdir -p "$OUT_DIR"
nsys profile --trace=cuda,nvtx,osrt,cublas,cudnn --sample=none --cpuctxsw=none --force-overwrite=true -o "$OUT_DIR/deepgemm_graph" python /home/liht/Quantize/.tmp_deepgemm_graph_probe.py
nsys stats -r cuda_api_sum,cuda_gpu_kern_sum -f csv -o "$OUT_DIR/deepgemm_graph" "$OUT_DIR/deepgemm_graph.nsys-rep"
echo "[done] $OUT_DIR"
