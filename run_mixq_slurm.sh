#!/usr/bin/env bash
#SBATCH -J mixq_flow
#SBATCH -p debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /home/liht/Quantize/slurm-%j.out
#SBATCH -e /home/liht/Quantize/slurm-%j.err

set -euo pipefail

echo "[info] host=$(hostname)"
echo "[info] start=$(date '+%F %T')"

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/home/liht/.cache/huggingface
export TRANSFORMERS_CACHE=/home/liht/.cache/huggingface/transformers
export HF_DATASETS_CACHE=/home/liht/.cache/huggingface/datasets

python3 -m venv /home/liht/.venvs/mixq
source /home/liht/.venvs/mixq/bin/activate
python -m pip install --upgrade pip setuptools wheel

python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install \
  transformers==4.45.1 \
  datasets==2.14.7 \
  accelerate==0.34.2 \
  safetensors==0.4.5 \
  sentencepiece==0.2.0 \
  huggingface_hub==0.24.6 \
  tqdm pandas scipy ninja

cd /home/liht/Quantize/QComplier/EETQ
python -m pip install -e .
cd /home/liht/Quantize/QComplier/quantkernel
python -m pip install -e .

cd /home/liht/Quantize/MIXQ

MODEL_PATH=/data/nfs3/Llama-2-7b-hf
RUN_ROOT=/home/liht/Quantize/runs/mixq_flow_${SLURM_JOB_ID}
QUANT_OUT=${RUN_ROOT}/quant8_llama2_7b
mkdir -p "${RUN_ROOT}"

python examples/basic_quant_mix.py \
  --model_path "${MODEL_PATH}" \
  --quant_file "${QUANT_OUT}" \
  --w_bit 8

python benchflops.py \
  --model_type mix \
  --model_path "${QUANT_OUT}" \
  --quant_file "${QUANT_OUT}" \
  --batch_size 8 \
  --bit 8 \
  --seq_length 64

echo "[info] done=$(date '+%F %T')"
echo "[info] outputs=${RUN_ROOT}"
