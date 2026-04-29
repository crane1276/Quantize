#!/usr/bin/env bash
#SBATCH -J mixq_fp8_int8
#SBATCH -p long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -o /home/liht/Quantize/slurm-%j.out
#SBATCH -e /home/liht/Quantize/slurm-%j.err

set -euo pipefail

source /home/liht/.venvs/mixq/bin/activate
export PYTHONNOUSERSITE=1
export PYTHONPATH=/home/liht/Quantize/MIXQ
export HF_HOME=/home/liht/.cache/huggingface
export TRANSFORMERS_CACHE=/home/liht/.cache/huggingface/transformers
export HF_DATASETS_CACHE=/home/liht/.cache/huggingface/datasets
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH="/home/liht/.venvs/mixq/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"

cd /home/liht/Quantize/MIXQ

MODEL_PATH=/data/nfs3/Llama-2-7b-hf
RUN_ROOT=/home/liht/Quantize/runs/fp8_int8_${SLURM_JOB_ID}
INT8_OUT=${RUN_ROOT}/mix_int8
FP8_OUT=${RUN_ROOT}/mix_fp8
ACT_SCALES=${RUN_ROOT}/act_scales.pt
CALIB_JSON=${RUN_ROOT}/calib_wikitext.jsonl
mkdir -p "${RUN_ROOT}"

echo "[info] host=$(hostname)"
echo "[info] run_root=${RUN_ROOT}"
python - <<'PY'
from datasets import load_dataset
import json, os
out = os.environ['CALIB_JSON']
os.makedirs(os.path.dirname(out), exist_ok=True)
ds = load_dataset('wikitext','wikitext-2-raw-v1',split='train[:2%]')
with open(out,'w',encoding='utf-8') as f:
    for x in ds:
        t=(x.get('text') or '').strip()
        if t:
            f.write(json.dumps({'text':t}, ensure_ascii=False) + '\n')
print('calib_written', out)
PY

python examples/smooth_quant_get_act.py \
  --model-name "${MODEL_PATH}" \
  --output-path "${ACT_SCALES}" \
  --dataset-path "${CALIB_JSON}" \
  --num-samples 128 \
  --seq-len 256

python basic_quant_mix.py \
  --model_path "${MODEL_PATH}" \
  --quant_file "${INT8_OUT}" \
  --w_bit 8

python basic_quant_fp8.py \
  --model_path "${MODEL_PATH}" \
  --quant_file "${FP8_OUT}" \
  --act_scales "${ACT_SCALES}" \
  --use_scaled_mm

python benchflops_w4a8_int_vs_fp8_compare.py \
  --model_path "${MODEL_PATH}" \
  --int_bit 8 \
  --int_quant_file "${INT8_OUT}" \
  --fp8_quant_path "${FP8_OUT}" \
  --batch_size 8 \
  --seq_length 64 \
  --dataset_path wikitext \
  --use_scaled_mm | tee "${RUN_ROOT}/compare.log"

echo "[info] done $(date '+%F %T')"
