#!/usr/bin/env bash
# mixq-sandbox 量化工作区：只用 conda 环境内的包，不读 ~/.local。
#
# 已在本环境的 conda activate.d 里挂上自动隔离（PYTHONNOUSERSITE=1），因此通常只需：
#   conda activate mixq-sandbox
#
# 若你从非 conda 启动的 shell 里手动跑 python，可再 source 本脚本作为双保险：
#   source /path/to/mixq-sandbox/scripts/mixq_quant_env.sh

if [[ "${CONDA_DEFAULT_ENV:-}" != "mixq-sandbox" ]]; then
  echo "[mixq_quant_env] 警告: 当前 conda 环境是 '${CONDA_DEFAULT_ENV:-未激活}'，建议使用: conda activate mixq-sandbox" >&2
fi

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
# export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

echo "[mixq_quant_env] 已设置 PYTHONNOUSERSITE=1（与 activate.d 一致）；依赖见 requirements-quant.txt。"
