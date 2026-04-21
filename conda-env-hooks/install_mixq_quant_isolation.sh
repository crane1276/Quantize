#!/usr/bin/env bash
# 将「激活 mixq-sandbox 时自动 PYTHONNOUSERSITE=1」安装到当前 CONDA_PREFIX。
# 用法（已 conda activate mixq-sandbox 后）：
#   bash conda-env-hooks/install_mixq_quant_isolation.sh

set -euo pipefail
: "${CONDA_PREFIX:?请先 conda activate mixq-sandbox}"

ACT="${CONDA_PREFIX}/etc/conda/activate.d"
DEACT="${CONDA_PREFIX}/etc/conda/deactivate.d"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$ACT" "$DEACT"
install -m 0644 "$HERE/mixq_quant_isolation_activate.sh" "$ACT/mixq_quant_isolation.sh"
install -m 0644 "$HERE/mixq_quant_isolation_deactivate.sh" "$DEACT/mixq_quant_isolation.sh"
echo "Installed conda hooks into $ACT and $DEACT"
