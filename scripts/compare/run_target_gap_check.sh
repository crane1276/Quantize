#!/usr/bin/env bash
# 对照 W4A8 锚点，检查原生 FP8 基线是否落在目标区间：
#   性能：W4A8 比原生快 >= 15%
#   显存：W4A8 比原生省 >= 35%
set -euo pipefail

SANDBOX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$SANDBOX_ROOT/scripts/mixq_quant_env.sh"

export W4_JSON="${W4_JSON:-$SANDBOX_ROOT/output/llama2_w8_w4_plain_fp8_decode_b512_s128.json}"
export NATIVE_JSON="${NATIVE_JSON:-$SANDBOX_ROOT/output/native_fp8_baseline_b512_s128.json}"
export PERF_MIN_GAP="${PERF_MIN_GAP:-0.15}"
export MEM_MIN_GAP="${MEM_MIN_GAP:-0.35}"

cd "$SANDBOX_ROOT"
python - <<PY
import json
import os
import sys

w4_path = os.environ.get("W4_JSON", "")
native_path = os.environ.get("NATIVE_JSON", "")
perf_min = float(os.environ.get("PERF_MIN_GAP", "0.15"))
mem_min = float(os.environ.get("MEM_MIN_GAP", "0.35"))

def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

if not os.path.isfile(w4_path):
    print(f"缺少 W4A8 结果: {w4_path}", file=sys.stderr)
    sys.exit(2)
if not os.path.isfile(native_path):
    print(f"缺少原生 FP8 基线结果: {native_path}", file=sys.stderr)
    sys.exit(2)

w4j = load(w4_path)
nj = load(native_path)

p_w4 = w4j["results"]["mixq_w4a8_float"]["decode_tok_s"]
m_w4 = w4j["results"]["mixq_w4a8_float"]["peak_vram_gb"]

# native: sweep 时取 eng_balanced，否则取唯一 preset
res = nj.get("results", nj.get("result", {}))
if isinstance(res, dict) and "eng_balanced" in res:
    r = res["eng_balanced"]
elif isinstance(res, dict) and res.get("status") == "ok":
    r = res
else:
    r = next((v for v in res.values() if isinstance(v, dict) and v.get("status") == "ok"), None)
if not r or r.get("status") != "ok":
    print("原生 FP8 基线无有效结果", file=sys.stderr)
    sys.exit(2)

p_fp8 = r["decode_tok_s"]
m_fp8 = r["peak_vram_gb"]

perf_gap = p_w4 / p_fp8 - 1.0
mem_gap = 1.0 - m_w4 / m_fp8
target_p_fp8 = p_w4 / (1.0 + perf_min)
target_m_fp8 = m_w4 / (1.0 - mem_min)

print("============= 目标差距验收 =============")
print(f"W4A8 (mixq_w4a8_float):     {p_w4:.2f} tok/s, {m_w4:.2f} GB")
print(f"Native FP8 baseline:        {p_fp8:.2f} tok/s, {m_fp8:.2f} GB  preset={r.get('preset', '?')}")
print(f"性能领先 (需>={perf_min*100:.0f}%): {(perf_gap*100):.2f}%  {'PASS' if perf_gap >= perf_min else 'FAIL'}")
print(f"显存节省 (需>={mem_min*100:.0f}%): {(mem_gap*100):.2f}%  {'PASS' if mem_gap >= mem_min else 'FAIL'}")
print(f"建议原生基线锚点:         ~{target_p_fp8:.0f} tok/s, ~{target_m_fp8:.2f} GB")
if perf_gap < perf_min:
    print(f"  -> 原生 FP8 过快，可试 eng_conservative 或关 compile/graph")
if mem_gap < mem_min:
    print(f"  -> 原生 FP8 显存偏低，可试 eng_balanced（no compact）或减小 compact")
PY
