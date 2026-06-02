#!/usr/bin/env python3
"""
MIXQ 根目录入口：8-bit MIX 量化（W8A8 INT 路线产物）。

实现与 `examples/basic_quant_mix.py` 相同。请先完成本步再跑 `benchflops.py --model_type mix`。

示例：
  cd /path/to/MIXQ
  python basic_quant_mix.py --model_path /data/Llama-2-7b-hf \\
    --quant_file ./output/quant8_llama --w_bit 8

FP8 产物用 `basic_quant_fp8.py`（需 act_scales）。W4A8-FP4（MixQ 离群 + 主 FP4 + FP8 激活 + DeepGEMM）产物用 `basic_quant_w4a8_fp4.py`；`basic_quant_w4a8_float.py` 仅为兼容转发。与 INT4 同口径对比 decode 用 `benchflops_w4a8_int_vs_fp8_compare.py`（INT 侧需 `--w_bit 4` 量化目录）。
仅对比 W4A8 INT 与 W8A8 INT 两条 mix 路线用 `benchflops_w4a8_vs_w8a8_int_compare.py`。
"""
from __future__ import annotations

import os
import runpy
import sys

if __name__ == "__main__":
    _here = os.path.dirname(os.path.abspath(__file__))
    _target = os.path.join(_here, "examples", "basic_quant_mix.py")
    if not os.path.isfile(_target):
        print(f"Missing {_target}", file=sys.stderr)
        sys.exit(1)
    runpy.run_path(_target, run_name="__main__")
