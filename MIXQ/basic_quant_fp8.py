#!/usr/bin/env python3
"""
MIXQ 根目录入口：FP8 量化（W8A8 float 路线产物，与 INT8 的 basic_quant_mix 配对）。

实现与 `examples/basic_quant_fp8.py` 相同。需 `--act_scales`（与 MIX 流程一致来源）。

示例：
  cd /path/to/MIXQ
  python basic_quant_fp8.py --model_path /data/Llama-2-7b-hf \\
    --quant_file ./output/fp8_llama --act_scales /path/to/act_scales.pt \\
    --use_scaled_mm

与 W4A8 INT 对比吞吐请用同目录 `benchflops_w4a8_int_vs_fp8_compare.py`（需先准备 w_bit=4 的 INT 量化目录与 FP8 目录）。

W4A8-FP4（与 W8A8 相同 MixQ 离群；主通道 FP4 权 + FP8 激活 + DeepGEMM）见 `basic_quant_w4a8_fp4.py`；`basic_quant_w4a8_float.py` 仅为兼容转发。
"""
from __future__ import annotations

import os
import runpy
import sys

if __name__ == "__main__":
    _here = os.path.dirname(os.path.abspath(__file__))
    _target = os.path.join(_here, "examples", "basic_quant_fp8.py")
    if not os.path.isfile(_target):
        print(f"Missing {_target}", file=sys.stderr)
        sys.exit(1)
    runpy.run_path(_target, run_name="__main__")
