#!/usr/bin/env python3
"""
兼容入口：历史上名为 W4A8-float；仓库现仅保留 **W4A8-FP4**（与 W8A8 相同 MixQ 离群 + 主 FP4 权 + FP8 激活 + DeepGEMM FP8×FP4）。

请改用 `basic_quant_w4a8_fp4.py`；本脚本仅转发到该实现。
"""
from __future__ import annotations

import os
import runpy
import sys

if __name__ == "__main__":
    _here = os.path.dirname(os.path.abspath(__file__))
    _target = os.path.join(_here, "examples", "basic_quant_w4a8_fp4.py")
    if not os.path.isfile(_target):
        print(f"Missing {_target}", file=sys.stderr)
        sys.exit(1)
    print(
        "[basic_quant_w4a8_float] 已弃用：请使用 basic_quant_w4a8_fp4.py。"
        " 产物为 w4a8_fp4_model.pt / quant_config_w4a8_fp4.json。",
        file=sys.stderr,
    )
    runpy.run_path(_target, run_name="__main__")
