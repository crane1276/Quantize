#!/usr/bin/env python3
"""
MIXQ 根目录入口：W4A8 float 路线（与 W8A8 `basic_quant_fp8.py` 对称）。

- 主通道：与 W4A8 INT 相同的 MIX int4 权（per-out-channel scale + 固定离群 FP16 列）
- 前向：mixlib ExtractOutliers / FindRowScale(4bit) / int4FusedDequantize
- 需 `--act_scales` 与 `--fp_features`（>0），离群列选取逻辑与 `fp8_quant` 一致

示例：
  python basic_quant_w4a8_float.py --model_path /data/Llama-2-7b-hf \\
    --quant_file ./output/w4a8_float_llama --act_scales /path/to/act_scales.pt \\
    --fp_features 256

产物目录内：`w4a8_float_model.pt`、`quant_config_w4a8_float.json`（含 `fp_index_map`）。
推理前在 GPU 上对 Llama 调用 `fuse_w4a8_float_llama_model(model, MixLibCache(bit=4))` 做 QKV/gate-up 融合。
"""
from __future__ import annotations

import os
import runpy
import sys

if __name__ == "__main__":
    _here = os.path.dirname(os.path.abspath(__file__))
    _target = os.path.join(_here, "examples", "basic_quant_w4a8_float.py")
    if not os.path.isfile(_target):
        print(f"Missing {_target}", file=sys.stderr)
        sys.exit(1)
    runpy.run_path(_target, run_name="__main__")
