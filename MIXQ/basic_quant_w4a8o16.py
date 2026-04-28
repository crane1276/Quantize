#!/usr/bin/env python3
"""
Root entry for W4A8O16 route:
- W4 main weights (packed int4)
- A8 main activations (float8 e4m3fn)
- O16 outlier channels (fp16)
"""
from __future__ import annotations

import os
import runpy
import sys

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    target = os.path.join(here, "examples", "basic_quant_w4a8o16.py")
    if not os.path.isfile(target):
        print(f"Missing {target}", file=sys.stderr)
        sys.exit(1)
    runpy.run_path(target, run_name="__main__")

