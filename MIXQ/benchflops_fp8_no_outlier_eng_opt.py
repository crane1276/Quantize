#!/usr/bin/env python3
"""
无 MixQ 离群（fp_features=0）的 FP8 工程优化 decode 评测。

- 量化：basic_quant_fp8.py，fp_features=0，不使用 act_scales top-k
- 推理：FP8Linear + mixlib use_scaled_mm + fuse_fp8 + compile + CUDA Graph + warm cache
  （无离群列、无 FP16 addmm 旁路）
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from benchflops_w4a8_int_vs_fp8_compare import run_fp8_fused_decode_benchmark


def _emit(payload: dict) -> None:
    print(f"RESULT_JSON:{json.dumps(payload, ensure_ascii=False)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="FP8 eng-opt decode (no act_scales outliers)")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--fp8_quant_path", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--seq_length", type=int, default=128)
    p.add_argument("--dataset_path", type=str, default="wikitext")
    p.add_argument("--compile_mode", type=str, default="max-autotune-no-cudagraphs")
    p.add_argument("--warm_cache_rounds", type=int, default=8)
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--no_cuda_graph", action="store_true")
    p.add_argument("--output_json", type=str, default="")
    args = p.parse_args()

    os.environ["BATCH_SIZE"] = str(args.batch_size)
    os.environ["WORLD_SIZE"] = "1"
    if not args.no_cuda_graph:
        os.environ["MIXQ_USE_CUDA_GRAPH"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    print("============= fp8_eng_opt (fp_features=0, no outlier top-k) =============", flush=True)
    try:
        tps, vram = run_fp8_fused_decode_benchmark(
            model_path=args.model_path,
            quant_path=args.fp8_quant_path,
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            dataset_path=args.dataset_path,
            use_scaled_mm=True,
            ft_mixlib_norm=False,
            no_streamlined_rmsnorm=False,
            compile_layers=not args.no_compile,
            compile_mode=args.compile_mode,
            warm_cache_rounds=args.warm_cache_rounds,
            compact_weights=True,
        )
        payload = {
            "leg": "fp8_eng_opt",
            "decode_tok_s": tps,
            "peak_vram_gb": vram,
            "status": "ok",
            "fp_features": 0,
            "use_scaled_mm": True,
            "compile_layers": not args.no_compile,
            "cuda_graph": not args.no_cuda_graph,
            "note": "No act_scales top-k; mixlib FP8 + fuse + compile/graph",
        }
        _emit(payload)
        result = payload
    except Exception as e:
        result = {"leg": "fp8_eng_opt", "status": "error", "error": str(e)}
        _emit(result)

    out_path = args.output_json or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "output",
        f"fp8_no_outlier_eng_opt_b{args.batch_size}_s{args.seq_length}.json",
    )
    out_path = os.path.normpath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_path": args.model_path,
                "fp8_quant_path": args.fp8_quant_path,
                "batch_size": args.batch_size,
                "seq_length": args.seq_length,
                "result": result,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
