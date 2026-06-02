#!/usr/bin/env python3
"""
Llama-2-7b decode 三路对比（同 benchflops.generate 口径）：

  1) mixq_w8a8_fp8   — basic_quant_fp8 产物 + MixQ 离群 + mixlib FP8 fused + compile
  2) mixq_w4a8_float — w4a8_float 产物 + int4 主路 + FP16 离群 + fuse
  3) plain_fp8            — 弱基线：PureFP8Linear（仅 torch._scaled_mm，无 fuse）
  4) native_fp8_eng_opt   — 可控基线：fp_features=0 + mixlib FP8 fused + compile（推荐对比 W4A8）

默认 Batch=512, Decode=128；每路单独子进程避免显存/ datasets 冲突。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from benchflops_pure_fp8_mixq_w8_w4_decode_compare import run_pure_fp8_baseline_decode
from benchflops_w4a8_float_vs_w8a8_fp8_compare import run_w4a8_float, run_w8a8_fp8_fused
from benchflops_w4a8_int_vs_fp8_compare import run_fp8_fused_decode_benchmark

# native_fp8_eng_opt 默认 preset（可用环境变量 NATIVE_FP8_PRESET 覆盖思路见 run_native_fp8_baseline.sh）
_NATIVE_FP8_PRESET_ENG_BALANCED = {
    "compile_layers": True,
    "cuda_graph": False,
    "compact_weights": False,
    "warm_cache_rounds": 8,
}


def _emit(leg: str, payload: dict) -> None:
    print(f"RESULT_JSON:{json.dumps({'leg': leg, **payload}, ensure_ascii=False)}", flush=True)


def _run_leg(args: argparse.Namespace, leg: str) -> dict:
    if leg == "mixq_w8a8_fp8":
        tps, vram = run_fp8_fused_decode_benchmark(
            model_path=args.model_path,
            quant_path=args.mixq_fp8_quant_path,
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            dataset_path=args.dataset_path,
            use_scaled_mm=True,
            ft_mixlib_norm=False,
            no_streamlined_rmsnorm=False,
            compile_layers=args.w8a8_compile_layers,
            compile_mode=args.compile_mode,
            warm_cache_rounds=args.warm_cache_rounds,
        )
        return {
            "decode_tok_s": tps,
            "peak_vram_gb": vram,
            "status": "ok",
            "note": "MixQ fp8 + act_scales top-k outliers + fuse_fp8 + mixlib scaled_mm",
        }
    if leg == "mixq_w4a8_float":
        tps, vram = run_w4a8_float(
            args.model_path,
            args.mixq_w4a8_float_quant_path,
            args.batch_size,
            args.seq_length,
            args.dataset_path,
        )
        return {
            "decode_tok_s": tps,
            "peak_vram_gb": vram,
            "status": "ok",
            "note": "MixQ int4 main + fp16 outliers + int4FusedDequantize",
        }
    if leg == "plain_fp8":
        tps, vram, _ = run_pure_fp8_baseline_decode(
            model_path=args.model_path,
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            dataset_path=args.dataset_path,
            compile_layers=args.plain_compile_layers,
            compile_mode=args.compile_mode,
            warm_cache_rounds=args.warm_cache_rounds,
        )
        return {
            "decode_tok_s": tps,
            "peak_vram_gb": vram,
            "status": "ok",
            "note": "PureFP8Linear per-tensor; no act_scales outliers; no mixlib fuser",
        }
    if leg == "native_fp8_eng_opt":
        fp8_path = args.native_fp8_quant_path or args.mixq_fp8_quant_path.replace(
            "quant_fp8_kernel_compact", "fp8_no_outlier"
        )
        if not os.path.isdir(fp8_path) or not os.path.isfile(os.path.join(fp8_path, "fp8_model.pt")):
            fp8_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "data",
                "fp8_no_outlier",
                "Llama-2-7b",
            )
        preset = _NATIVE_FP8_PRESET_ENG_BALANCED
        if preset.get("cuda_graph"):
            os.environ["MIXQ_USE_CUDA_GRAPH"] = "1"
        else:
            os.environ.pop("MIXQ_USE_CUDA_GRAPH", None)
        tps, vram = run_fp8_fused_decode_benchmark(
            model_path=args.model_path,
            quant_path=fp8_path,
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            dataset_path=args.dataset_path,
            use_scaled_mm=True,
            ft_mixlib_norm=False,
            no_streamlined_rmsnorm=False,
            compile_layers=preset["compile_layers"],
            compile_mode=args.compile_mode,
            warm_cache_rounds=preset["warm_cache_rounds"],
            compact_weights=preset["compact_weights"],
        )
        return {
            "decode_tok_s": tps,
            "peak_vram_gb": vram,
            "status": "ok",
            "note": "Native FP8 eng_balanced: fp_features=0, mixlib+fuse+compile, no outlier",
            "fp8_quant_path": fp8_path,
        }
    raise ValueError(leg)


def _child_argv(args: argparse.Namespace, leg: str) -> list[str]:
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--model_path",
        args.model_path,
        "--mixq_fp8_quant_path",
        args.mixq_fp8_quant_path,
        "--mixq_w4a8_float_quant_path",
        args.mixq_w4a8_float_quant_path,
        "--batch_size",
        str(args.batch_size),
        "--seq_length",
        str(args.seq_length),
        "--dataset_path",
        args.dataset_path,
        "--compile_mode",
        args.compile_mode,
        "--warm_cache_rounds",
        str(args.warm_cache_rounds),
        "--only",
        leg,
        "--internal_child",
    ]
    if args.w8a8_compile_layers:
        cmd.append("--w8a8_compile_layers")
    if args.plain_compile_layers:
        cmd.append("--plain_compile_layers")
    if args.cuda_alloc_expandable:
        cmd.append("--cuda_alloc_expandable")
    return cmd


def main() -> None:
    p = argparse.ArgumentParser(description="MixQ W8A8 / W4A8 float / plain FP8 decode compare")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--mixq_fp8_quant_path", type=str, required=True)
    p.add_argument("--mixq_w4a8_float_quant_path", type=str, required=True)
    p.add_argument(
        "--native_fp8_quant_path",
        type=str,
        default="",
        help="fp_features=0 的 FP8 产物；默认 data/fp8_no_outlier/Llama-2-7b",
    )
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--seq_length", type=int, default=128)
    p.add_argument("--dataset_path", type=str, default="wikitext")
    p.add_argument("--compile_mode", type=str, default="max-autotune-no-cudagraphs")
    p.add_argument("--warm_cache_rounds", type=int, default=8)
    p.add_argument("--w8a8_compile_layers", action="store_true", default=True)
    p.add_argument("--plain_compile_layers", action="store_true", default=False)
    p.add_argument("--cuda_alloc_expandable", action="store_true")
    p.add_argument("--output_json", type=str, default="")
    p.add_argument(
        "--only",
        type=str,
        default="all",
        choices=("all", "mixq_w8a8_fp8", "mixq_w4a8_float", "plain_fp8", "native_fp8_eng_opt"),
    )
    p.add_argument("--internal_child", action="store_true")
    args = p.parse_args()

    if args.cuda_alloc_expandable:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    if args.internal_child:
        try:
            print(f"============= {args.only} =============", flush=True)
            _emit(args.only, _run_leg(args, args.only))
        except Exception as e:
            _emit(args.only, {"status": "error", "error": str(e), "decode_tok_s": None, "peak_vram_gb": None})
        return

    legs = (
        ["mixq_w8a8_fp8", "mixq_w4a8_float", "native_fp8_eng_opt", "plain_fp8"]
        if args.only == "all"
        else [args.only]
    )
    mixq_root = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.copy()
    env["PYTHONPATH"] = mixq_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    results: dict = {}
    for leg in legs:
        print(f"\n>>> subprocess: {leg}", flush=True)
        proc = subprocess.run(_child_argv(args, leg), capture_output=True, text=True, env=env, cwd=mixq_root)
        text_out = (proc.stdout or "") + (proc.stderr or "")
        print(text_out, end="" if text_out.endswith("\n") else "\n", flush=True)
        row = None
        for line in text_out.splitlines():
            if line.startswith("RESULT_JSON:"):
                row = json.loads(line[len("RESULT_JSON:") :])
        results[leg] = row or {"status": "error", "error": f"exit {proc.returncode}"}

    print("\n============= summary (Llama-2-7b, decode) =============", flush=True)
    for leg in legs:
        r = results.get(leg, {})
        if r.get("status") == "ok":
            print(f"  [{leg}] {r['decode_tok_s']:.2f} tok/s  {r['peak_vram_gb']:.2f} GB", flush=True)
            if r.get("note"):
                print(f"           {r['note']}", flush=True)
        else:
            print(f"  [{leg}] FAILED: {r.get('error', '')}", flush=True)

    out_path = args.output_json or os.path.join(
        os.path.dirname(mixq_root),
        "output",
        f"llama2_w8_w4_plain_fp8_decode_b{args.batch_size}_s{args.seq_length}.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_path": args.model_path,
                "mixq_fp8_quant_path": args.mixq_fp8_quant_path,
                "mixq_w4a8_float_quant_path": args.mixq_w4a8_float_quant_path,
                "batch_size": args.batch_size,
                "seq_length": args.seq_length,
                "w8a8_compile_layers": args.w8a8_compile_layers,
                "plain_compile_layers": args.plain_compile_layers,
                "results": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
