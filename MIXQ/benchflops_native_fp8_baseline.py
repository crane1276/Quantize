#!/usr/bin/env python3
"""
原生 FP8 可控基线（无 MixQ 离群）：fp_features=0 + FP8Linear + mixlib scaled_mm + fuse_fp8。

与 plain_fp8（PureFP8Linear）不同，本脚本走仓库已有的工程优化 FP8 路径，用于公平对比 MixQ W4A8。

预设（--preset）：
  eng_full        — compile + CUDA graph + compact（性能优先，显存较低）
  eng_balanced    — compile，无 graph，不 compact（更接近「略弱于 W4A8」的显存/性能平衡）
  eng_conservative — 无 compile/graph，不 compact（最弱基线，调试用）
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys

from benchflops_w4a8_int_vs_fp8_compare import run_fp8_fused_decode_benchmark

PRESETS: dict[str, dict] = {
    "eng_full": {
        "compile_layers": True,
        "cuda_graph": True,
        "compact_weights": True,
        "warm_cache_rounds": 8,
        "note": "FP8 eng-opt: compile + CUDA graph + compact; fp_features=0",
    },
    "eng_balanced": {
        "compile_layers": True,
        "cuda_graph": False,
        "compact_weights": False,
        "warm_cache_rounds": 8,
        "note": "FP8 eng-opt: compile, no graph, no compact (higher VRAM, ~target gap vs W4A8)",
    },
    "eng_conservative": {
        "compile_layers": False,
        "cuda_graph": False,
        "compact_weights": False,
        "warm_cache_rounds": 4,
        "note": "FP8 eng-opt: minimal opts for debug / lower perf ceiling",
    },
}


def _emit(payload: dict) -> None:
    print(f"RESULT_JSON:{json.dumps(payload, ensure_ascii=False)}", flush=True)


def _run_benchmark(args: argparse.Namespace) -> dict:
    preset = PRESETS[args.preset]
    if preset.get("cuda_graph"):
        os.environ["MIXQ_USE_CUDA_GRAPH"] = "1"
    else:
        os.environ.pop("MIXQ_USE_CUDA_GRAPH", None)

    os.environ["BATCH_SIZE"] = str(args.batch_size)
    os.environ["WORLD_SIZE"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    print(f"============= native_fp8_baseline preset={args.preset} =============", flush=True)
    tps, vram = run_fp8_fused_decode_benchmark(
        model_path=args.model_path,
        quant_path=args.fp8_quant_path,
        batch_size=args.batch_size,
        seq_length=args.seq_length,
        dataset_path=args.dataset_path,
        use_scaled_mm=True,
        ft_mixlib_norm=False,
        no_streamlined_rmsnorm=False,
        compile_layers=bool(preset["compile_layers"]),
        compile_mode=args.compile_mode,
        warm_cache_rounds=int(preset["warm_cache_rounds"]),
        compact_weights=bool(preset["compact_weights"]),
    )
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass

    return {
        "leg": "native_fp8_baseline",
        "preset": args.preset,
        "decode_tok_s": tps,
        "peak_vram_gb": vram,
        "status": "ok",
        "fp_features": 0,
        "use_scaled_mm": True,
        **{k: preset[k] for k in ("compile_layers", "cuda_graph", "compact_weights", "warm_cache_rounds", "note")},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Native FP8 controlled baseline (no MixQ outliers)")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--fp8_quant_path", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--seq_length", type=int, default=128)
    p.add_argument("--dataset_path", type=str, default="wikitext")
    p.add_argument("--compile_mode", type=str, default="max-autotune-no-cudagraphs")
    p.add_argument(
        "--preset",
        type=str,
        default="eng_balanced",
        choices=tuple(PRESETS.keys()),
        help="eng_balanced 推荐作对比 W4A8 的可控基线",
    )
    p.add_argument("--output_json", type=str, default="")
    p.add_argument("--sweep_presets", action="store_true", help="依次跑全部 preset 并写汇总 JSON")
    p.add_argument("--internal_child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.internal_child:
        try:
            _emit(_run_benchmark(args))
        except Exception as e:
            _emit(
                {
                    "leg": "native_fp8_baseline",
                    "preset": args.preset,
                    "status": "error",
                    "error": str(e),
                    "decode_tok_s": None,
                    "peak_vram_gb": None,
                }
            )
        return

    presets = list(PRESETS.keys()) if args.sweep_presets else [args.preset]
    mixq_root = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.copy()
    env["PYTHONPATH"] = mixq_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    results: dict = {}
    for preset in presets:
        print(f"\n>>> subprocess preset={preset}", flush=True)
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--model_path",
            args.model_path,
            "--fp8_quant_path",
            args.fp8_quant_path,
            "--batch_size",
            str(args.batch_size),
            "--seq_length",
            str(args.seq_length),
            "--dataset_path",
            args.dataset_path,
            "--compile_mode",
            args.compile_mode,
            "--preset",
            preset,
            "--internal_child",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=mixq_root)
        text_out = (proc.stdout or "") + (proc.stderr or "")
        print(text_out, end="" if text_out.endswith("\n") else "\n", flush=True)
        row = None
        for line in text_out.splitlines():
            if line.startswith("RESULT_JSON:"):
                row = json.loads(line[len("RESULT_JSON:") :])
        results[preset] = row or {"status": "error", "error": f"exit {proc.returncode}"}

    print("\n============= native_fp8_baseline summary =============", flush=True)
    for preset, r in results.items():
        if r.get("status") == "ok":
            print(
                f"  [{preset}] {r['decode_tok_s']:.2f} tok/s  {r['peak_vram_gb']:.2f} GB  ({r.get('note', '')})",
                flush=True,
            )
        else:
            print(f"  [{preset}] FAILED: {r.get('error', '')}", flush=True)

    out_path = args.output_json or os.path.join(
        os.path.dirname(mixq_root),
        "output",
        f"native_fp8_baseline_b{args.batch_size}_s{args.seq_length}.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_path": args.model_path,
                "fp8_quant_path": args.fp8_quant_path,
                "batch_size": args.batch_size,
                "seq_length": args.seq_length,
                "results": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
