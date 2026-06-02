#!/usr/bin/env python3
"""
全量 MMLU（lm_eval 官方口径）：MixQ W4A8 float vs 原生 FP8（fp_features=0，eng_conservative 量化产物）。

- 评测器：lm_eval.simple_evaluate，tasks=mmlu，num_fewshot=5（与 run_mmlu_three_way.py 一致）
- 指标：results['mmlu']['acc,none']（官方聚合准确率）
- 原生 FP8 与 bench 中 eng_conservative 使用同一套 fp8_no_outlier 权重；MMLU 不做 torch.compile/CUDA graph
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import importlib.util

import torch

_MIXQ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "MIXQ"))
if _MIXQ_ROOT not in sys.path:
    sys.path.insert(0, _MIXQ_ROOT)

_THREE_WAY = os.path.join(os.path.dirname(__file__), "run_mmlu_three_way.py")
_spec = importlib.util.spec_from_file_location("run_mmlu_three_way", _THREE_WAY)
_mmlu = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mmlu)

build_tokenizer = _mmlu.build_tokenizer
eval_model_lm_eval = _mmlu.eval_model_lm_eval
load_fp8_fused = _mmlu.load_fp8_fused
load_w4a8_float = _mmlu.load_w4a8_float


def main() -> None:
    p = argparse.ArgumentParser(description="MMLU: mixq_w4a8_float vs native_fp8 (fp8_no_outlier)")
    p.add_argument("--model_path", required=True)
    p.add_argument("--w4a8_float_quant_path", required=True)
    p.add_argument("--native_fp8_quant_path", required=True, help="fp_features=0，如 data/fp8_no_outlier/Llama-2-7b")
    p.add_argument("--tasks", type=str, default="mmlu")
    p.add_argument("--num_fewshot", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--limit", type=float, default=0.0, help="0=全量；0.02=2% 用于耗时探测")
    p.add_argument("--only", type=str, default="", help="mixq_w4a8_float,native_fp8_eng_conservative")
    p.add_argument("--output_json", type=str, default="")
    p.add_argument("--estimate_only", action="store_true", help="只跑 1% 探测并打印全量耗时估计，不跑全量")
    args = p.parse_args()

    if args.estimate_only:
        args.limit = 0.01
        args.only = "mixq_w4a8_float"

    os.environ["BATCH_SIZE"] = "1"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    tokenizer = build_tokenizer(args.model_path)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    limit = None if args.limit <= 0 else args.limit
    only = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    all_runs = [
        ("mixq_w4a8_float", lambda: load_w4a8_float(args.model_path, args.w4a8_float_quant_path)),
        (
            "native_fp8_eng_conservative",
            lambda: load_fp8_fused(args.model_path, args.native_fp8_quant_path, use_scaled_mm=True),
        ),
    ]
    runs = [(n, ld) for n, ld in all_runs if only is None or n in only]

    results: dict = {}
    wall_times: dict[str, float] = {}

    for name, loader in runs:
        print(f"===== MMLU running: {name} (limit={limit}) =====", flush=True)
        t0 = time.perf_counter()
        model = None
        try:
            model = loader()
            acc_official, acc_macro, detail = eval_model_lm_eval(
                model,
                tokenizer,
                tasks=tasks,
                batch_size=args.batch_size,
                num_fewshot=args.num_fewshot,
                limit=limit,
            )
            elapsed = time.perf_counter() - t0
            wall_times[name] = elapsed
            results[name] = {
                "accuracy": acc_official,
                "accuracy_macro_avg_subtasks": acc_macro,
                "tasks": detail,
                "wall_time_s": round(elapsed, 1),
                "status": "ok",
            }
            if acc_official is not None:
                print(f"[{name}] mmlu acc={acc_official:.4f}  wall={elapsed/60:.1f} min", flush=True)
            else:
                print(f"[{name}] mmlu acc=N/A macro={acc_macro}  wall={elapsed/60:.1f} min", flush=True)
        except Exception as e:
            wall_times[name] = time.perf_counter() - t0
            results[name] = {
                "accuracy": None,
                "tasks": {},
                "status": "error",
                "error": str(e),
                "wall_time_s": round(wall_times[name], 1),
            }
            print(f"[{name}] failed: {e}", flush=True)
        finally:
            if model is not None:
                del model
            gc.collect()
            torch.cuda.empty_cache()

    if args.estimate_only and wall_times:
        probe = next(iter(wall_times.values()))
        est_per_model_h = probe / 0.01 / 3600
        print("\n===== 全量 MMLU 用时估计（基于 1% 探测）=====", flush=True)
        print(f"  单次 1% 探测: {probe/60:.1f} min", flush=True)
        print(f"  单模型全量 (×100): ~{est_per_model_h:.1f} h", flush=True)
        print(f"  两模型串行全量: ~{est_per_model_h * 2:.1f} h", flush=True)
        print("  说明: 实际时间与磁盘缓存、GPU 负载、lm_eval 版本有关，建议留 20% 余量。", flush=True)
        return

    print("\n===== MMLU summary (W4A8 vs native FP8) =====", flush=True)
    w4 = results.get("mixq_w4a8_float", {})
    fp8 = results.get("native_fp8_eng_conservative", {})
    if w4.get("status") == "ok" and fp8.get("status") == "ok":
        a_w4, a_fp8 = w4["accuracy"], fp8["accuracy"]
        if isinstance(a_w4, (int, float)) and isinstance(a_fp8, (int, float)) and a_fp8 > 0:
            drop_pct = (a_fp8 - a_w4) / a_fp8 * 100.0
            print(f"  W4A8 acc={a_w4:.4f}  native_fp8 acc={a_fp8:.4f}  W4A8相对原生下降={drop_pct:.2f}%", flush=True)
            if drop_pct <= 2.0:
                print("  精度目标 (W4A8 相对原生 FP8 下降 ≤2%): PASS", flush=True)
            else:
                print("  精度目标 (W4A8 相对原生 FP8 下降 ≤2%): FAIL", flush=True)
    for k, v in results.items():
        if v.get("status") == "ok":
            print(f"  {k}: acc={v['accuracy']:.4f}  ({v.get('wall_time_s', 0)/60:.1f} min)", flush=True)
        else:
            print(f"  {k}: FAILED {v.get('error', '')}", flush=True)

    total_min = sum(wall_times.values()) / 60.0
    print(f"  总墙钟时间: {total_min:.1f} min", flush=True)

    if args.output_json:
        out = {
            "model_path": args.model_path,
            "w4a8_float_quant_path": args.w4a8_float_quant_path,
            "native_fp8_quant_path": args.native_fp8_quant_path,
            "tasks": tasks,
            "num_fewshot": args.num_fewshot,
            "batch_size": args.batch_size,
            "limit": limit,
            "evaluator": "lm_eval.simple_evaluate",
            "note": "native_fp8 uses fp8_no_outlier weights (same as eng_conservative quant artifact)",
            "results": results,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"saved: {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
