#!/usr/bin/env python3
"""
同口径 decode 对比（与 benchflops.generate 一致）：
  1) pure_fp8_baseline：全层 Linear -> PureFP8Linear（无离群、无 mixlib FP8 fused）
  2) mixq_w8a8_fp8：离线 FP8 产物 + fuse_fp8_llama_model + use_scaled_mm=True（MixQ W8A8 float）
  3) mixq_w4a8_fp4：W4A8-FP4 产物 + fuse_w4a8_fp4_llama_model（MixQ 离群 + 主 FP4 + FP8 激活 + DeepGEMM）

默认：Batch=512, Decode=128（可用 CLI 覆盖）。
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import inspect
import io
import json
import os
import re
import subprocess
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchflops import generate, prepare_data, warmup
from benchflops_w4a8_int_vs_fp8_compare import run_fp8_fused_decode_benchmark
from mixquant.Cache import MixLibCache
from mixquant.models.w4a8_fp4_llama_fuser import fuse_w4a8_fp4_llama_model
from mixquant.modules.pure_fp8_linear import PureFP8Linear
from mixquant.modules.w4a8_fp4_linear import W4A8FP4Linear
from mixquant.utils.module import get_named_linears, set_op_by_name


def _parse_decode_tps(text: str) -> float | None:
    m = re.search(r"\*\* Speed \(Decode\):\s*([0-9.]+)\s*tokens/second", text)
    if m:
        return float(m.group(1))
    m = re.search(r"Decode tokens/s\s*\|\s*([0-9.]+)\s*", text)
    if m:
        return float(m.group(1))
    return None


def _parse_vram_gb(text: str) -> float | None:
    m = re.search(r"\*\* Max Memory \(VRAM\):\s*([0-9.]+)\s*GB", text)
    if m:
        return float(m.group(1))
    return None


def _load_hf_cpu(model_path: str) -> torch.nn.Module:
    _fp_kwargs: dict = dict(
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="cpu",
        trust_remote_code=True,
    )
    try:
        if "weights_only" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters:
            _fp_kwargs["weights_only"] = False
    except (TypeError, ValueError):
        pass
    m = AutoModelForCausalLM.from_pretrained(model_path, **_fp_kwargs)
    m.eval()
    return m


def apply_pure_fp8_linears(model: torch.nn.Module) -> None:
    layers = model.model.layers if hasattr(model.model, "layers") else None
    if layers is None:
        raise ValueError("Only decoder models with model.layers are supported.")
    for layer in layers:
        named = get_named_linears(layer)
        for name, lin in named.items():
            set_op_by_name(layer, name, PureFP8Linear.from_linear(lin))


def run_pure_fp8_baseline_decode(
    *,
    model_path: str,
    batch_size: int,
    seq_length: int,
    dataset_path: str,
    compile_layers: bool,
    compile_mode: str,
    warm_cache_rounds: int,
) -> tuple[float | None, float | None, str]:
    os.environ["BATCH_SIZE"] = str(batch_size)
    os.environ["WORLD_SIZE"] = "1"

    model = _load_hf_cpu(model_path)
    apply_pure_fp8_linears(model)
    model = model.to("cuda")

    if compile_layers:
        try:
            import torch as _torch

            for i, layer in enumerate(model.model.layers):
                try:
                    layer.mlp = _torch.compile(layer.mlp, mode=compile_mode, fullgraph=False)
                except Exception as e:
                    print(f"[pure_fp8] skip compile mlp {i}: {e}")
                try:
                    layer.self_attn = _torch.compile(layer.self_attn, mode=compile_mode, fullgraph=False)
                except Exception as e:
                    print(f"[pure_fp8] skip compile attn {i}: {e}")
        except Exception as e:
            print(f"[pure_fp8] compile disabled: {e}")

    cache = MixLibCache(bit=8)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if not tokenizer.pad_token_id:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.model_max_length = sys.maxsize

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print("downloading data......")
        text = prepare_data(dataset_path)
        print("done......")
        tokens = tokenizer(text, truncation=False, return_tensors="pt").input_ids.to("cuda")
        warmup(model)
        if warm_cache_rounds > 0:
            with torch.inference_mode():
                cache.is_prefill = False
                for i in range(warm_cache_rounds):
                    batch_start = i * batch_size
                    inp = torch.as_tensor(
                        tokens[:, batch_start : batch_start + batch_size],
                        device=next(model.parameters()).device,
                    ).reshape((batch_size, 1))
                    _ = model(inp, use_cache=True)
            torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        print(f" -- Generating {seq_length} tokens (pure FP8 baseline decode)...")
        gen_times = generate(model, tokens, seq_length, batch_size, cache)
        device = next(model.parameters()).device
        memory_used = torch.cuda.max_memory_allocated(device) / (1024**3)
        memory_pct = memory_used / (torch.cuda.get_device_properties(device).total_memory / (1024**3)) * 100
        decode_tps = 1.0 / np.median(gen_times) * batch_size
        print(f" ** Speed (Decode): {decode_tps:.2f} tokens/second")
        print(f" ** Max Memory (VRAM): {memory_used:.2f} GB ({memory_pct:.2f}%)")

    printed = buf.getvalue()
    print(printed, end="")
    del tokens
    del tokenizer
    del cache
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return _parse_decode_tps(printed), _parse_vram_gb(printed), printed


def run_w4a8_fp4_decode(
    *,
    model_path: str,
    w4a8_quant_path: str,
    batch_size: int,
    seq_length: int,
    dataset_path: str,
    warm_cache_rounds: int,
) -> tuple[float | None, float | None, str]:
    import json as _json

    os.environ["BATCH_SIZE"] = str(batch_size)
    os.environ["WORLD_SIZE"] = "1"

    model = _load_hf_cpu(model_path)
    with open(os.path.join(w4a8_quant_path, "quant_config_w4a8_fp4.json"), "r", encoding="utf-8") as f:
        qcfg = _json.load(f)
    fp_index_map = qcfg.get("fp_index_map", {})

    for idx, layer in enumerate(model.model.layers):
        named = get_named_linears(layer)
        for name, linear in named.items():
            key = f"{idx}.{name}"
            fp_idx_list = fp_index_map.get(key, [])
            if not fp_idx_list:
                continue
            fp_idx = torch.tensor(fp_idx_list, device=linear.weight.device, dtype=torch.long)
            set_op_by_name(layer, name, W4A8FP4Linear.from_linear(linear, fp_indices=fp_idx))

    sd = torch.load(os.path.join(w4a8_quant_path, "w4a8_fp4_model.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=False)
    del sd
    model = model.to("cuda")
    cache = MixLibCache(bit=4)
    fuse_w4a8_fp4_llama_model(model, cache=cache)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if not tokenizer.pad_token_id:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.model_max_length = sys.maxsize

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print("downloading data......")
        text = prepare_data(dataset_path)
        print("done......")
        tokens = tokenizer(text, truncation=False, return_tensors="pt").input_ids.to("cuda")
        warmup(model)
        if warm_cache_rounds > 0:
            with torch.inference_mode():
                cache.is_prefill = False
                for i in range(warm_cache_rounds):
                    batch_start = i * batch_size
                    inp = torch.as_tensor(
                        tokens[:, batch_start : batch_start + batch_size],
                        device=next(model.parameters()).device,
                    ).reshape((batch_size, 1))
                    _ = model(inp, use_cache=True)
            torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        print(f" -- Generating {seq_length} tokens (MixQ W4A8-FP4 decode)...")
        gen_times = generate(model, tokens, seq_length, batch_size, cache)
        device = next(model.parameters()).device
        memory_used = torch.cuda.max_memory_allocated(device) / (1024**3)
        memory_pct = memory_used / (torch.cuda.get_device_properties(device).total_memory / (1024**3)) * 100
        decode_tps = 1.0 / np.median(gen_times) * batch_size
        print(f" ** Speed (Decode): {decode_tps:.2f} tokens/second")
        print(f" ** Max Memory (VRAM): {memory_used:.2f} GB ({memory_pct:.2f}%)")

    printed = buf.getvalue()
    print(printed, end="")
    del tokens
    del tokenizer
    del cache
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return _parse_decode_tps(printed), _parse_vram_gb(printed), printed


def _emit_child_result(name: str, payload: dict) -> None:
    line = json.dumps({"leg": name, **payload}, ensure_ascii=False)
    print(f"RESULT_JSON:{line}", flush=True)


def _run_one_leg(args: argparse.Namespace, leg: str) -> dict:
    warm = max(args.fp8_warm_cache_rounds, 0)
    if leg == "pure_fp8_baseline":
        print("============= pure_fp8_baseline (no MixQ outliers) =============", flush=True)
        tps, vram, _log = run_pure_fp8_baseline_decode(
            model_path=args.model_path,
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            dataset_path=args.dataset_path,
            compile_layers=args.compile_layers,
            compile_mode=args.compile_mode,
            warm_cache_rounds=warm,
        )
        return {"decode_tok_s": tps, "peak_vram_gb": vram, "status": "ok"}
    if leg == "mixq_w8a8_fp8":
        print("============= mixq_w8a8_fp8 (fused + use_scaled_mm) =============", flush=True)
        tps, vram = run_fp8_fused_decode_benchmark(
            model_path=args.model_path,
            quant_path=args.mixq_fp8_quant_path,
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            dataset_path=args.dataset_path,
            use_scaled_mm=True,
            ft_mixlib_norm=False,
            no_streamlined_rmsnorm=False,
            compile_layers=args.compile_layers,
            compile_mode=args.compile_mode,
            warm_cache_rounds=warm,
        )
        return {"decode_tok_s": tps, "peak_vram_gb": vram, "status": "ok"}
    if leg == "mixq_w4a8_fp4":
        print("============= mixq_w4a8_fp4 =============", flush=True)
        tps, vram, _log = run_w4a8_fp4_decode(
            model_path=args.model_path,
            w4a8_quant_path=args.mixq_w4a8_fp4_quant_path,
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            dataset_path=args.dataset_path,
            warm_cache_rounds=warm,
        )
        return {"decode_tok_s": tps, "peak_vram_gb": vram, "status": "ok"}
    raise ValueError(f"unknown leg {leg}")


def _child_argv(args: argparse.Namespace, leg: str) -> list[str]:
    script = os.path.abspath(__file__)
    cmd = [
        sys.executable,
        script,
        "--model_path",
        args.model_path,
        "--mixq_fp8_quant_path",
        args.mixq_fp8_quant_path,
        "--mixq_w4a8_fp4_quant_path",
        args.mixq_w4a8_fp4_quant_path,
        "--batch_size",
        str(args.batch_size),
        "--seq_length",
        str(args.seq_length),
        "--dataset_path",
        args.dataset_path,
        "--compile_mode",
        args.compile_mode,
        "--fp8_warm_cache_rounds",
        str(args.fp8_warm_cache_rounds),
        "--only",
        leg,
        "--internal_child",
    ]
    if args.compile_layers:
        cmd.append("--compile_layers")
    if args.cuda_alloc_expandable:
        cmd.append("--cuda_alloc_expandable")
    return cmd


def main() -> None:
    p = argparse.ArgumentParser(description="Pure FP8 baseline vs MixQ W8A8 FP8 vs MixQ W4A8-FP4 (decode)")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--mixq_fp8_quant_path", type=str, required=True, help="MixQ FP8 产物目录（fp8_model.pt + quant_config_fp8.json）")
    p.add_argument("--mixq_w4a8_fp4_quant_path", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--seq_length", type=int, default=128)
    p.add_argument("--dataset_path", type=str, default="wikitext")
    p.add_argument("--compile_layers", action="store_true")
    p.add_argument("--compile_mode", type=str, default="max-autotune-no-cudagraphs")
    p.add_argument("--fp8_warm_cache_rounds", type=int, default=8)
    p.add_argument("--cuda_alloc_expandable", action="store_true")
    p.add_argument("--output_json", type=str, default="")
    p.add_argument(
        "--only",
        type=str,
        default="all",
        choices=("all", "pure_fp8_baseline", "mixq_w8a8_fp8", "mixq_w4a8_fp4"),
        help="all：每个分支单独子进程，避免 datasets 扩展重复注册；也可只跑其中一条。",
    )
    p.add_argument("--internal_child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.cuda_alloc_expandable:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    legs = (
        ["pure_fp8_baseline", "mixq_w8a8_fp8", "mixq_w4a8_fp4"]
        if args.only == "all"
        else [args.only]
    )

    if args.internal_child:
        leg = args.only
        try:
            payload = _run_one_leg(args, leg)
            _emit_child_result(leg, payload)
        except Exception as e:
            _emit_child_result(leg, {"decode_tok_s": None, "peak_vram_gb": None, "status": "error", "error": str(e)})
        return

    results: dict = {}
    _mixq_root = os.path.dirname(os.path.abspath(__file__))
    _env = os.environ.copy()
    if _env.get("PYTHONPATH"):
        _env["PYTHONPATH"] = _mixq_root + os.pathsep + _env["PYTHONPATH"]
    else:
        _env["PYTHONPATH"] = _mixq_root

    for leg in legs:
        print(f"\n>>> subprocess: {leg}", flush=True)
        proc = subprocess.run(
            _child_argv(args, leg),
            capture_output=True,
            text=True,
            env=_env,
            cwd=_mixq_root,
        )
        text_out = (proc.stdout or "") + (proc.stderr or "")
        print(text_out, end="" if text_out.endswith("\n") else text_out + "\n", flush=True)
        m = None
        for line in text_out.splitlines():
            if line.startswith("RESULT_JSON:"):
                m = line[len("RESULT_JSON:") :]
        if not m:
            results[leg] = {
                "decode_tok_s": None,
                "peak_vram_gb": None,
                "status": "error",
                "error": f"no RESULT_JSON in child output (exit {proc.returncode})",
            }
            continue
        try:
            row = json.loads(m)
            name = row.pop("leg", leg)
            results[name] = row
        except json.JSONDecodeError as e:
            results[leg] = {"status": "error", "error": f"bad json: {e}"}

    print("\n============= summary =============", flush=True)
    for k, v in results.items():
        if v.get("status") == "ok":
            print(f"  [{k}] decode_tok/s={v['decode_tok_s']:.2f}  peak_VRAM_GB={v['peak_vram_gb']:.2f}", flush=True)
        else:
            print(f"  [{k}] FAILED: {v.get('error', '')}", flush=True)

    out = {
        "model_path": args.model_path,
        "mixq_fp8_quant_path": args.mixq_fp8_quant_path,
        "mixq_w4a8_fp4_quant_path": args.mixq_w4a8_fp4_quant_path,
        "batch_size": args.batch_size,
        "seq_length": args.seq_length,
        "dataset_path": args.dataset_path,
        "compile_layers": args.compile_layers,
        "compile_mode": args.compile_mode,
        "results": results,
    }
    out_path = args.output_json or os.path.join(
        os.path.dirname(_mixq_root),
        "output",
        f"pure_fp8_vs_mixq_w8_w4fp4_decode_b{args.batch_size}_s{args.seq_length}.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
