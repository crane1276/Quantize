#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import gc
import inspect
import io
import json
import os
import re
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchflops import generate, prepare_data, warmup
from mixquant.Cache import MixLibCache
from mixquant.models.fp8_llama_fuser import fuse_fp8_llama_model
from mixquant.models.w4a8o16_llama_fuser import fuse_w4a8o16_llama_model
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.modules.w4a8o16_linear import W4A8O16Linear
from mixquant.utils.module import get_named_linears, set_op_by_name


def _parse_decode_tps(text: str) -> float | None:
    m = re.search(r"\*\* Speed \(Decode\):\s*([0-9.]+)\s*tokens/second", text)
    if m:
        return float(m.group(1))
    m = re.search(r"Decode tokens/s\s*\|\s*([0-9.]+)\s*", text)
    return float(m.group(1)) if m else None


def _parse_vram_gb(text: str) -> float | None:
    m = re.search(r"\*\* Max Memory \(VRAM\):\s*([0-9.]+)\s*GB", text)
    return float(m.group(1)) if m else None


@torch.no_grad()
def _apply_fp8_from_map(model: torch.nn.Module, fp_index_map: dict) -> None:
    layers = model.model.layers
    for idx, layer in enumerate(layers):
        for name, linear in get_named_linears(layer).items():
            key = f"{idx}.{name}"
            fp_idx_list = fp_index_map.get(key, [])
            fp_idx = torch.tensor(fp_idx_list, device=linear.weight.device, dtype=torch.long) if fp_idx_list else None
            set_op_by_name(layer, name, FP8Linear.from_linear(linear, fp_indices=fp_idx, use_scaled_mm=True))


@torch.no_grad()
def _compact_fp8_main_weights(model: torch.nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, FP8Linear):
            _ = m._main_weight_fp8()


@torch.no_grad()
def _compact_w4a8o16_runtime_storage(model: torch.nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, W4A8O16Linear):
            m.compact_runtime_storage()


@torch.no_grad()
def _apply_w4a8o16_from_map(model: torch.nn.Module, fp_index_map: dict) -> None:
    layers = model.model.layers
    for idx, layer in enumerate(layers):
        for name, linear in get_named_linears(layer).items():
            key = f"{idx}.{name}"
            fp_idx_list = fp_index_map.get(key, [])
            if not fp_idx_list:
                raise ValueError(f"W4A8O16 requires non-empty fp_indices for {key}")
            fp_idx = torch.tensor(fp_idx_list, device=linear.weight.device, dtype=torch.long)
            set_op_by_name(layer, name, W4A8O16Linear.from_linear(linear, fp_indices=fp_idx))


def _common_prepare_inputs(model_path: str, dataset_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if not tokenizer.pad_token_id:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.model_max_length = sys.maxsize
    text = prepare_data(dataset_path)
    tokens = tokenizer(text, truncation=False, return_tensors="pt").input_ids.to("cuda")
    return tokenizer, tokens


def run_w4a8o16(model_path: str, quant_path: str, batch_size: int, seq_length: int, dataset_path: str):
    os.environ["BATCH_SIZE"] = str(batch_size)
    os.environ["WORLD_SIZE"] = "1"
    kwargs = dict(torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="cpu", trust_remote_code=True)
    try:
        if "weights_only" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters:
            kwargs["weights_only"] = False
    except (TypeError, ValueError):
        pass
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.eval()
    with open(os.path.join(quant_path, "quant_config_w4a8o16.json"), "r", encoding="utf-8") as f:
        qcfg = json.load(f)
    _apply_w4a8o16_from_map(model, qcfg.get("fp_index_map", {}))
    sd = torch.load(os.path.join(quant_path, "w4a8o16_model.pt"), map_location="cpu", weights_only=False)
    # Backward compatibility: old checkpoints may store empty main_weight_fp8/main_weight_scale buffers.
    for k in list(sd.keys()):
        if k.endswith(".main_weight_fp8") or k.endswith(".main_weight_scale"):
            sd.pop(k, None)
    model.load_state_dict(sd, strict=False)
    del sd
    model = model.to("cuda")
    cache = MixLibCache(bit=8)
    fuse_w4a8o16_llama_model(model, cache=cache)
    _compact_w4a8o16_runtime_storage(model)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print("downloading data......")
        tokenizer, tokens = _common_prepare_inputs(model_path, dataset_path)
        print("done......")
        warmup(model)
        torch.cuda.reset_peak_memory_stats()
        gen_times = generate(model, tokens, seq_length, batch_size, cache)
        dev = next(model.parameters()).device
        memory_used = torch.cuda.max_memory_allocated(dev) / (1024**3)
        decode_tps = 1.0 / np.median(gen_times) * batch_size
        print(f" ** Speed (Decode): {decode_tps:.2f} tokens/second")
        print(f" ** Max Memory (VRAM): {memory_used:.2f} GB")
    out = buf.getvalue()
    print(out, end="")
    del model, cache, tokenizer, tokens
    gc.collect()
    torch.cuda.empty_cache()
    return _parse_decode_tps(out), _parse_vram_gb(out)


def run_w8_fp8(model_path: str, quant_path: str, batch_size: int, seq_length: int, dataset_path: str):
    os.environ["BATCH_SIZE"] = str(batch_size)
    os.environ["WORLD_SIZE"] = "1"
    kwargs = dict(torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="cpu", trust_remote_code=True)
    try:
        if "weights_only" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters:
            kwargs["weights_only"] = False
    except (TypeError, ValueError):
        pass
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.eval()
    with open(os.path.join(quant_path, "quant_config_fp8.json"), "r", encoding="utf-8") as f:
        qcfg = json.load(f)
    _apply_fp8_from_map(model, qcfg.get("fp_index_map", {}))
    sd = torch.load(os.path.join(quant_path, "fp8_model.pt"), map_location="cpu", weights_only=False)
    for k in list(sd.keys()):
        if k.endswith(".weight_main_cache"):
            sd.pop(k, None)
    model.load_state_dict(sd, strict=False)
    del sd
    model = model.to("cuda")
    cache = MixLibCache(bit=8)
    fuse_fp8_llama_model(model, cache=cache, streamlined_rmsnorm=True, ft_mixlib_norm=False)
    _compact_fp8_main_weights(model)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print("downloading data......")
        tokenizer, tokens = _common_prepare_inputs(model_path, dataset_path)
        print("done......")
        warmup(model)
        torch.cuda.reset_peak_memory_stats()
        gen_times = generate(model, tokens, seq_length, batch_size, cache)
        dev = next(model.parameters()).device
        memory_used = torch.cuda.max_memory_allocated(dev) / (1024**3)
        decode_tps = 1.0 / np.median(gen_times) * batch_size
        print(f" ** Speed (Decode): {decode_tps:.2f} tokens/second")
        print(f" ** Max Memory (VRAM): {memory_used:.2f} GB")
    out = buf.getvalue()
    print(out, end="")
    del model, cache, tokenizer, tokens
    gc.collect()
    torch.cuda.empty_cache()
    return _parse_decode_tps(out), _parse_vram_gb(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--w4a8o16_quant_path", type=str, required=True)
    p.add_argument("--w8_fp8_quant_path", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--seq_length", type=int, default=128)
    p.add_argument("--dataset_path", type=str, default="wikitext")
    args = p.parse_args()

    print("============= W4A8O16 =============")
    t4, v4 = run_w4a8o16(args.model_path, args.w4a8o16_quant_path, args.batch_size, args.seq_length, args.dataset_path)
    print("\n============= W8A8 FP8 fused =============")
    t8, v8 = run_w8_fp8(args.model_path, args.w8_fp8_quant_path, args.batch_size, args.seq_length, args.dataset_path)
    print("\n============= 汇总 =============")
    print(f"  [W4A8O16] decode_tok/s={t4:.2f}  peak_VRAM_GB={v4:.2f}")
    print(f"  [W8_fp8] decode_tok/s={t8:.2f}  peak_VRAM_GB={v8:.2f}")
    if t8 and t8 > 0:
        print(f"  [比值] W4A8O16/W8_fp8 = {t4 / t8:.4f}x")
    print(f"  [差值] W4A8O16 - W8_fp8 峰值显存 = {v4 - v8:+.2f} GB")


if __name__ == "__main__":
    main()

