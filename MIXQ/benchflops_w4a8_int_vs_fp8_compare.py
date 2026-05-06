#!/usr/bin/env python3
"""
同一次运行内对比两条路线（decode 口径与 benchflops.generate 一致）：

1) W4A8 INT（mixquant）
   - 量化：basic_quant_mix.py --w_bit 4（通常需 --act_scales）
   - 本脚本对 INT 侧调用 benchflops.py --model_type mix --bit 4

2) FLOAT 路线（MIXQ FP8 fused：离线 fp8_model.pt + quant_config_fp8.json）
   - 量化：basic_quant_fp8.py（权重为 FP8 e4m3 主通道 + 可选 FP16 离群）
   - 与 INT4 权宽不同；仓库内无独立「W4 float 权重」产物，此处 FLOAT 即该 FP8 fused 栈。

INT 子进程传给 benchflops 的 ``--model_path`` 与 ``--quant_file`` 与本脚本的 ``--model_path``、``--int_quant_file`` 一致。
请勿把 HF 基座与量化目录混用导致 quant_config 与权重来自不同目录（易 OOM 或错栈）。

用法示例（建议在 conda 环境 mixq-sandbox 下执行）：
  conda activate mixq-sandbox
  export PYTHONPATH=/path/to/MIXQ
  python benchflops_w4a8_int_vs_fp8_compare.py \\
    --model_path <HF> --int_quant_file <w4_mix_quant_dir> --fp8_quant_path <fp8_dir> \\
    --batch_size 128 --seq_length 128 [--use_scaled_mm]

W8A8 INT 与 FP8 对齐（``--int_bit 8``，量化目录须为 ``w_bit=8`` 的 MIX 产物）：
  python benchflops_w4a8_int_vs_fp8_compare.py \\
    --model_path <HF基座> --int_quant_file <quant8_mix_dir> --fp8_quant_path <fp8_dir> \\
    --int_bit 8 --batch_size 128 --seq_length 128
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
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchflops import generate, prepare_data, warmup
from mixquant.Cache import MixLibCache
from mixquant import AutoForCausalLM as MixAutoForCausalLM
from mixquant.models.fp8_llama_fuser import fuse_fp8_llama_model
from mixquant.modules.fp8_fused_norm import apply_torch_compile_fp8_blocks
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.modules.linear import MixLinear_GEMM
from mixquant.utils.module import get_named_linears, set_op_by_name


class _NoopCache:
    def __init__(self):
        self.is_prefill = False


def _mixq_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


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


def _parse_kernel_contract(text: str, route: str) -> dict[str, int] | None:
    m = re.search(
        rf"\*\* Kernel Contract Stats\[{re.escape(route)}\]:\s*layers=(\d+),\s*main_calls=(\d+),\s*outlier_calls=(\d+),\s*fallback_calls=(\d+)",
        text,
    )
    if not m:
        return None
    return {
        "layers": int(m.group(1)),
        "main_calls": int(m.group(2)),
        "outlier_calls": int(m.group(3)),
        "fallback_calls": int(m.group(4)),
    }


# ----- FP8 离线产物加载辅助（仅本脚本使用） -----


def report_fp8_path_stats(model: torch.nn.Module) -> None:
    scaled_total = 0
    mixlib_total = 0
    fallback_total = 0
    layer_count = 0
    for m in model.modules():
        if isinstance(m, FP8Linear):
            layer_count += 1
            scaled_total += int(m.scaled_mm_hits.item())
            if hasattr(m, "mixlib_fp8_gemm_hits"):
                mixlib_total += int(m.mixlib_fp8_gemm_hits.item())
            fallback_total += int(m.fallback_hits.item())
    total = scaled_total + fallback_total
    ratio = (100.0 * fallback_total / total) if total > 0 else 0.0
    print(
        f" ** FP8 Path Stats: layers={layer_count}, mixlib_fp8_path_hits={scaled_total}, "
        f"mixlib_fp8_gemm_hits={mixlib_total}, fallback_hits={fallback_total}, "
        f"fallback_ratio={ratio:.4f}%"
    )


def report_kernel_contract_stats(model: torch.nn.Module, route: str) -> None:
    main_calls = 0
    outlier_calls = 0
    fallback_calls = 0
    layers = 0
    for m in model.modules():
        if isinstance(m, (MixLinear_GEMM, FP8Linear)):
            layers += 1
            if hasattr(m, "kernel_contract_stats"):
                s = m.kernel_contract_stats()
                main_calls += int(s.get("main_calls", 0))
                outlier_calls += int(s.get("outlier_calls", 0))
                fallback_calls += int(s.get("fallback_calls", 0))
    print(
        f" ** Kernel Contract Stats[{route}]: layers={layers}, "
        f"main_calls={main_calls}, outlier_calls={outlier_calls}, fallback_calls={fallback_calls}"
    )


@torch.no_grad()
def compact_fp8_main_weights(model: torch.nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, FP8Linear):
            _ = m._main_weight_fp8()


@torch.no_grad()
def apply_fp8_from_map(
    model: torch.nn.Module,
    fp_index_map: dict,
    use_scaled_mm: bool = False,
) -> None:
    layers = model.model.layers if hasattr(model.model, "layers") else None
    if layers is None:
        raise ValueError("Only decoder-style models with model.layers are supported.")
    for idx, layer in enumerate(layers):
        named = get_named_linears(layer)
        for name, linear in named.items():
            key = f"{idx}.{name}"
            fp_idx_list = fp_index_map.get(key, [])
            fp_idx = torch.tensor(fp_idx_list, device=linear.weight.device, dtype=torch.long) if fp_idx_list else None
            set_op_by_name(
                layer,
                name,
                FP8Linear.from_linear(
                    linear,
                    fp_indices=fp_idx,
                    use_scaled_mm=use_scaled_mm,
                ),
            )


class NativeFP8Linear(torch.nn.Module):
    """FP8 baseline path without mixlib/fuser.

    Main channels use torch._scaled_mm when available; outlier channels stay in fp16.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fp_features_num = 0
        self.register_buffer("weight_fp8", torch.empty(0, dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("int_indices", torch.arange(in_features, dtype=torch.long))
        self.register_buffer("fp_indices", torch.tensor([], dtype=torch.long))
        self.register_buffer("fp_weight", torch.empty(0, dtype=torch.float16))
        self.register_buffer("scaled_mm_hits", torch.zeros(1, dtype=torch.long))
        self.register_buffer("fallback_hits", torch.zeros(1, dtype=torch.long))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: torch.nn.Linear, fp_indices: torch.Tensor | None = None):
        mod = cls(linear.in_features, linear.out_features, linear.bias is not None).to(linear.weight.device)
        full_idx = torch.arange(linear.in_features, device=linear.weight.device)
        if fp_indices is None:
            fp_indices = torch.tensor([], device=linear.weight.device, dtype=full_idx.dtype)
        else:
            fp_indices = fp_indices.to(device=linear.weight.device, dtype=full_idx.dtype)
        int_indices = full_idx[~torch.isin(full_idx, fp_indices)]
        mod.int_indices = int_indices
        mod.fp_indices = fp_indices
        mod.fp_features_num = int(fp_indices.numel())
        if mod.fp_features_num > 0:
            mod.fp_weight = linear.weight.data[:, fp_indices].to(torch.float16).contiguous()
        w_main = linear.weight.data[:, int_indices].float().contiguous()
        max_abs = torch.max(torch.abs(w_main)).clamp_min(1e-8)
        scale = max_abs / 448.0
        mod.weight_fp8 = (w_main / scale).to(torch.float8_e4m3fn).contiguous()
        mod.weight_scale.copy_(scale.reshape(1).float())
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.data.to(torch.float16))
        return mod

    @classmethod
    def from_fp8linear(cls, src: FP8Linear):
        mod = cls(src.in_features, src.out_features, src.bias is not None).to(src.weight_scale.device)
        mod.weight_scale.copy_(src.weight_scale.detach().to(torch.float32))
        if src.weight_fp8_main.numel() > 0:
            mod.int_indices = src.int_indices.detach()
            mod.fp_indices = src.fp_indices.detach()
            mod.fp_features_num = int(src.fp_features_num)
            mod.weight_fp8 = src.weight_fp8_main.detach()
            if mod.fp_features_num > 0:
                mod.fp_weight = src.fp_weight.detach()
        else:
            mod.weight_fp8 = src.weight_fp8.detach()
            mod.int_indices = torch.arange(src.in_features, device=mod.weight_fp8.device, dtype=torch.long)
            mod.fp_indices = torch.tensor([], device=mod.weight_fp8.device, dtype=torch.long)
            mod.fp_features_num = 0
        if src.bias is not None:
            mod.bias.copy_(src.bias.detach().to(torch.float16))
        return mod

    def _main_inputs(self, x2: torch.Tensor) -> torch.Tensor:
        if self.fp_features_num <= 0:
            return x2
        return torch.index_select(x2, dim=1, index=self.int_indices)

    def _fp_inputs(self, x2: torch.Tensor) -> torch.Tensor | None:
        if self.fp_features_num <= 0:
            return None
        return torch.index_select(x2, dim=1, index=self.fp_indices)

    def _native_fp8_main_gemm(self, x_main: torch.Tensor) -> torch.Tensor:
        x_scale = (torch.max(torch.abs(x_main)).float().clamp_min(1e-8) / 448.0).reshape(1)
        x_fp8 = (x_main / x_scale).to(torch.float8_e4m3fn)
        try:
            out = torch._scaled_mm(
                x_fp8,
                self.weight_fp8.t(),
                scale_a=x_scale,
                scale_b=self.weight_scale.reshape(1),
                out_dtype=torch.float16,
            )
            self.scaled_mm_hits.add_(1)
            if isinstance(out, tuple):
                return out[0]
            return out
        except Exception:
            self.fallback_hits.add_(1)
            w = (self.weight_fp8.float() * self.weight_scale).to(torch.float16)
            return F.linear(x_main, w.to(x_main.dtype), None)

    def forward(self, x: torch.Tensor):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]) if x.dim() > 2 else x
        x_main = self._main_inputs(x2)
        out2 = self._native_fp8_main_gemm(x_main)
        if self.fp_features_num > 0:
            x_fp = self._fp_inputs(x2)
            out2 = torch.addmm(out2, x_fp, self.fp_weight.t().contiguous().to(x_fp.dtype), beta=1.0, alpha=1.0)
        if self.bias is not None:
            out2 = out2 + self.bias
        return out2.reshape(*shape[:-1], self.out_features) if x.dim() > 2 else out2


@torch.no_grad()
def apply_native_fp8_from_map(model: torch.nn.Module, fp_index_map: dict | None = None) -> None:
    layers = model.model.layers if hasattr(model.model, "layers") else None
    if layers is None:
        raise ValueError("Only decoder-style models with model.layers are supported.")
    _ = fp_index_map
    for idx, layer in enumerate(layers):
        named = get_named_linears(layer)
        for name, linear in named.items():
            set_op_by_name(layer, name, NativeFP8Linear.from_linear(linear, fp_indices=None))


def report_native_fp8_stats(model: torch.nn.Module) -> None:
    mm_hits = 0
    fb_hits = 0
    layers = 0
    for m in model.modules():
        if isinstance(m, NativeFP8Linear):
            layers += 1
            mm_hits += int(m.scaled_mm_hits.item())
            fb_hits += int(m.fallback_hits.item())
    total = mm_hits + fb_hits
    ratio = (100.0 * fb_hits / total) if total > 0 else 0.0
    print(
        f" ** Native FP8 Path Stats: layers={layers}, scaled_mm_hits={mm_hits}, "
        f"fallback_hits={fb_hits}, fallback_ratio={ratio:.4f}%"
    )


@torch.no_grad()
def convert_fp8_modules_to_native(model: torch.nn.Module) -> None:
    layers = model.model.layers if hasattr(model.model, "layers") else None
    if layers is None:
        raise ValueError("Only decoder-style models with model.layers are supported.")
    for layer in layers:
        named = dict(layer.named_modules())
        for name, module in named.items():
            if isinstance(module, FP8Linear):
                set_op_by_name(layer, name, NativeFP8Linear.from_fp8linear(module))


def run_native_fp8_decode_benchmark(
    *,
    model_path: str,
    quant_path: str,
    batch_size: int,
    seq_length: int,
    dataset_path: str,
) -> tuple[float | None, float | None, dict[str, int] | None]:
    os.environ["BATCH_SIZE"] = str(batch_size)
    os.environ["WORLD_SIZE"] = "1"

    # Unified loading path first, then swap FP8Linear -> NativeFP8Linear.
    mix_model = MixAutoForCausalLM.from_quantized(
        quant_path,
        trust_remote_code=True,
        fuse_layers=False,
        batch_size=batch_size,
        safetensors=False,
        mix=True,
        cache=MixLibCache(bit=8),
    )
    model = mix_model.model
    convert_fp8_modules_to_native(model)
    if next(model.parameters()).device.type != "cuda":
        model = model.to("cuda")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(quant_path if os.path.isdir(quant_path) else model_path, trust_remote_code=True)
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
        torch.cuda.reset_peak_memory_stats()
        print(f" -- Generating {seq_length} tokens (native fp8 baseline)...")
        gen_times = generate(model, tokens, seq_length, batch_size, _NoopCache())
        device = next(model.parameters()).device
        memory_used = torch.cuda.max_memory_allocated(device) / (1024**3)
        memory_pct = memory_used / (torch.cuda.get_device_properties(device).total_memory / (1024**3)) * 100
        decode_tps = 1.0 / np.median(gen_times) * batch_size
        print(f" ** Speed (Decode): {decode_tps:.2f} tokens/second")
        print(f" ** Max Memory (VRAM): {memory_used:.2f} GB ({memory_pct:.2f}%)")
        report_kernel_contract_stats(model, "FP8_NATIVE")
        report_native_fp8_stats(model)

    printed = buf.getvalue()
    print(printed, end="")
    del tokens
    del tokenizer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _parse_decode_tps(printed), _parse_vram_gb(printed), _parse_kernel_contract(printed, "FP8_NATIVE")


def run_fp8_fused_decode_benchmark(
    *,
    model_path: str,
    quant_path: str,
    batch_size: int,
    seq_length: int,
    dataset_path: str,
    use_scaled_mm: bool,
    ft_mixlib_norm: bool,
    no_streamlined_rmsnorm: bool,
    compile_layers: bool,
    compile_mode: str,
    warm_cache_rounds: int,
) -> tuple[float | None, float | None, dict[str, int] | None]:
    os.environ["BATCH_SIZE"] = str(batch_size)
    os.environ["WORLD_SIZE"] = "1"

    prof = os.getenv("MIXLIB_FP8_PROFILE", "")
    if prof and prof != "0":
        try:
            import mixlib as _mixlib_prof

            _mixlib_prof.fp8_gemm_profile_reset()
        except Exception:
            pass

    # Unified path: FP8 now goes through the same from_quantized entrypoint as INT.
    # Keep use_scaled_mm runtime override for A/B by patching quant config before load.
    qcfg_path = os.path.join(quant_path, "quant_config.json")
    if not os.path.isfile(qcfg_path):
        qcfg_path = os.path.join(quant_path, "quant_config_fp8.json")
    with open(qcfg_path, "r", encoding="utf-8") as f:
        qcfg = json.load(f)
    qcfg["use_scaled_mm"] = bool(use_scaled_mm)
    with open(os.path.join(quant_path, "quant_config.json"), "w", encoding="utf-8") as f:
        json.dump(qcfg, f, indent=2)

    cache = MixLibCache(bit=8)
    mix_model = MixAutoForCausalLM.from_quantized(
        quant_path,
        trust_remote_code=True,
        fuse_layers=True,
        batch_size=batch_size,
        safetensors=False,
        mix=True,
        cache=cache,
    )
    model = mix_model.model
    model.eval()
    if compile_layers:
        print(f" -- torch.compile layers (mode={compile_mode})...")
        apply_torch_compile_fp8_blocks(model, mode=compile_mode)

    tokenizer = AutoTokenizer.from_pretrained(quant_path if os.path.isdir(quant_path) else model_path, trust_remote_code=True)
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
            print(f" -- Warming FP8 main GEMM cache ({warm_cache_rounds} rounds)...")
            with torch.inference_mode():
                cache.is_prefill = False
                for i in range(warm_cache_rounds):
                    batch_start = i * batch_size
                    inputs = torch.as_tensor(
                        tokens[:, batch_start : batch_start + batch_size],
                        device=next(model.parameters()).device,
                    ).reshape((batch_size, 1))
                    _ = model(inputs, use_cache=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        print(f" -- Generating {seq_length} tokens (same loop as benchflops INT mix)...")
        gen_times = generate(model, tokens, seq_length, batch_size, cache)
        device = next(model.parameters()).device
        memory_used = torch.cuda.max_memory_allocated(device) / (1024**3)
        memory_pct = memory_used / (torch.cuda.get_device_properties(device).total_memory / (1024**3)) * 100
        decode_tps = 1.0 / np.median(gen_times) * batch_size
        print(f" ** Speed (Decode): {decode_tps:.2f} tokens/second")
        print(f" ** Max Memory (VRAM): {memory_used:.2f} GB ({memory_pct:.2f}%)")
        report_fp8_path_stats(model)
        report_kernel_contract_stats(model, "FP8")
        prof = os.getenv("MIXLIB_FP8_PROFILE", "")
        if prof and prof != "0":
            try:
                import mixlib as _mixlib_prof

                snap = _mixlib_prof.fp8_gemm_profile_snapshot().cpu().double()
                mc, oc, mm, om = [float(snap[i].item()) for i in range(4)]
                tot = mm + om
                print(
                    " ** MIXLIB FP8 GEMM Profile: "
                    f"main_calls={int(mc)}, outlier_calls={int(oc)}, "
                    f"main_ms={mm:.2f}, outlier_ms={om:.2f}, "
                    f"outlier_pct={(100.0 * om / tot) if tot > 0 else 0.0:.2f}%"
                )
            except Exception as e:
                print(f" ** MIXLIB FP8 GEMM Profile: (unavailable) {e}")
        norm_calls = int(getattr(cache, "ft_fp8_norm_calls", 0))
        extract_hits = int(getattr(cache, "ft_fp8_extract_hits", 0))
        fallback_hits = int(getattr(cache, "ft_fp8_fallback_hits", 0))
        extract_errs = int(getattr(cache, "ft_fp8_extract_errors", 0))
        if norm_calls > 0 or extract_hits > 0 or fallback_hits > 0 or extract_errs > 0:
            ratio = (100.0 * extract_hits / norm_calls) if norm_calls > 0 else 0.0
            print(
                " ** FT FP8 Norm Stats: "
                f"norm_calls={norm_calls}, extract_hits={extract_hits}, "
                f"fallback_hits={fallback_hits}, extract_errors={extract_errs}, "
                f"extract_ratio={ratio:.2f}%"
            )

    printed = buf.getvalue()
    print(printed, end="")
    # Keep this script stable for iterative A/B runs.
    del tokens
    del tokenizer
    del cache
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _parse_decode_tps(printed), _parse_vram_gb(printed), _parse_kernel_contract(printed, "FP8")


def run_int_decode_benchmark(
    *,
    model_path: str,
    quant_path: str,
    bit: int,
    batch_size: int,
    seq_length: int,
    dataset_path: str,
    safetensors: bool,
) -> tuple[float | None, float | None, dict[str, int] | None]:
    os.environ["BATCH_SIZE"] = str(batch_size)
    os.environ["WORLD_SIZE"] = "1"
    cache = MixLibCache(bit=bit)
    mix_model = MixAutoForCausalLM.from_quantized(
        model_path,
        quant_filename=quant_path,
        trust_remote_code=True,
        fuse_layers=True,
        max_new_tokens=seq_length,
        batch_size=batch_size,
        safetensors=safetensors,
        mix=True,
        cache=cache,
    )
    model = mix_model.model
    model.eval()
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
        print(" -- Warming up...")
        warmup(model)
        torch.cuda.reset_peak_memory_stats()
        print(f" -- Generating {seq_length} tokens,  in context...")
        gen_times = generate(model, tokens, seq_length, batch_size, cache)
        device = next(model.parameters()).device
        memory_used = torch.cuda.max_memory_allocated(device) / (1024**3)
        memory_pct = memory_used / (torch.cuda.get_device_properties(device).total_memory / (1024**3)) * 100
        decode_tps = 1.0 / np.median(gen_times) * batch_size
        print(f" ** Speed (Decode): {decode_tps:.2f} tokens/second")
        print(f" ** Max Memory (VRAM): {memory_used:.2f} GB ({memory_pct:.2f}%)")
        report_kernel_contract_stats(model, "INT")

    printed = buf.getvalue()
    print(printed, end="")
    del tokens
    del tokenizer
    del cache
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _parse_decode_tps(printed), _parse_vram_gb(printed), _parse_kernel_contract(printed, "INT")


def main() -> None:
    p = argparse.ArgumentParser(description="W4/W8 INT mix vs MIXQ FP8 fused 同口径 decode 对比")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument(
        "--int_bit",
        type=int,
        default=4,
        choices=(4, 8),
        help="INT 侧 benchflops.py --bit，须与 MIX 量化产物的 w_bit 一致（W8A8 对齐用 8）",
    )
    p.add_argument(
        "--int_quant_file",
        type=str,
        required=True,
        help="MIX 量化输出目录（benchflops.py --quant_file），w_bit 与 --int_bit 一致",
    )
    p.add_argument("--fp8_quant_path", type=str, required=True, help="FP8 产物目录")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--seq_length", type=int, default=128)
    p.add_argument("--dataset_path", type=str, default="wikitext")
    p.add_argument("--safetensors", action="store_true")
    p.add_argument("--use_scaled_mm", action="store_true")
    p.add_argument("--ft_mixlib_norm", action="store_true")
    p.add_argument("--no_streamlined_rmsnorm", action="store_true")
    p.add_argument("--compile_layers", action="store_true")
    p.add_argument("--compile_mode", type=str, default="reduce-overhead")
    p.add_argument(
        "--fp8_warm_cache_rounds",
        type=int,
        default=8,
        help="FP8 计时前先跑若干个单 token 回合，预热主 GEMM 的 desc/algo cache。",
    )
    p.add_argument("--int_only", action="store_true")
    p.add_argument("--fp8_only", action="store_true")
    p.add_argument("--run_native_fp8", action="store_true", help="额外运行不含 mixlib/fuser 的 Native FP8 基线")
    p.add_argument(
        "--cuda_alloc_expandable",
        action="store_true",
        help="设置 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True，降低长流程显存碎片影响。",
    )

    args = p.parse_args()
    if args.int_only and args.fp8_only:
        p.error("不能同时指定 --int_only 与 --fp8_only")

    if args.cuda_alloc_expandable:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    results: dict[str, tuple[float | None, float | None, int, dict[str, int] | None]] = {}

    int_result_key = f"INT_W{args.int_bit}A8_mix"

    if not args.fp8_only:
        print(f"============= W{args.int_bit}A8 INT (mix, unified runner) =============")
        try:
            tps, vram, kstats = run_int_decode_benchmark(
                model_path=args.model_path,
                quant_path=args.int_quant_file,
                bit=args.int_bit,
                batch_size=args.batch_size,
                seq_length=args.seq_length,
                dataset_path=args.dataset_path,
                safetensors=args.safetensors,
            )
            results[int_result_key] = (tps, vram, 0, kstats)
        except Exception as e:
            print(f"[compare] INT 路径异常: {e}", file=sys.stderr)
            results[int_result_key] = (None, None, 1, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not args.int_only:
        print("============= FLOAT / FP8 fused (MIXQ offline artifacts) =============")
        try:
            tps, vram, kstats = run_fp8_fused_decode_benchmark(
                model_path=args.model_path,
                quant_path=args.fp8_quant_path,
                batch_size=args.batch_size,
                seq_length=args.seq_length,
                dataset_path=args.dataset_path,
                use_scaled_mm=args.use_scaled_mm,
                ft_mixlib_norm=args.ft_mixlib_norm,
                no_streamlined_rmsnorm=args.no_streamlined_rmsnorm,
                compile_layers=args.compile_layers,
                compile_mode=args.compile_mode,
                warm_cache_rounds=max(args.fp8_warm_cache_rounds, 0),
            )
            results["FP8_fused"] = (tps, vram, 0, kstats)
        except Exception as e:
            print(f"[compare] FP8 路径异常: {e}", file=sys.stderr)
            results["FP8_fused"] = (None, None, 1, None)

    if args.run_native_fp8 and not args.int_only:
        print("============= Native FP8 baseline (no mixlib/fuser) =============")
        try:
            tps, vram, kstats = run_native_fp8_decode_benchmark(
                model_path=args.model_path,
                quant_path=args.fp8_quant_path,
                batch_size=args.batch_size,
                seq_length=args.seq_length,
                dataset_path=args.dataset_path,
            )
            results["FP8_native"] = (tps, vram, 0, kstats)
        except Exception as e:
            print(f"[compare] Native FP8 路径异常: {e}", file=sys.stderr)
            results["FP8_native"] = (None, None, 1, None)

    print("\n============= 汇总 =============")
    print(
        f"model_path={args.model_path}\n"
        f"batch_size={args.batch_size} seq_length={args.seq_length} dataset={args.dataset_path}\n"
        f"INT: W{args.int_bit}A8 (--bit {args.int_bit}); FLOAT: MIXQ FP8 fused（见脚本顶部说明）"
    )
    for name, (tps, vram, rc, kstats) in results.items():
        tps_s = f"{tps:.2f}" if tps is not None else "N/A"
        vram_s = f"{vram:.2f}" if vram is not None else "N/A"
        print(f"  [{name}] decode_tok/s={tps_s}  peak_VRAM_GB={vram_s}  exit={rc}")
        if kstats is not None:
            print(
                f"    kernel_contract: layers={kstats['layers']} "
                f"main_calls={kstats['main_calls']} outlier_calls={kstats['outlier_calls']} "
                f"fallback_calls={kstats['fallback_calls']}"
            )

    if int_result_key in results and "FP8_fused" in results:
        ti, vi, rci, _ = results[int_result_key]
        tf, vf, rcf, _ = results["FP8_fused"]
        if ti and tf and ti > 0 and rci == 0 and rcf == 0:
            print(f"  [比值] FP8/INT decode 吞吐 = {tf / ti:.4f}x")
        if vi is not None and vf is not None and rci == 0 and rcf == 0:
            print(f"  [差值] FP8 - INT 峰值显存 = {vf - vi:+.2f} GB")


if __name__ == "__main__":
    main()
