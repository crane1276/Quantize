import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import StaticCache

from mixquant.quantize.fp8_quant import quantize_model_fp8

os.environ["WORLD_SIZE"] = "1"


def warmup(model):
    x = torch.randn((4096, 4096), device=next(model.parameters()).device, dtype=torch.float16)
    torch.mm(x, x)


def _pack_past_kv_fp8(past_key_values):
    packed = []
    for layer in past_key_values:
        if len(layer) < 2:
            packed.append(layer)
            continue
        k, v = layer[0], layer[1]
        k_scale = k.abs().max().clamp_min(1e-8) / 448.0
        v_scale = v.abs().max().clamp_min(1e-8) / 448.0
        packed.append((k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn), k_scale.float(), v_scale.float()))
    return packed


def _unpack_past_kv_fp8(packed):
    unpacked = []
    for layer in packed:
        if len(layer) != 4:
            unpacked.append(layer)
            continue
        k_q, v_q, k_scale, v_scale = layer
        k = (k_q.float() * k_scale).to(torch.float16)
        v = (v_q.float() * v_scale).to(torch.float16)
        unpacked.append((k, v))
    return tuple(unpacked)


def _convert_past_kv_dtype(past_key_values, kv_dtype: str):
    if past_key_values is None:
        return None
    if kv_dtype == "fp8":
        return _pack_past_kv_fp8(past_key_values)
    # Structural memory optimization:
    # - fp16: keep original cache object/tuple, avoid per-step deep copy.
    # - bf16: one-time cast for storage if user asks.
    if kv_dtype == "bf16":
        return tuple((k.to(torch.bfloat16), v.to(torch.bfloat16)) for (k, v) in past_key_values)
    return past_key_values


def _prepare_model_past_kv(past_key_values, kv_dtype: str):
    if past_key_values is None:
        return None
    if kv_dtype == "fp8":
        return _unpack_past_kv_fp8(past_key_values)
    if kv_dtype == "bf16":
        return tuple((k.to(torch.float16), v.to(torch.float16)) for (k, v) in past_key_values)
    return past_key_values


def max_static_cache_len(prefill_chunk: int, seq_length: int, token_len: int) -> int:
    """Match run_round prefill_tokens + n_generate + slack."""
    prefill_tokens = min(prefill_chunk, token_len - seq_length - 1)
    return prefill_tokens + seq_length + 2


def static_kv_bytes(config, batch_size: int, max_cache_len: int, element_nbytes: int) -> int:
    """Llama-style cache: [batch, num_kv_heads, seq, head_dim] per layer, K+V."""
    head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
    n_kv = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    n_layers = config.num_hidden_layers
    per_layer = batch_size * n_kv * max_cache_len * head_dim * element_nbytes * 2
    return n_layers * per_layer


def print_vram_breakdown(model, batch_size: int, prefill_chunk: int, seq_length: int, kv_dtype: str):
    """
    Explain where VRAM goes. Under Transformers SDPA, K/V must match Q dtype (fp16 here),
    so fp16/bf16 StaticCache dominates at large batch — halving batch roughly halves KV peak.
    """
    token_len = seq_length + prefill_chunk + 4
    mcl = max_static_cache_len(prefill_chunk, seq_length, token_len)
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
    n_kv = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads

    if kv_dtype in ("fp16", "bf16"):
        kv_theo = static_kv_bytes(cfg, batch_size, mcl, 2) / (1024**3)
        kv_line = (
            f" ** VRAM 分解提示: Static KV(fp16/bf16) 理论值≈{kv_theo:.2f} GB "
            f"(batch={batch_size}, max_cache_len={mcl}, kv_heads={n_kv}, head_dim={head_dim})"
        )
    else:
        kv_theo = static_kv_bytes(cfg, batch_size, mcl, 2) / (1024**3)
        kv_line = (
            f" ** VRAM 分解提示: 当前 kv_dtype=fp8 走打包路径，注意力仍按 fp16 K/V 计算；"
            f"若改用 fp16 StaticCache，同口径 KV 理论值≈{kv_theo:.2f} GB"
        )

    allocated = torch.cuda.memory_allocated(next(model.parameters()).device) / (1024**3)

    print(kv_line)
    print(
        f" ** 说明: Transformers SDPA 要求 Q/K/V 同 dtype，无法用「FP8 KV 常驻 + 原 SDPA」直接省一半 KV；"
        f"要明显降峰值请优先减小 --batch_size（KV 近似线性随 batch 增长），或重量化减小 --fp_features。"
    )
    print(f" ** 当前 CUDA memory_allocated（非峰值）≈{allocated:.2f} GB")


def _build_tokens(tokenizer, seq_need: int, batch_size: int, device: str):
    text = "hello world " * 300000
    ids = tokenizer(text, truncation=False, return_tensors="pt").input_ids.to(device)
    if ids.shape[1] < seq_need:
        repeat = (seq_need // ids.shape[1]) + 1
        ids = ids.repeat(1, repeat)
    ids = ids[:, :seq_need]
    ids = ids.repeat(batch_size, 1)
    return ids


def run_round(model, tokens, n_generate, batch_size, prefill_chunk, kv_dtype):
    decode_times = []
    prefill_time = 0.0
    past_key_values = None
    torch.cuda.reset_peak_memory_stats()

    prefill_tokens = min(prefill_chunk, tokens.shape[1] - n_generate - 1)
    prefill_inputs = tokens[:, :prefill_tokens]
    static_cache = None
    if kv_dtype in ("fp16", "bf16"):
        cache_dtype = torch.float16 if kv_dtype == "fp16" else torch.bfloat16
        static_cache = StaticCache(
            config=model.config,
            batch_size=batch_size,
            max_cache_len=prefill_tokens + n_generate + 2,
            device=next(model.parameters()).device,
            dtype=cache_dtype,
        )
    prefill_cache_position = torch.arange(prefill_tokens, device=next(model.parameters()).device)
    st = time.time()
    with torch.inference_mode():
        out = model(
            prefill_inputs,
            use_cache=True,
            past_key_values=static_cache,
            cache_position=prefill_cache_position if static_cache is not None else None,
        )
    torch.cuda.synchronize()
    prefill_time = time.time() - st
    if static_cache is None:
        past_key_values = _convert_past_kv_dtype(out.past_key_values, kv_dtype)
    else:
        past_key_values = static_cache

    cache_positions = torch.arange(prefill_tokens, prefill_tokens + n_generate, device=next(model.parameters()).device)
    with torch.inference_mode():
        for i in range(n_generate):
            pos = prefill_tokens + i
            inputs = tokens[:, pos : pos + 1]
            model_past = _prepare_model_past_kv(past_key_values, kv_dtype)
            step_cache_position = cache_positions[i : i + 1]
            torch.cuda.synchronize()
            st = time.time()
            out = model(
                inputs,
                use_cache=True,
                past_key_values=model_past,
                cache_position=step_cache_position if static_cache is not None else None,
            )
            torch.cuda.synchronize()
            decode_times.append(time.time() - st)
            if static_cache is None:
                past_key_values = _convert_past_kv_dtype(out.past_key_values, kv_dtype)
            else:
                past_key_values = static_cache
    return prefill_time, decode_times, torch.cuda.max_memory_allocated(next(model.parameters()).device)


def main(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="cuda"
    )
    model.eval()
    include = [x.strip() for x in args.include.split(",") if x.strip()]
    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]
    quantize_model_fp8(
        model,
        act_scales_path=args.act_scales,
        fp_features=args.fp_features,
        include_names=include,
        exclude_names=exclude,
        use_scaled_mm=args.use_scaled_mm,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if not tokenizer.pad_token_id:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokens = _build_tokens(tokenizer, args.seq_length + args.prefill_chunk + 4, args.batch_size, "cuda")
    # Drop temporary allocations from quantization/prep to reduce OOM risk near memory limit.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    warmup(model)
    prefill_s, decode_times, peak_mem = run_round(
        model=model,
        tokens=tokens,
        n_generate=args.seq_length,
        batch_size=args.batch_size,
        prefill_chunk=args.prefill_chunk,
        kv_dtype=args.kv_dtype,
    )
    speed = 1.0 / np.median(decode_times) * args.batch_size
    prefill_speed = (args.seq_length * args.batch_size) / max(prefill_s, 1e-8)
    device = next(model.parameters()).device
    mem = peak_mem / (1024 ** 3)
    mem_pct = mem / (torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)) * 100
    print(f" ** Speed (Prefill): {prefill_speed:.2f} tokens/second")
    print(f" ** Speed (Decode): {speed:.2f} tokens/second")
    print(f" ** Max Memory (VRAM): {mem:.2f} GB ({mem_pct:.2f}%)")
    print_vram_breakdown(model, args.batch_size, args.prefill_chunk, args.seq_length, args.kv_dtype)
    df = pd.DataFrame(
        [{
            "Batch Size": args.batch_size,
            "Decode Length": args.seq_length,
            "KV DType": args.kv_dtype,
            "Prefill tokens/s": prefill_speed,
            "Decode tokens/s": speed,
            "Memory (VRAM)": f"{mem:.2f} GB ({mem_pct:.2f}%)",
            "latency": float(np.median(decode_times)),
            "prefill_s": prefill_s,
        }]
    )
    print(df.to_markdown(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--seq_length", type=int, default=128)
    p.add_argument("--kv_dtype", type=str, default="fp8", choices=["fp16", "bf16", "fp8"])
    p.add_argument("--prefill_chunk", type=int, default=16)
    p.add_argument("--act_scales", type=str, default=None)
    p.add_argument("--fp_features", type=int, default=256)
    p.add_argument("--include", type=str, default="")
    p.add_argument("--exclude", type=str, default="")
    p.add_argument("--use_scaled_mm", action="store_true", default=False)
    main(p.parse_args())
