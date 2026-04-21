import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchflops_fp8 import run_round, warmup, _build_tokens, print_vram_breakdown
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.utils.module import get_named_linears, set_op_by_name


def report_fp8_path_stats(model):
    scaled_total = 0
    fallback_total = 0
    layer_count = 0
    for m in model.modules():
        if isinstance(m, FP8Linear):
            layer_count += 1
            scaled_total += int(m.scaled_mm_hits.item())
            fallback_total += int(m.fallback_hits.item())
    total = scaled_total + fallback_total
    ratio = (100.0 * fallback_total / total) if total > 0 else 0.0
    print(
        f" ** FP8 Path Stats: layers={layer_count}, scaled_mm_hits={scaled_total}, "
        f"fallback_hits={fallback_total}, fallback_ratio={ratio:.4f}%"
    )


@torch.no_grad()
def apply_fp8_from_map(model, fp_index_map, use_scaled_mm=False):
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
                FP8Linear.from_linear(linear, fp_indices=fp_idx, use_scaled_mm=use_scaled_mm),
            )


def main(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="cpu"
    )
    model.eval()
    with open(os.path.join(args.quant_path, "quant_config_fp8.json"), "r", encoding="utf-8") as f:
        qcfg = json.load(f)
    fp_index_map = qcfg.get("fp_index_map", {})
    apply_fp8_from_map(model, fp_index_map=fp_index_map, use_scaled_mm=args.use_scaled_mm)
    sd = torch.load(os.path.join(args.quant_path, "fp8_model.pt"), map_location="cpu", weights_only=True)
    # Backward compatibility: older fp8 artifacts may store full fp16 cache tensors.
    # Current runtime avoids persistent fp16 cache on scaled_mm path, so skip loading them.
    drop_keys = [k for k in sd.keys() if k.endswith(".weight_main_cache")]
    for k in drop_keys:
        sd.pop(k, None)
    model.load_state_dict(sd, strict=False)
    del sd
    model = model.to("cuda")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if not tokenizer.pad_token_id:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokens = _build_tokens(tokenizer, args.seq_length + args.prefill_chunk + 4, args.batch_size, "cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    warmup(model)
    prefill_s, decode_times, peak_mem = run_round(
        model, tokens, args.seq_length, args.batch_size, args.prefill_chunk, args.kv_dtype
    )
    speed = 1.0 / torch.tensor(decode_times).median().item() * args.batch_size
    prefill_speed = (args.seq_length * args.batch_size) / max(prefill_s, 1e-8)
    mem = peak_mem / (1024 ** 3)
    print(f" ** Speed (Prefill): {prefill_speed:.2f} tokens/second")
    print(f" ** Speed (Decode): {speed:.2f} tokens/second")
    print(f" ** Max Memory (VRAM): {mem:.2f} GB")
    print_vram_breakdown(model, args.batch_size, args.prefill_chunk, args.seq_length, args.kv_dtype)
    report_fp8_path_stats(model)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--quant_path", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--seq_length", type=int, default=128)
    p.add_argument("--kv_dtype", type=str, default="fp8", choices=["fp16", "bf16", "fp8"])
    p.add_argument("--prefill_chunk", type=int, default=16)
    p.add_argument("--use_scaled_mm", action="store_true", default=False)
    main(p.parse_args())
