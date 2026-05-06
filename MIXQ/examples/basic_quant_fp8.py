# 根目录等价入口：MIXQ/basic_quant_fp8.py（与 basic_quant_mix 配对产出 INT/FP8 后再 bench）
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixquant.quantize.fp8_quant import quantize_model_fp8


def _compact_fp8_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if (
            k.endswith(".weight_fp8")
            or k.endswith(".weight_main_cache")
            or k.endswith(".fp_weight_t")
        ):
            continue
        out[k] = v
    return out


def main():
    parser = argparse.ArgumentParser("FP8 quantization parallel entry")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--quant_file", type=str, required=True)
    parser.add_argument("--act_scales", type=str, required=True)
    parser.add_argument("--fp_features", type=int, default=256)
    parser.add_argument("--include", type=str, default="")
    parser.add_argument("--exclude", type=str, default="")
    parser.add_argument("--use_scaled_mm", action="store_true", default=False)
    args = parser.parse_args()

    os.makedirs(args.quant_file, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="cpu",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    include = [x.strip() for x in args.include.split(",") if x.strip()]
    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]
    qcfg, fp_index_map = quantize_model_fp8(
        model,
        act_scales_path=args.act_scales,
        fp_features=args.fp_features,
        include_names=include,
        exclude_names=exclude,
        use_scaled_mm=args.use_scaled_mm,
    )
    compact_sd = _compact_fp8_state_dict(model.state_dict())
    torch.save(compact_sd, os.path.join(args.quant_file, "fp8_model.pt"))
    model.config.save_pretrained(args.quant_file)
    tokenizer.save_pretrained(args.quant_file)
    qcfg["fp_index_map"] = fp_index_map
    qcfg["checkpoint_layout"] = "compact_fp8_main_v1"
    qcfg.setdefault("layout", {})
    qcfg["layout"]["fp_index_map"] = fp_index_map
    # Unified schema: keep generic quant_config.json for from_quantized,
    # while preserving legacy quant_config_fp8.json for compatibility.
    with open(os.path.join(args.quant_file, "quant_config.json"), "w", encoding="utf-8") as f:
        json.dump(qcfg, f, indent=2)
    with open(os.path.join(args.quant_file, "quant_config_fp8.json"), "w", encoding="utf-8") as f:
        json.dump(qcfg, f, indent=2)
    print(f'FP8 model saved at "{args.quant_file}"')


if __name__ == "__main__":
    main()
