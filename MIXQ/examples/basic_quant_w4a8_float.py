# 根目录等价入口：MIXQ/basic_quant_w4a8_float.py
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixquant.quantize.w4a8_float_quant import quantize_model_w4a8_float


def main():
    parser = argparse.ArgumentParser("W4A8 float quantization (MIX int4 + FP16 outliers, mixlib int4 GEMM)")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--quant_file", type=str, required=True)
    parser.add_argument("--act_scales", type=str, required=True)
    parser.add_argument("--fp_features", type=int, default=256)
    parser.add_argument("--include", type=str, default="")
    parser.add_argument("--exclude", type=str, default="")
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
    qcfg, fp_index_map = quantize_model_w4a8_float(
        model,
        act_scales_path=args.act_scales,
        fp_features=args.fp_features,
        include_names=include,
        exclude_names=exclude,
    )
    torch.save(model.state_dict(), os.path.join(args.quant_file, "w4a8_float_model.pt"))
    model.config.save_pretrained(args.quant_file)
    tokenizer.save_pretrained(args.quant_file)
    qcfg["fp_index_map"] = fp_index_map
    with open(os.path.join(args.quant_file, "quant_config_w4a8_float.json"), "w", encoding="utf-8") as f:
        json.dump(qcfg, f, indent=2)
    print(f'W4A8 float model saved at "{args.quant_file}"')


if __name__ == "__main__":
    main()
