import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixquant.quantize.w4a8o16_quant import quantize_model_w4a8o16


def main():
    parser = argparse.ArgumentParser("W4A8O16 quantization (W4 main + A8 fp8 + O16 fp16)")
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
    qcfg, fp_index_map = quantize_model_w4a8o16(
        model,
        act_scales_path=args.act_scales,
        fp_features=args.fp_features,
        include_names=include,
        exclude_names=exclude,
    )
    torch.save(model.state_dict(), os.path.join(args.quant_file, "w4a8o16_model.pt"))
    model.config.save_pretrained(args.quant_file)
    tokenizer.save_pretrained(args.quant_file)
    qcfg["fp_index_map"] = fp_index_map
    with open(os.path.join(args.quant_file, "quant_config_w4a8o16.json"), "w", encoding="utf-8") as f:
        json.dump(qcfg, f, indent=2)
    print(f'W4A8O16 model saved at "{args.quant_file}"')


if __name__ == "__main__":
    main()

