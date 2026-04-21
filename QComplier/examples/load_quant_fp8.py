import argparse
import os

import torch
from transformers import AutoModelForCausalLM

from mixquant.quantize.fp8_quant import quantize_model_fp8


def main():
    parser = argparse.ArgumentParser("Load offline FP8 quantized model")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--quant_path", type=str, required=True)
    parser.add_argument("--act_scales", type=str, required=True)
    parser.add_argument("--fp_features", type=int, default=256)
    parser.add_argument("--include", type=str, default="")
    parser.add_argument("--exclude", type=str, default="")
    args = parser.parse_args()

    state_path = os.path.join(args.quant_path, "fp8_model.pt")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="cuda",
    )
    include = [x.strip() for x in args.include.split(",") if x.strip()]
    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]
    quantize_model_fp8(
        model,
        act_scales_path=args.act_scales,
        fp_features=args.fp_features,
        include_names=include,
        exclude_names=exclude,
        use_scaled_mm=False,
    )
    sd = torch.load(state_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("load_done")
    print("missing_keys", len(missing))
    print("unexpected_keys", len(unexpected))


if __name__ == "__main__":
    main()
