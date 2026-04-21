import argparse
import os

from transformers import AutoModelForCausalLM, AutoTokenizer

from mixquant.quantize.float_quant import quantize_model_float, save_float_quant_config

os.environ["WORLD_SIZE"] = "1"


def main() -> None:
    parser = argparse.ArgumentParser("Float-format quantization (parallel path)")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--quant_file", type=str, required=True)
    parser.add_argument("--float_format", type=str, default="fp8_e4m3")
    parser.add_argument("--act_scales", type=str, default=None)
    parser.add_argument("--fp_features", type=int, default=256)
    parser.add_argument("--safetensors", action="store_true", default=False)
    args = parser.parse_args()

    os.makedirs(args.quant_file, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        device_map="cpu",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    config = quantize_model_float(
        model,
        fmt=args.float_format,
        act_scales_path=args.act_scales,
        fp_features=args.fp_features,
    )

    model.save_pretrained(args.quant_file, safe_serialization=args.safetensors)
    tokenizer.save_pretrained(args.quant_file)
    save_float_quant_config(args.quant_file, config)
    print(f'Float-format model saved at "{args.quant_file}" with {args.float_format}')


if __name__ == "__main__":
    main()
