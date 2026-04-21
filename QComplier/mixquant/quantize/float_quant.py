import json
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

from mixquant.utils.module import get_named_linears


FP_FORMATS: Dict[str, Tuple[int, int, int]] = {
    # (exponent_bits, mantissa_bits, max_abs_exponent)
    "fp8_e4m3": (4, 3, 8),
    "fp8_e5m2": (5, 2, 16),
}


def _fake_float_quantize(x: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt not in FP_FORMATS:
        raise ValueError(f"Unsupported float format: {fmt}")
    _, mantissa_bits, max_abs_exp = FP_FORMATS[fmt]

    x_fp32 = x.float()
    is_zero = x_fp32 == 0
    m, e = torch.frexp(x_fp32)
    e = torch.clamp(e, -max_abs_exp, max_abs_exp)
    step = 2.0 ** (-mantissa_bits)
    m_q = torch.round(m / step) * step
    x_q = torch.ldexp(m_q, e)
    x_q[is_zero] = 0
    return x_q.to(x.dtype)


def _load_act_scales(path: Optional[str]) -> Optional[Dict[str, torch.Tensor]]:
    if not path:
        return None
    return torch.load(path, map_location="cpu")


def _lookup_layer_scales(
    act_scales: Dict[str, torch.Tensor],
    layer_id: int,
    linear_name: str,
    model_name: str,
) -> torch.Tensor:
    if "opt" in model_name:
        key = f"model.decoder.layers.{layer_id}.{linear_name}"
    else:
        key = f"model.layers.{layer_id}.{linear_name}"
    if key not in act_scales:
        raise KeyError(f"act_scales key not found: {key}")
    return act_scales[key]


@torch.no_grad()
def quantize_model_float(
    model: nn.Module,
    fmt: str = "fp8_e4m3",
    act_scales_path: Optional[str] = None,
    fp_features: int = 256,
) -> Dict[str, object]:
    act_scales = _load_act_scales(act_scales_path)
    model_name = getattr(model.config, "_name_or_path", "")
    layers = model.model.layers if hasattr(model.model, "layers") else None
    if layers is None:
        raise ValueError("Only decoder-style models with model.layers are supported.")

    for layer_idx in tqdm(range(len(layers)), desc=f"Float quant ({fmt})"):
        layer = layers[layer_idx]
        named_linears = get_named_linears(layer)
        for linear_name, linear in named_linears.items():
            weight = linear.weight.data
            if act_scales is None or fp_features <= 0:
                linear.weight.data.copy_(_fake_float_quantize(weight, fmt))
                continue

            layer_scales = _lookup_layer_scales(
                act_scales, layer_idx, linear_name, model_name
            ).to(weight.device)
            keep_idx = torch.sort(layer_scales)[1][-fp_features:]
            q_weight = _fake_float_quantize(weight, fmt)
            q_weight[:, keep_idx] = weight[:, keep_idx]
            linear.weight.data.copy_(q_weight)

    return {
        "version": "FLOAT",
        "float_format": fmt,
        "act_scales_path": act_scales_path,
        "fp_features": fp_features,
    }


def save_float_quant_config(save_dir: str, config: Dict[str, object]) -> None:
    with open(f"{save_dir}/quant_config_float.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
