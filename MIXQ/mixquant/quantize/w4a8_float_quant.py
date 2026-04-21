"""W4A8 float 路线：与 fp8_quant 相同的离群列选取（act_scales），权重为 MIX int4 + FP16 离群列。"""

from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

from mixquant.modules.w4a8_float_linear import W4A8FloatLinear
from mixquant.utils.module import get_named_linears, set_op_by_name


@torch.no_grad()
def quantize_model_w4a8_float(
    model: nn.Module,
    act_scales_path: Optional[str] = None,
    fp_features: int = 256,
    include_names: Optional[Iterable[str]] = None,
    exclude_names: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, str], Dict[str, list]]:
    layers = model.model.layers if hasattr(model.model, "layers") else None
    if layers is None:
        raise ValueError("Only decoder-style models with model.layers are supported.")
    if fp_features <= 0:
        raise ValueError("quantize_model_w4a8_float: fp_features must be > 0 (int4 path requires outlier columns)")

    include_names = list(include_names) if include_names else []
    exclude_names = list(exclude_names) if exclude_names else []
    replaced = 0
    fp_index_map: Dict[str, list] = {}
    act_scales = torch.load(act_scales_path, map_location="cpu", weights_only=True) if act_scales_path else None
    model_name = getattr(model.config, "_name_or_path", "")

    for idx in tqdm(range(len(layers)), desc="W4A8 float quant"):
        layer = layers[idx]
        named = get_named_linears(layer)
        for name, linear in named.items():
            if include_names and not any(key in name for key in include_names):
                continue
            if exclude_names and any(key in name for key in exclude_names):
                continue
            fp_idx = None
            if act_scales is not None:
                if "opt" in model_name:
                    key = f"model.decoder.layers.{idx}.{name}"
                else:
                    key = f"model.layers.{idx}.{name}"
                if key in act_scales:
                    layer_scales = act_scales[key].to(linear.weight.device)
                    fp_idx = torch.sort(layer_scales)[1][-fp_features:]
            if fp_idx is None:
                raise KeyError(
                    f"W4A8 float: missing act_scales entry for layer {idx} name={name} (key expected like model.layers.{idx}.{name})"
                )
            map_key = f"{idx}.{name}"
            fp_index_map[map_key] = fp_idx.detach().cpu().tolist()
            set_op_by_name(
                layer,
                name,
                W4A8FloatLinear.from_linear(linear, fp_indices=fp_idx),
            )
            replaced += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    quant_cfg = {
        "version": "W4A8_FLOAT",
        "weight_main": "int4_mix",
        "outlier_dtype": "float16",
        "act_scales_path": str(act_scales_path),
        "fp_features": str(fp_features),
        "replaced_linears": str(replaced),
    }
    return quant_cfg, fp_index_map
