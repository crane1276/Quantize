"""W4A8-FP4 quantization entry.

This route mirrors FP8/W8A8 outlier selection and stores the main weight columns
as packed FP4 e2m1 values while keeping selected outlier columns in FP16.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

from mixquant.modules.w4a8_fp4_linear import W4A8FP4Linear
from mixquant.utils.module import get_named_linears, set_op_by_name


@torch.no_grad()
def quantize_model_w4a8_fp4(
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
        raise ValueError("quantize_model_w4a8_fp4: fp_features must be > 0 for MixQ outlier columns")

    include_names = list(include_names) if include_names else []
    exclude_names = list(exclude_names) if exclude_names else []
    replaced = 0
    fp_index_map: Dict[str, list] = {}
    act_scales = torch.load(act_scales_path, map_location="cpu", weights_only=True) if act_scales_path else None
    if act_scales is None:
        raise ValueError("quantize_model_w4a8_fp4 requires --act_scales to select outlier columns")
    model_name = getattr(model.config, "_name_or_path", "")

    for idx in tqdm(range(len(layers)), desc="W4A8-FP4 quant"):
        layer = layers[idx]
        named = get_named_linears(layer)
        for name, linear in named.items():
            if include_names and not any(key in name for key in include_names):
                continue
            if exclude_names and any(key in name for key in exclude_names):
                continue
            if "opt" in model_name:
                key = f"model.decoder.layers.{idx}.{name}"
            else:
                key = f"model.layers.{idx}.{name}"
            if key not in act_scales:
                raise KeyError(
                    f"W4A8-FP4: missing act_scales entry for layer {idx} name={name} "
                    f"(expected key like {key})"
                )
            layer_scales = act_scales[key].to(linear.weight.device)
            fp_idx = torch.sort(layer_scales)[1][-fp_features:]
            map_key = f"{idx}.{name}"
            fp_index_map[map_key] = fp_idx.detach().cpu().tolist()
            set_op_by_name(layer, name, W4A8FP4Linear.from_linear(linear, fp_indices=fp_idx))
            replaced += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    quant_cfg = {
        "version": "W4A8_FP4",
        "weight_main": "fp4_e2m1_packed",
        "activation_main": "fp8_e4m3_dynamic",
        "outlier_dtype": "float16",
        "backend": "deep_gemm.fp8_fp4_gemm_nt",
        "act_scales_path": str(act_scales_path),
        "fp_features": str(fp_features),
        "replaced_linears": str(replaced),
    }
    return quant_cfg, fp_index_map
