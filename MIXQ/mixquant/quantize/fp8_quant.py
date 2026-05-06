from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

from mixquant.modules.fp8_linear import FP8Linear
from mixquant.utils.module import get_named_linears, set_op_by_name


@torch.no_grad()
def quantize_model_fp8(
    model: nn.Module,
    act_scales_path: Optional[str] = None,
    fp_features: int = 256,
    include_names: Optional[Iterable[str]] = None,
    exclude_names: Optional[Iterable[str]] = None,
    use_scaled_mm: bool = True,
    force_dequant_fallback: bool = False,
) -> Tuple[Dict[str, str], Dict[str, list]]:
    layers = model.model.layers if hasattr(model.model, "layers") else None
    if layers is None:
        raise ValueError("Only decoder-style models with model.layers are supported.")

    include_names = list(include_names) if include_names else []
    exclude_names = list(exclude_names) if exclude_names else []
    replaced = 0
    fp_index_map: Dict[str, list] = {}
    act_scales = torch.load(act_scales_path, map_location="cpu", weights_only=True) if act_scales_path else None
    model_name = getattr(model.config, "_name_or_path", "")

    for idx in tqdm(range(len(layers)), desc="FP8 quant"):
        layer = layers[idx]
        named = get_named_linears(layer)
        for name, linear in named.items():
            if include_names and not any(key in name for key in include_names):
                continue
            if exclude_names and any(key in name for key in exclude_names):
                continue
            fp_idx = None
            if act_scales is not None and fp_features > 0:
                if "opt" in model_name:
                    key = f"model.decoder.layers.{idx}.{name}"
                else:
                    key = f"model.layers.{idx}.{name}"
                if key in act_scales:
                    layer_scales = act_scales[key].to(linear.weight.device)
                    fp_idx = torch.sort(layer_scales)[1][-fp_features:]
            map_key = f"{idx}.{name}"
            fp_index_map[map_key] = fp_idx.detach().cpu().tolist() if fp_idx is not None else []
            set_op_by_name(
                layer,
                name,
                FP8Linear.from_linear(
                    linear,
                    fp_indices=fp_idx,
                    use_scaled_mm=use_scaled_mm,
                ),
            )
            replaced += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # INT-aligned protocol envelope; FP keeps FP8-native payload semantics.
    quant_cfg = {
        "version": "FP8",
        "w_bit": 8,
        "format": "e4m3fn",
        "checkpoint_layout": "compact_fp8_main_v1",
        "replaced_linears": int(replaced),
        "runtime": {
            "kernel": "mixlib_fp8",
            "use_scaled_mm": bool(use_scaled_mm),
        },
        "layout": {
            "main_weight_key": "weight_fp8_main",
            "main_scale_key": "weight_scale",
            "outlier_index_key": "fp_indices",
            "outlier_weight_key": "fp_weight",
            "fp_features": int(fp_features),
        },
        "calibration": {
            "act_scales_path": str(act_scales_path) if act_scales_path is not None else "",
        },
        # Legacy compatibility fields (existing loaders/scripts rely on them).
        "act_scales_path": str(act_scales_path) if act_scales_path is not None else "",
        "fp_features": int(fp_features),
        "use_scaled_mm": bool(use_scaled_mm),
    }
    return quant_cfg, fp_index_map
