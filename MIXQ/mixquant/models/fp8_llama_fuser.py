"""Fuse FP8 Llama following INT route shell.

INT-aligned outer flow:
- QuantAttentionFused with W_pack
- MixLlamaMLP(gate, down, up)
- FT-style norm wiring via next_layer + shared cache

Only linear operator internals remain FP-specific.
"""

from typing import Optional

import torch.nn as nn

from mixquant.Cache import MixLibCache
from mixquant.modules.fp8_fused_linear import FP8QKVLinear
from mixquant.modules.fused.norm_fp8_ft import replace_llama_rmsnorms_with_fp8_ft, wire_fp8_ft_mix_cache
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.modules.fp8_mix_linear import MixLinear_FP8
from mixquant.modules.fused.attn import QuantAttentionFused
from mixquant.modules.fused.mlp import MixLlamaMLP
from transformers.models.llama.modeling_llama import LlamaMLP


def _is_fp8_llama_attn(attn: nn.Module) -> bool:
    return all(
        hasattr(attn, name) and isinstance(getattr(attn, name), FP8Linear)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj")
    )


def fuse_fp8_llama_model(
    model: nn.Module,
    cache: Optional[MixLibCache] = None,
    streamlined_rmsnorm: bool = False,
    ft_mixlib_norm: bool = True,
) -> nn.Module:
    """
    In-place: replace self_attn with QuantAttentionFused + FP8QKVLinear,
    mlp with MixLlamaMLP shell (INT-equivalent outer flow) using MixLinear_FP8.
    Norm/cache flow uses FT-style next_layer wiring for FP8 linears.
    """
    if cache is None:
        cache = MixLibCache(bit=8)

    cfg = model.config
    max_seq_len = getattr(cfg, "max_new_tokens", None) or getattr(cfg, "max_position_embeddings", 4096)
    layers = model.model.layers
    # transformers版本差异：LlamaAttention的head计数属性名可能不同，
    # 但 config里通常稳定提供 num_attention_heads / num_key_value_heads。
    cfg_n_heads = getattr(cfg, "num_attention_heads", None)
    cfg_n_kv_heads = getattr(cfg, "num_key_value_heads", None)

    for idx, layer in enumerate(layers):
        attn = layer.self_attn
        if not _is_fp8_llama_attn(attn):
            raise TypeError(
                f"Layer {idx}: expected Llama attention with FP8Linear q/k/v/o; got {type(attn)}"
            )

        qkv = FP8QKVLinear.from_three_fp8(attn.q_proj, attn.k_proj, attn.v_proj)
        dev = qkv.weight_fp8.device

        n_heads = cfg_n_heads
        if n_heads is None:
            n_heads = getattr(attn, "num_attention_heads", getattr(attn, "num_heads", None))
        n_kv_heads = cfg_n_kv_heads
        if n_kv_heads is None:
            n_kv_heads = getattr(attn, "num_key_value_heads", getattr(attn, "num_kv_heads", None))

        fused_attn = QuantAttentionFused(
            cfg.hidden_size,
            n_heads,
            n_kv_heads,
            qkv,
            attn.o_proj,
            dev,
            max_seq_len,
            attention_shapes=None,
            MixGemmCache=cache,
            layer_idx=idx,
        )
        layer.self_attn = fused_attn

        mlp = layer.mlp
        if not isinstance(mlp, LlamaMLP):
            continue
        if not (
            isinstance(mlp.gate_proj, MixLinear_FP8)
            and isinstance(mlp.up_proj, MixLinear_FP8)
            and isinstance(mlp.down_proj, MixLinear_FP8)
        ):
            continue
        layer.mlp = MixLlamaMLP(mlp.gate_proj, mlp.down_proj, mlp.up_proj, cache)

    if ft_mixlib_norm:
        wire_fp8_ft_mix_cache(model, cache)
        replace_llama_rmsnorms_with_fp8_ft(model, cache)

    return model
