"""Fuse W4A8-FP4 Llama blocks using the same architecture as W8A8-FP8."""

from __future__ import annotations

from typing import Optional

import torch.nn as nn
from transformers.models.llama.modeling_llama import LlamaMLP

from mixquant.Cache import MixLibCache
from mixquant.modules.fp8_fused_norm import replace_llama_rmsnorms_with_fp8_bridge
from mixquant.modules.fused.attn import QuantAttentionFused
from mixquant.modules.fused.norm_fp8_ft import replace_llama_rmsnorms_with_fp8_ft, wire_fp8_ft_mix_cache
from mixquant.modules.w4a8_fp4_fused_linear import W4A8FP4GateUpLinear, W4A8FP4MixLlamaMLP, W4A8FP4QKVLinear
from mixquant.modules.w4a8_fp4_linear import W4A8FP4Linear


def _is_w4a8_fp4_llama_attn(attn: nn.Module) -> bool:
    return all(
        hasattr(attn, name) and isinstance(getattr(attn, name), W4A8FP4Linear)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj")
    )


def fuse_w4a8_fp4_llama_model(
    model: nn.Module,
    cache: Optional[MixLibCache] = None,
    streamlined_rmsnorm: bool = True,
    ft_mixlib_norm: bool = False,
) -> nn.Module:
    """In-place fuse QKV, gate/up, attention and RMSNorm bridge for W4A8-FP4."""
    if cache is None:
        cache = MixLibCache(bit=4)

    cfg = model.config
    max_seq_len = getattr(cfg, "max_new_tokens", None) or getattr(cfg, "max_position_embeddings", 4096)
    layers = model.model.layers
    cfg_n_heads = getattr(cfg, "num_attention_heads", None)
    cfg_n_kv_heads = getattr(cfg, "num_key_value_heads", None)

    for idx, layer in enumerate(layers):
        attn = layer.self_attn
        if not _is_w4a8_fp4_llama_attn(attn):
            raise TypeError(
                f"Layer {idx}: expected Llama attention with W4A8FP4Linear q/k/v/o; got {type(attn)}"
            )

        qkv = W4A8FP4QKVLinear.from_three_fp4(attn.q_proj, attn.k_proj, attn.v_proj)
        dev = qkv.weight_fp4_packed.device
        n_heads = cfg_n_heads
        if n_heads is None:
            n_heads = getattr(attn, "num_attention_heads", getattr(attn, "num_heads", None))
        n_kv_heads = cfg_n_kv_heads
        if n_kv_heads is None:
            n_kv_heads = getattr(attn, "num_key_value_heads", getattr(attn, "num_kv_heads", None))

        layer.self_attn = QuantAttentionFused(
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

        mlp = layer.mlp
        if not isinstance(mlp, LlamaMLP):
            continue
        if not (
            isinstance(mlp.gate_proj, W4A8FP4Linear)
            and isinstance(mlp.up_proj, W4A8FP4Linear)
            and isinstance(mlp.down_proj, W4A8FP4Linear)
        ):
            continue
        gate_up = W4A8FP4GateUpLinear.from_two_fp4(mlp.gate_proj, mlp.up_proj)
        layer.mlp = W4A8FP4MixLlamaMLP(gate_up, mlp.down_proj)

    if ft_mixlib_norm:
        wire_fp8_ft_mix_cache(model, cache)
        replace_llama_rmsnorms_with_fp8_ft(model, cache)
    elif streamlined_rmsnorm:
        replace_llama_rmsnorms_with_fp8_bridge(model)

    return model
