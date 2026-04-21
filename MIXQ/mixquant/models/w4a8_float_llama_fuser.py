"""Llama W4A8 float：QuantAttentionFused + W4A8FloatQKVLinear / gate-up / down（与 fp8_llama_fuser 对称）。"""

from typing import Optional

import torch.nn as nn
from transformers.models.llama.modeling_llama import LlamaMLP

from mixquant.Cache import MixLibCache
from mixquant.modules.fused.attn import QuantAttentionFused
from mixquant.modules.w4a8_float_fused_linear import W4A8FloatGateUpLinear, W4A8FloatMixLlamaMLP, W4A8FloatQKVLinear
from mixquant.modules.w4a8_float_linear import W4A8FloatLinear


def _is_w4a8_float_llama_attn(attn: nn.Module) -> bool:
    return all(
        hasattr(attn, name) and isinstance(getattr(attn, name), W4A8FloatLinear)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj")
    )


def fuse_w4a8_float_llama_model(
    model: nn.Module,
    cache: Optional[MixLibCache] = None,
) -> nn.Module:
    if cache is None:
        cache = MixLibCache(bit=4)

    cfg = model.config
    max_seq_len = getattr(cfg, "max_new_tokens", None) or getattr(cfg, "max_position_embeddings", 4096)
    layers = model.model.layers
    cfg_n_heads = getattr(cfg, "num_attention_heads", None)
    cfg_n_kv_heads = getattr(cfg, "num_key_value_heads", None)

    for idx, layer in enumerate(layers):
        attn = layer.self_attn
        if not _is_w4a8_float_llama_attn(attn):
            raise TypeError(
                f"Layer {idx}: expected Llama attention with W4A8FloatLinear q/k/v/o; got {type(attn)}"
            )

        qkv = W4A8FloatQKVLinear.from_three(attn.q_proj, attn.k_proj, attn.v_proj)
        dev = qkv.q_weight.device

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
            isinstance(mlp.gate_proj, W4A8FloatLinear)
            and isinstance(mlp.up_proj, W4A8FloatLinear)
            and isinstance(mlp.down_proj, W4A8FloatLinear)
        ):
            continue
        gu = W4A8FloatGateUpLinear.from_two(mlp.gate_proj, mlp.up_proj)
        layer.mlp = W4A8FloatMixLlamaMLP(gu, mlp.down_proj)

    return model
