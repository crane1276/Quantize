"""
Fuse FP8 Llama: QKV + gate/up single matmul, QuantAttentionFused + flash_attn (same as INT8 graph).
Optional: LlamaRMSNormFP8Bridge (F.rms_norm), or ft_mixlib_norm (mixlib layernorm_forward_cuda + cache for FP8 linear).
INT8 path still uses FasterTransformerRMSNorm in norm.py unchanged.
"""

from typing import Optional

import torch.nn as nn

from mixquant.Cache import MixLibCache
from mixquant.modules.fp8_fused_linear import FP8GateUpLinear, FP8MixLlamaMLP, FP8QKVLinear
from mixquant.modules.fp8_fused_norm import replace_llama_rmsnorms_with_fp8_bridge
from mixquant.modules.fused.norm_fp8_ft import replace_llama_rmsnorms_with_fp8_ft, wire_fp8_ft_mix_cache
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.modules.fused.attn import QuantAttentionFused
from transformers.models.llama.modeling_llama import LlamaMLP


def _is_fp8_llama_attn(attn: nn.Module) -> bool:
    return all(
        hasattr(attn, name) and isinstance(getattr(attn, name), FP8Linear)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj")
    )


def fuse_fp8_llama_model(
    model: nn.Module,
    cache: Optional[MixLibCache] = None,
    streamlined_rmsnorm: bool = True,
    ft_mixlib_norm: bool = False,
) -> nn.Module:
    """
    In-place: replace self_attn with QuantAttentionFused + FP8QKVLinear,
    mlp with FP8MixLlamaMLP + FP8GateUpLinear.
    If ft_mixlib_norm, use mixlib layernorm_forward_cuda + FT-style next_layer -> FP8QKVLinear / FP8GateUpLinear
    (no change to INT8 FasterTransformerRMSNorm in norm.py).
    Elif streamlined_rmsnorm, replace RMSNorm modules with F.rms_norm-based bridge (PyTorch-only).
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
            isinstance(mlp.gate_proj, FP8Linear)
            and isinstance(mlp.up_proj, FP8Linear)
            and isinstance(mlp.down_proj, FP8Linear)
        ):
            continue
        gu = FP8GateUpLinear.from_two_fp8(mlp.gate_proj, mlp.up_proj)
        layer.mlp = FP8MixLlamaMLP(gu, mlp.down_proj)

    if ft_mixlib_norm:
        wire_fp8_ft_mix_cache(model, cache)
        replace_llama_rmsnorms_with_fp8_ft(model, cache)
    elif streamlined_rmsnorm:
        replace_llama_rmsnorms_with_fp8_bridge(model)

    return model
