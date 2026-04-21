"""
Fuse FP8 Llama: QKV + gate/up single matmul, QuantAttentionFused + flash_attn (same as INT8 graph).
Optional: swap HF LlamaRMSNorm for LlamaRMSNormFP8Bridge (same numerics, F.rms_norm when available).
Full FT-style norm+GEMM still requires mixlib.
"""

from typing import Optional

import torch.nn as nn

from mixquant.Cache import MixLibCache
from mixquant.modules.fp8_fused_linear import FP8GateUpLinear, FP8MixLlamaMLP, FP8QKVLinear
from mixquant.modules.fp8_fused_norm import replace_llama_rmsnorms_with_fp8_bridge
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
) -> nn.Module:
    """
    In-place: replace self_attn with QuantAttentionFused + FP8QKVLinear,
    mlp with FP8MixLlamaMLP + FP8GateUpLinear.
    If streamlined_rmsnorm, replace RMSNorm modules with F.rms_norm-based bridge (PyTorch-only).
    """
    if cache is None:
        cache = MixLibCache(bit=8)

    cfg = model.config
    max_seq_len = getattr(cfg, "max_new_tokens", None) or getattr(cfg, "max_position_embeddings", 4096)
    layers = model.model.layers

    for idx, layer in enumerate(layers):
        attn = layer.self_attn
        if not _is_fp8_llama_attn(attn):
            raise TypeError(
                f"Layer {idx}: expected Llama attention with FP8Linear q/k/v/o; got {type(attn)}"
            )

        qkv = FP8QKVLinear.from_three_fp8(attn.q_proj, attn.k_proj, attn.v_proj)
        dev = qkv.weight_fp8.device

        fused_attn = QuantAttentionFused(
            cfg.hidden_size,
            attn.num_heads,
            attn.num_key_value_heads,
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

    if streamlined_rmsnorm:
        replace_llama_rmsnorms_with_fp8_bridge(model)

    return model
