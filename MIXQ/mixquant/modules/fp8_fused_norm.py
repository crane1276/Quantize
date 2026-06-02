"""
Pure-PyTorch RMSNorm path aligned with HF Llama numerics.
Prefer torch.nn.functional.rms_norm when available so Inductor can fuse with surrounding ops.
This is the stepping stone before FastTransformer/mixlib-style fused norm+GEMM.
"""

from __future__ import annotations

import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class LlamaRMSNormFP8Bridge(nn.Module):
    """Same math as transformers LlamaRMSNorm; uses F.rms_norm if present."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    @classmethod
    def from_llama_rmsnorm(cls, old: nn.Module) -> "LlamaRMSNormFP8Bridge":
        eps = getattr(old, "variance_epsilon", 1e-6)
        m = cls(old.weight.shape[0], eps)
        m.weight.data.copy_(old.weight.data)
        return m.to(old.weight.device)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        if hasattr(F, "rms_norm"):
            out = F.rms_norm(
                hidden_states,
                (self.weight.shape[0],),
                self.weight,
                self.variance_epsilon,
            )
            # FlashAttention / fused attn require fp16 or bf16; F.rms_norm may return fp32 on some builds.
            return out.to(input_dtype)
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def replace_llama_rmsnorms_with_fp8_bridge(model: nn.Module) -> nn.Module:
    """In-place: decoder layer norms + final norm."""
    for layer in model.model.layers:
        layer.input_layernorm = LlamaRMSNormFP8Bridge.from_llama_rmsnorm(layer.input_layernorm)
        layer.post_attention_layernorm = LlamaRMSNormFP8Bridge.from_llama_rmsnorm(
            layer.post_attention_layernorm
        )
    model.model.norm = LlamaRMSNormFP8Bridge.from_llama_rmsnorm(model.model.norm)
    return model


def apply_torch_compile_fp8_blocks(model: nn.Module, mode: str = "reduce-overhead") -> None:
    """
    torch.compile on each layer's MLP and QuantAttentionFused (best-effort).
    May fail with some flash-attn builds; failures are printed and skipped.
    """
    compile_target = os.getenv("MIXQ_FP8_COMPILE_TARGET", "both").strip().lower()
    compile_mlp = compile_target in ("both", "mlp")
    compile_attn = compile_target in ("both", "self_attn", "attn")

    for i, layer in enumerate(model.model.layers):
        if compile_mlp:
            try:
                layer.mlp = torch.compile(layer.mlp, mode=mode, fullgraph=False)
            except Exception as e:
                print(f"[compile] skip mlp layer {i}: {e}")
        if compile_attn:
            try:
                layer.self_attn = torch.compile(layer.self_attn, mode=mode, fullgraph=False)
            except Exception as e:
                print(f"[compile] skip self_attn layer {i}: {e}")
