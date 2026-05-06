"""
FastTransformer-style RMSNorm for FP8-only path: calls mixlib.layernorm_forward_cuda, then
prepares FP8 activations for FP8QKVLinear / FP8GateUpLinear (same numerics as FP8Linear).

Does NOT modify FasterTransformerRMSNorm (INT8); INT fusion keeps using norm.py unchanged.

When quantkernel adds layernorm_forward_cuda_extract_outliers_fp8, wire it here without touching INT paths.
"""

from __future__ import annotations

import importlib
from typing import Optional

import torch
import torch.nn as nn


def _mixlib():
    return importlib.import_module("mixlib")


def _torch_prepare_fp8_linear_cache(
    out_fp16: torch.Tensor,
    int_indices: torch.Tensor,
    fp_indices: torch.Tensor,
    cache: object,
    fp_outliers_fp16: Optional[torch.Tensor] = None,
    reuse_count: int = 1,
) -> None:
    """
    Match FP8Linear.forward: scalar x_scale from int columns; int/main tensor -> fp8;
    outlier matmul uses only fp16 activations on fp columns (smaller cache; see FP8Linear._try_consume_ft_norm_cache).
    """
    x_shape = out_fp16.shape
    h = x_shape[-1]
    x2 = out_fp16.reshape(-1, h)
    int_idx = int_indices.to(device=x2.device, dtype=torch.long)
    fp_idx = fp_indices.to(device=x2.device, dtype=torch.long)

    x_main = x2[:, int_idx] if int_idx.numel() > 0 else x2
    max_abs = torch.max(torch.abs(x_main)).float().clamp_min(1e-8)
    x_scale = max_abs / 448.0
    inv_scale = 448.0 / max_abs
    x_fp8 = (x_main * inv_scale).to(torch.float8_e4m3fn)

    cache.ft_x_fp8 = x_fp8
    cache.ft_x_scale = x_scale.reshape(1).to(x2.device, dtype=torch.float32)
    # Cache only fp channels for outlier GEMM.
    if fp_outliers_fp16 is not None:
        cache.ft_x_fp16_fp_channels = fp_outliers_fp16
    else:
        cache.ft_x_fp16_fp_channels = (
            x2[:, fp_idx] if fp_idx.numel() > 0 else x2.new_empty((x2.shape[0], 0))
        )
    cache.ft_linear_out_shape = x_shape
    cache.ft_x_reuse_remaining = int(max(reuse_count, 1))


def _layernorm_cuda_only(x: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor) -> None:
    _mixlib().layernorm_forward_cuda(x, weight, out, eps)


def replace_llama_rmsnorms_with_fp8_ft(model: nn.Module, cache: object) -> nn.Module:
    """
    Swap decoder RMSNorms for FasterTransformerRMSNormFP8 and wire next_layer to FP8 linears.
    Call after fuse_fp8_llama_model (W_pack / up_proj_ must exist). Does not touch INT8 FT norms.
    """
    for layer in model.model.layers:
        attn = layer.self_attn
        if not hasattr(attn, "W_pack"):
            raise TypeError("replace_llama_rmsnorms_with_fp8_ft: expected QuantAttentionFused with W_pack")
        mlp = layer.mlp
        if not hasattr(mlp, "up_proj_"):
            raise TypeError("replace_llama_rmsnorms_with_fp8_ft: expected MixLlamaMLP-like module with up_proj_")

        layer.input_layernorm = FasterTransformerRMSNormFP8.from_rmsnorm(layer.input_layernorm, cache)
        layer.input_layernorm.next_layer = attn.W_pack

        layer.post_attention_layernorm = FasterTransformerRMSNormFP8.from_rmsnorm(
            layer.post_attention_layernorm, cache
        )
        layer.post_attention_layernorm.next_layer = mlp.up_proj_

    model.model.norm = FasterTransformerRMSNormFP8.from_rmsnorm(model.model.norm, cache)
    model.model.norm.next_layer = None
    return model


def wire_fp8_ft_mix_cache(model: nn.Module, cache: object) -> None:
    """Attach shared MixLib cache to fused FP8 QKV / MLP linears for FT norm prep consumption."""
    for layer in model.model.layers:
        layer.self_attn.W_pack.mix_cache = cache
        layer.mlp.up_proj_.mix_cache = cache
        layer.mlp.gate_proj_.mix_cache = cache


class FasterTransformerRMSNormFP8(nn.Module):
    """
    FT-style hook (next_layer + shared cache) for FP8 fused linears only.
    INT8 FasterTransformerRMSNorm in norm.py is untouched.
    """

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6, cache: Optional[object] = None):
        super().__init__()
        self.register_buffer("weight", weight.detach().to(device=weight.device, dtype=torch.float16))
        self.variance_epsilon = float(eps)
        self.cache = cache
        self.next_layer = None

    @classmethod
    def from_rmsnorm(cls, old: nn.Module, cache: object) -> "FasterTransformerRMSNormFP8":
        eps = float(getattr(old, "variance_epsilon", 1e-6))
        w = old.weight
        m = cls(w, eps, cache=cache)
        return m.to(w.device)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cache is not None:
            self.cache.ft_fp8_norm_calls = int(getattr(self.cache, "ft_fp8_norm_calls", 0)) + 1
        if self.next_layer is None:
            out = torch.empty_like(x)
            _layernorm_cuda_only(x, self.weight, self.variance_epsilon, out)
            return out

        nl = self.next_layer
        if not hasattr(nl, "int_indices") or not hasattr(nl, "fp_indices"):
            raise TypeError("next_layer must be FP8QKVLinear or FP8GateUpLinear for FT FP8 norm")

        # 1) 若 mixlib 提供 FP8 extract outliers kernel，则直接用它融合计算：
        #    - 写出 norm 输出（fp/outlier 位置会被置零）
        #    - 返回 fp outliers (fp16)
        #    这样避免重复跑一次 layernorm_forward_cuda，从而才有“真正收益”。
        try:
            m = _mixlib()
            fn = getattr(m, "layernorm_forward_cuda_extract_outliers_fp8", None)
            if fn is not None and getattr(nl, "fp_features_num", 0) > 0 and x.dim() >= 3:
                out = torch.empty_like(x)
                ind32 = nl.fp_indices.to(dtype=torch.int32, device=x.device)
                # m = bs * seq_len, kernel 按 blockIdx.x 写 scaleRow[bid]。
                m_blocks = x.shape[0] * x.shape[1]
                scaleRow = torch.empty((m_blocks,), device=x.device, dtype=torch.float16)
                outliers, _quant_out = fn(x, self.weight, out, self.variance_epsilon, ind32, scaleRow)

                # 2) 用 extract 的 outliers 覆盖 cache 的 fp 通道；主通道仍按 scalar x_scale 计算（与 FP8Linear / mixlib fp8_gemm_forward 一致）。
                reuse_count = 2 if ("mlp.up_proj" in str(getattr(nl, "name", ""))) else 1
                _torch_prepare_fp8_linear_cache(
                    out,
                    nl.int_indices,
                    nl.fp_indices,
                    self.cache,
                    fp_outliers_fp16=outliers,
                    reuse_count=reuse_count,
                )
                if self.cache is not None:
                    self.cache.ft_fp8_extract_hits = int(getattr(self.cache, "ft_fp8_extract_hits", 0)) + 1
                return out
        except Exception:
            # 尽量不影响主路径；若 extract 失败则回退到纯 mixlib layernorm + python 切片。
            if self.cache is not None:
                self.cache.ft_fp8_extract_errors = int(getattr(self.cache, "ft_fp8_extract_errors", 0)) + 1
            pass

        # Fallback: 先算完整 norm，再用 python 切片生成 fp outliers。
        out = torch.empty_like(x)
        _layernorm_cuda_only(x, self.weight, self.variance_epsilon, out)
        reuse_count = 2 if ("mlp.up_proj" in str(getattr(nl, "name", ""))) else 1
        _torch_prepare_fp8_linear_cache(
            out,
            nl.int_indices,
            nl.fp_indices,
            self.cache,
            reuse_count=reuse_count,
        )
        if self.cache is not None:
            self.cache.ft_fp8_fallback_hits = int(getattr(self.cache, "ft_fp8_fallback_hits", 0)) + 1
        return out
