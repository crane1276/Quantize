"""MixQ W4A8-FP4 linear layer.

与 W8A8-FP8（``FP8Linear``）对齐的 MixQ 数据流：

- 离群列：由 ``act_scales`` top-k 选出的 ``fp_indices``，权重与激活走 FP16 旁路；
- 主通道：权重 FP4 e2m1 packed，激活运行时经 DeepGEMM 工具链 cast 为 FP8；
- 主 GEMM：优先 ``deep_gemm.fp8_fp4_gemm_nt``。

仅当 ``MIXQ_W4A8_FP4_ALLOW_FALLBACK=1`` 时使用慢速反量化 + ``F.linear`` 做 correctness 调试。
"""

from __future__ import annotations

import importlib
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


_DEEP_GEMM_MOD = None
_DEEP_GEMM_PER_TOKEN_CAST = None


def _deep_gemm_objs() -> tuple[Any, Any, Any]:
    global _DEEP_GEMM_MOD, _DEEP_GEMM_PER_TOKEN_CAST
    if _DEEP_GEMM_MOD is None:
        _DEEP_GEMM_MOD = importlib.import_module("deep_gemm")
    fp8_fp4 = getattr(_DEEP_GEMM_MOD, "fp8_fp4_gemm_nt", None)
    if fp8_fp4 is None:
        fp8_fp4 = getattr(getattr(_DEEP_GEMM_MOD, "_C", object()), "fp8_fp4_gemm_nt", None)
    if fp8_fp4 is None:
        raise RuntimeError(
            "W4A8FP4Linear requires deep_gemm.fp8_fp4_gemm_nt. "
            "Install a DeepGEMM build with FP8xFP4/NVFP4 support, or set "
            "MIXQ_W4A8_FP4_ALLOW_FALLBACK=1 for slow correctness-only fallback."
        )
    if _DEEP_GEMM_PER_TOKEN_CAST is None:
        utils = importlib.import_module("deep_gemm.utils")
        _DEEP_GEMM_PER_TOKEN_CAST = getattr(utils, "per_token_cast_to_fp8")
    return _DEEP_GEMM_MOD, _DEEP_GEMM_PER_TOKEN_CAST, fp8_fp4


def _fp4_e2m1_codebook(device: torch.device | None = None) -> torch.Tensor:
    # Unsigned e2m1 magnitudes plus sign bit. Values follow the common e2m1
    # finite set used for software quantization; backend-specific packed layout
    # may be consumed directly by DeepGEMM builds that expose fp8_fp4_gemm_nt.
    vals = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=device,
    )
    return torch.cat([vals, -vals], dim=0)


def _pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    if codes.shape[1] % 2 != 0:
        codes = F.pad(codes, (0, 1), value=0)
    codes_u8 = codes.to(torch.uint8)
    return codes_u8[:, 0::2] | (codes_u8[:, 1::2] << 4)


def _unpack_nibbles(packed: torch.Tensor, width: int) -> torch.Tensor:
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    codes = torch.empty((packed.shape[0], packed.shape[1] * 2), device=packed.device, dtype=torch.long)
    codes[:, 0::2] = low.to(torch.long)
    codes[:, 1::2] = high.to(torch.long)
    return codes[:, :width]


def quantize_fp4_e2m1(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[out, in]`` weight to packed e2m1 nibbles plus scalar scale."""
    max_abs = torch.max(torch.abs(weight)).float().clamp_min(1e-8)
    scale = (max_abs / 6.0).reshape(1)
    normalized = (weight.float() / scale).clamp(-6.0, 6.0)
    codebook = _fp4_e2m1_codebook(weight.device)
    codes = torch.argmin(torch.abs(normalized.unsqueeze(-1) - codebook), dim=-1).to(torch.uint8)
    return _pack_nibbles(codes), scale.float()


def dequantize_fp4_e2m1(packed: torch.Tensor, scale: torch.Tensor, width: int) -> torch.Tensor:
    codes = _unpack_nibbles(packed, width)
    codebook = _fp4_e2m1_codebook(packed.device).to(torch.float16)
    return codebook[codes].to(torch.float16) * scale.to(device=packed.device, dtype=torch.float16)


class W4A8FP4Linear(nn.Module):
    """FP4 e2m1 main weight + FP8 activation + FP16 outlier columns."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fp_features_num = 0
        self.int_features_num = in_features
        self.register_buffer("weight_fp4_packed", torch.empty((out_features, (in_features + 1) // 2), dtype=torch.uint8))
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("int_indices", torch.arange(in_features, dtype=torch.long))
        self.register_buffer("fp_indices", torch.tensor([], dtype=torch.long))
        self.register_buffer("fp_weight", torch.empty(0, dtype=torch.float16))
        self.register_buffer("fp_weight_t", torch.empty(0, dtype=torch.float16))
        self.register_buffer("fp8_fp4_gemm_hits", torch.zeros(1, dtype=torch.long))
        self.register_buffer("fallback_hits", torch.zeros(1, dtype=torch.long))
        self.register_buffer("_empty_fp16_vec", torch.empty(0, dtype=torch.float16))
        self.enable_stats = os.getenv("MIXQ_FP4_STATS", "0") == "1"
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, fp_indices: torch.Tensor | None = None) -> "W4A8FP4Linear":
        dev = linear.weight.device
        full_idx = torch.arange(linear.in_features, device=dev)
        if fp_indices is None:
            fp_indices = torch.tensor([], device=dev, dtype=full_idx.dtype)
        else:
            fp_indices = fp_indices.to(device=dev, dtype=full_idx.dtype)
        int_indices = full_idx[~torch.isin(full_idx, fp_indices)]

        mod = cls(linear.in_features, linear.out_features, linear.bias is not None).to(dev)
        mod.fp_features_num = int(fp_indices.numel())
        mod.int_features_num = int(int_indices.numel())
        mod.int_indices = int_indices
        mod.fp_indices = fp_indices
        if mod.fp_features_num > 0:
            mod.fp_weight = linear.weight.data[:, fp_indices].to(torch.float16).to(dev)
            mod.fp_weight_t = mod.fp_weight.t().contiguous()

        w_main = linear.weight.data[:, int_indices].float().contiguous().to(dev)
        packed, scale = quantize_fp4_e2m1(w_main)
        mod.weight_fp4_packed = packed.contiguous()
        mod.weight_scale.copy_(scale.to(dev))
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.data.to(torch.float16).to(dev))
        return mod

    def _select_main_inputs(self, x2: torch.Tensor) -> torch.Tensor:
        if self.fp_features_num <= 0:
            return x2
        return torch.index_select(x2, dim=1, index=self.int_indices)

    def _select_fp_inputs(self, x2: torch.Tensor) -> torch.Tensor | None:
        if self.fp_features_num <= 0:
            return None
        return torch.index_select(x2, dim=1, index=self.fp_indices)

    def _deepgemm_fp8_fp4(self, x_main: torch.Tensor) -> torch.Tensor:
        _, per_token_cast_to_fp8, fp8_fp4_gemm_nt = _deep_gemm_objs()
        try:
            x_fp8, x_sf = per_token_cast_to_fp8(x_main, use_ue8m0=False, gran_k=128)
        except Exception:
            x_fp8, x_sf = per_token_cast_to_fp8(x_main.to(torch.bfloat16), use_ue8m0=False, gran_k=128)

        out = torch.empty((x_main.shape[0], self.out_features), device=x_main.device, dtype=torch.bfloat16)
        w_arg = (self.weight_fp4_packed, self.weight_scale)
        a_arg = (x_fp8, x_sf)
        # DeepGEMM FP8xFP4 APIs have changed across internal builds. Try the
        # common tuple form first, then a positional form.
        try:
            fp8_fp4_gemm_nt(a_arg, w_arg, out, c=None)
        except TypeError:
            fp8_fp4_gemm_nt((x_fp8, x_sf), self.weight_fp4_packed, self.weight_scale, out)
        if self.enable_stats:
            self.fp8_fp4_gemm_hits.add_(1)
        return out.to(torch.float16)

    def _fallback_main(self, x_main: torch.Tensor) -> torch.Tensor:
        if os.getenv("MIXQ_W4A8_FP4_ALLOW_FALLBACK", "0") == "0":
            # Trigger the backend availability error.
            return self._deepgemm_fp8_fp4(x_main)
        if self.enable_stats:
            self.fallback_hits.add_(1)
        w = dequantize_fp4_e2m1(self.weight_fp4_packed, self.weight_scale, self.int_features_num)
        return torch.nn.functional.linear(x_main.to(torch.float16), w.to(torch.float16), None)

    def forward(self, x: torch.Tensor, cache=None, unfused: bool = False) -> torch.Tensor:
        _ = (cache, unfused)
        x_shape = x.shape
        x2 = x.reshape(-1, x_shape[-1]) if x.dim() > 2 else x
        x_main = self._select_main_inputs(x2)
        x_fp = self._select_fp_inputs(x2)
        try:
            out = self._deepgemm_fp8_fp4(x_main)
        except Exception:
            if os.getenv("MIXQ_W4A8_FP4_ALLOW_FALLBACK", "0") == "0":
                raise
            out = self._fallback_main(x_main)
        if self.fp_features_num > 0 and x_fp is not None:
            fp_w_t = self.fp_weight_t if self.fp_weight_t.numel() > 0 else self.fp_weight.t().contiguous()
            self.fp_weight_t = fp_w_t
            fp_w_for_x = fp_w_t if fp_w_t.dtype == x_fp.dtype else fp_w_t.to(x_fp.dtype)
            out = torch.addmm(out, x_fp, fp_w_for_x, beta=1.0, alpha=1.0)
        if self.bias is not None:
            out = out + self.bias
        if x.dim() > 2:
            return out.reshape(*x_shape[:-1], self.out_features)
        return out
