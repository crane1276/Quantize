"""
W4A8O16:
- W4: main weight stored as packed int4 + per-out-channel scale
- A8: main activation quantized to float8 (e4m3fn) at runtime
- O16: outlier channels kept/accumulated in fp16
"""

from __future__ import annotations

import importlib
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


def _mixlib():
    return importlib.import_module("mixlib")


def _two_compl(x: Tensor, bits: int) -> Tensor:
    return torch.where(x < 0, 2**bits + x, x)


def _pack_to_i4(x: Tensor) -> Tensor:
    x_i8 = _two_compl(x.to(dtype=torch.int8), 4).to(torch.uint8)
    return x_i8[:, 0::2] | (x_i8[:, 1::2] << 4)


class W4A8O16Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool, fp_features_num: int):
        super().__init__()
        if in_features % 2 != 0:
            raise ValueError("W4A8O16Linear: in_features must be even for int4 packing")
        if fp_features_num <= 0:
            raise ValueError("W4A8O16Linear: fp_features_num must be > 0")
        self.in_features = in_features
        self.out_features = out_features
        self.fp_features_num = fp_features_num
        self.register_buffer("q_weight", torch.empty((out_features, in_features // 2), dtype=torch.uint8))
        self.register_buffer("scale_col", torch.empty((1, out_features), dtype=torch.float16))
        self.register_buffer("ind", torch.empty(fp_features_num, dtype=torch.int32))
        self.register_buffer("fp_indices", torch.empty(fp_features_num, dtype=torch.long))
        self.register_buffer("int_indices", torch.empty(0, dtype=torch.long))
        self.register_buffer("weight_cache", torch.empty((out_features, fp_features_num), dtype=torch.float16))
        self.register_buffer("main_weight_fp8", torch.empty(0, dtype=torch.float8_e4m3fn))
        self.register_buffer("main_weight_scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("fp_weight_t", torch.empty(0, dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None
        self._mixlib_fp8_fn = None
        self._mixlib_fp8_fused_fn = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, fp_indices: Optional[Tensor]) -> "W4A8O16Linear":
        if fp_indices is None or fp_indices.numel() == 0:
            raise ValueError("W4A8O16Linear requires non-empty fp_indices (O16 branch)")
        dev = linear.weight.device
        fp_indices = fp_indices.to(device=dev, dtype=torch.long).sort()[0]
        full_idx = torch.arange(linear.in_features, device=dev)
        int_indices = full_idx[~torch.isin(full_idx, fp_indices)]

        mod = cls(
            linear.in_features,
            linear.out_features,
            linear.bias is not None,
            int(fp_indices.numel()),
        ).to(dev)
        mod.fp_indices.copy_(fp_indices)
        mod.int_indices = int_indices.long()
        mod.ind.copy_(fp_indices.to(torch.int32))

        tmp = linear.weight.data.float().to(dev)
        mod.weight_cache.copy_(tmp[:, fp_indices].to(torch.float16))
        tmp[:, fp_indices] = 0
        scale = (torch.max(torch.abs(tmp), dim=1)[0].unsqueeze(1) / 10.0).to(torch.float16).reshape(
            (1, linear.out_features)
        )
        mod.scale_col.copy_(scale)
        tmp = tmp / mod.scale_col.T
        tmp_q = torch.clamp(tmp.round(), -8, 7)
        mod.q_weight.copy_(_pack_to_i4(tmp_q.to(torch.int8).cpu()).to(dev))
        # Prebuild FP8 main weights offline-equivalent to int4 dequantized main path.
        w_main_deq_full = (tmp_q * mod.scale_col.T).to(torch.float16)
        w_main_deq = torch.index_select(w_main_deq_full, dim=1, index=mod.int_indices)
        max_abs = torch.max(torch.abs(w_main_deq)).float().clamp_min(1e-8)
        w_scale = max_abs / 448.0
        mod.main_weight_fp8 = (w_main_deq / w_scale).to(torch.float8_e4m3fn).contiguous()
        mod.main_weight_scale.copy_(w_scale.reshape(1))
        mod.fp_weight_t = mod.weight_cache.t().contiguous()
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.data.to(torch.float16).to(dev))
        return mod

    def _build_main_weight_fp8(self) -> Tensor:
        if self.main_weight_fp8.numel() != 0:
            return self.main_weight_fp8
        mixlib = _mixlib()
        w_int = mixlib.unpack_int4_to_fp16(self.q_weight, self.int_indices.to(torch.int32))
        w_main = w_int * self.scale_col.T.to(w_int.dtype)
        max_abs = torch.max(torch.abs(w_main)).float().clamp_min(1e-8)
        w_scale = max_abs / 448.0
        w_fp8 = (w_main / w_scale).to(torch.float8_e4m3fn).contiguous()
        self.main_weight_fp8 = w_fp8
        self.main_weight_scale.copy_(w_scale.reshape(1))
        return self.main_weight_fp8

    def compact_runtime_storage(self) -> None:
        """
        Keep only runtime-required tensors:
        - main_weight_fp8/main_weight_scale for FP8 main GEMM
        - weight_cache/fp_weight_t for O16 outlier branch
        Drop int4 packed storage to reduce VRAM residency.
        """
        _ = self._build_main_weight_fp8()
        if self.q_weight.numel() != 0:
            self.q_weight = torch.empty(0, device=self.main_weight_fp8.device, dtype=torch.uint8)

    def _mixlib_fp8_main_gemm(self, x_fp8: Tensor, x_scale: Tensor) -> Tensor:
        fn = self._mixlib_fp8_fn
        if fn is None:
            fn = getattr(_mixlib(), "fp8_gemm_forward", None)
            self._mixlib_fp8_fn = fn
        if fn is None:
            raise RuntimeError("mixlib has no fp8_gemm_forward; rebuild mixlib")
        return fn(x_fp8, self._build_main_weight_fp8(), x_scale.reshape(1), self.main_weight_scale.reshape(1))

    def _mixlib_fp8_main_gemm_fused(self, x_fp8: Tensor, x_scale: Tensor, x_fp: Tensor | None) -> Tensor:
        fn = self._mixlib_fp8_fused_fn
        if fn is None:
            fn = getattr(_mixlib(), "fp8_gemm_forward_fused", None)
            self._mixlib_fp8_fused_fn = fn
        if fn is None:
            out = self._mixlib_fp8_main_gemm(x_fp8, x_scale)
            if x_fp is not None and x_fp.numel() > 0:
                fp_w_t = self.fp_weight_t if self.fp_weight_t.numel() > 0 else self.weight_cache.t().contiguous()
                self.fp_weight_t = fp_w_t
                fp_w_for_x = fp_w_t if fp_w_t.dtype == x_fp.dtype else fp_w_t.to(x_fp.dtype)
                out = torch.addmm(out, x_fp, fp_w_for_x, beta=1.0, alpha=1.0)
            if self.bias is not None:
                out = out + self.bias
            return out
        fp_w_t = self.fp_weight_t if self.fp_weight_t.numel() > 0 else self.weight_cache.t().contiguous()
        self.fp_weight_t = fp_w_t
        x_fp_arg = x_fp if (x_fp is not None and x_fp.numel() > 0) else torch.empty(
            0, 0, device=x_fp8.device, dtype=torch.float16
        )
        bias_arg = self.bias if self.bias is not None else torch.empty(0, device=x_fp8.device, dtype=torch.float16)
        return fn(
            x_fp8,
            self._build_main_weight_fp8(),
            x_scale.reshape(1),
            self.main_weight_scale.reshape(1),
            x_fp_arg,
            fp_w_t,
            bias_arg,
        )

    def forward(self, x: Tensor, cache=None, unfused: bool = False) -> Tensor:
        _ = (cache, unfused)
        x_shape = x.shape
        x2 = x.reshape(-1, x_shape[-1]) if x.dim() > 2 else x
        x_main = torch.index_select(x2, dim=1, index=self.int_indices)
        x_fp = torch.index_select(x2, dim=1, index=self.fp_indices)

        x_scale = torch.max(torch.abs(x_main)).float().clamp_min(1e-8) / 448.0
        x_main_fp8 = (x_main / x_scale).to(torch.float8_e4m3fn)
        out = self._mixlib_fp8_main_gemm_fused(x_main_fp8, x_scale, x_fp)
        if x.dim() > 2:
            return out.reshape(*x_shape[:-1], self.out_features)
        return out


def dense_fp16_from_w4a8o16(m: W4A8O16Linear) -> Tensor:
    w = torch.zeros(m.out_features, m.in_features, dtype=torch.float16, device=m.q_weight.device)
    w_int = (m._build_main_weight_fp8().float() * m.main_weight_scale).to(torch.float16)
    w[:, m.int_indices] = w_int
    w[:, m.fp_indices] = m.weight_cache.to(w.dtype)
    return w

