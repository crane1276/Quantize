"""
W4A8 float 路线（与 W8A8 FP8 fused 平行）：主通道 MIX int4 权 + 固定离群 FP16 列，
前向使用 mixlib ExtractOutliers / FindRowScale(bit=4) / int4FusedDequantize（与 MixLinear_GEMM bit=4 一致）。
"""

from __future__ import annotations

import importlib
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


def _two_compl(x: Tensor, bits: int) -> Tensor:
    return torch.where(x < 0, 2**bits + x, x)


def _pack_to_i4(X: Tensor) -> Tensor:
    X_i8 = _two_compl(X.to(dtype=torch.int8), 4).to(torch.uint8)
    X_i4 = X_i8[:, 0::2] | (X_i8[:, 1::2] << 4)
    return X_i4


def _mixlib():
    return importlib.import_module("mixlib")


class W4A8FloatLinear(nn.Module):
    """MIXQ W4 主通道 + FP16 离群列；激活侧为 int4 路径的 per-row scale（A8 口径与 INT4 MIX 一致）。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool,
        fp_features_num: int,
    ):
        super().__init__()
        if in_features % 2 != 0:
            raise ValueError("W4A8FloatLinear: in_features must be even for int4 packing")
        if fp_features_num <= 0:
            raise ValueError("W4A8FloatLinear: fp_features_num must be > 0")
        self.in_features = in_features
        self.out_features = out_features
        self.fp_features_num = fp_features_num
        self.register_buffer("q_weight", torch.empty((out_features, in_features // 2), dtype=torch.uint8))
        self.register_buffer("scale_col", torch.empty((1, out_features), dtype=torch.float16))
        self.register_buffer("ind", torch.empty(fp_features_num, dtype=torch.int32))
        self.register_buffer("fp_indices", torch.empty(fp_features_num, dtype=torch.long))
        self.register_buffer(
            "weight_cache", torch.empty((out_features, fp_features_num), dtype=torch.float16)
        )
        self.register_buffer("_x_scale_buf", torch.zeros(4096, 1, dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, fp_indices: Optional[Tensor]):
        if fp_indices is None or fp_indices.numel() == 0:
            raise ValueError("W4A8FloatLinear: int4 MIX path requires fp_features > 0 (outlier columns)")
        dev = linear.weight.device
        fp_indices = fp_indices.to(device=dev, dtype=torch.long).sort()[0]
        full_idx = torch.arange(linear.in_features, device=dev)
        int_indices = full_idx[~torch.isin(full_idx, fp_indices)]

        mod = cls(
            linear.in_features,
            linear.out_features,
            linear.bias is not None,
            fp_features_num=int(fp_indices.numel()),
        ).to(dev)
        mod.fp_indices.copy_(fp_indices)
        mod.register_buffer("int_indices", int_indices.long().clone())
        mod.ind.copy_(fp_indices.to(torch.int32))

        tmp = linear.weight.data.float().to(dev)
        mod.weight_cache.copy_(tmp[:, fp_indices].to(torch.float16))
        tmp[:, fp_indices] = 0
        scale = (torch.max(torch.abs(tmp), dim=1)[0].unsqueeze(1) / 10.0).to(torch.float16).reshape(
            (1, linear.out_features)
        )
        mod.scale_col.copy_(scale)
        tmp = tmp / mod.scale_col.T
        tmp = torch.clamp(tmp.round(), -8, 7)
        packed = _pack_to_i4(tmp.to(torch.int8).cpu()).to(dev)
        mod.q_weight.copy_(packed)
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.data.to(torch.float16).to(dev))
        return mod

    def _ensure_x_scale_rows(self, rows: int, device: torch.device) -> Tensor:
        if self._x_scale_buf.shape[0] < rows:
            self._x_scale_buf = torch.zeros(
                rows + 1024, 1, dtype=torch.float16, device=device, requires_grad=False
            )
        return self._x_scale_buf[:rows]

    def forward(self, x: Tensor, cache=None, unfused: bool = False) -> Tensor:
        _ = (cache, unfused)
        x_shape = x.shape
        x2 = x.reshape(-1, x_shape[-1]).contiguous()
        m = x2.shape[0]
        mixlib = _mixlib()
        x_scale = self._ensure_x_scale_rows(m, x2.device)
        inputs = x2
        activation_outliers = mixlib.ExtractOutliersAndSetToZeros(self.ind, inputs)
        q_xcache = mixlib.FindRowScale(inputs, x_scale, m, self.in_features, 4)
        outliers_fp16 = torch.mm(activation_outliers, self.weight_cache.T)
        y1 = mixlib.int4FusedDequantize(
            q_xcache,
            self.q_weight,
            x_scale,
            self.scale_col,
            outliers_fp16,
            m,
            self.out_features,
            self.in_features // 2,
        )
        if self.bias is not None:
            y1 = y1 + self.bias
        if x.dim() > 2:
            return y1.reshape(*x_shape[:-1], self.out_features)
        return y1


def dense_fp16_from_w4a8_float(m: W4A8FloatLinear) -> Tensor:
    """从 int4 主通道 + FP16 离群列还原稠密 FP16 权重，供 QKV / gate-up 融合重建。"""
    mixlib = _mixlib()
    w = torch.zeros(m.out_features, m.in_features, dtype=torch.float16, device=m.q_weight.device)
    w_int = mixlib.unpack_int4_to_fp16(m.q_weight, m.int_indices.to(torch.int32))
    w_int = w_int * m.scale_col.T.to(w_int.dtype)
    w[:, m.int_indices] = w_int
    w[:, m.fp_indices] = m.weight_cache.to(w.dtype)
    return w
