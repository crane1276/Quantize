"""
纯 FP8 基线 Linear：整权重 per-tensor 动态范围 FP8（e4m3fn），无离群列、无 MixQ 主/旁路拆分。

前向：激活按 tensor 的 absmax 动态量化到 FP8；优先 ``torch._scaled_mm``，失败则回退到
FP16 反量化权重上的 ``F.linear``（数值仍一致为「FP8 权重 + 动态 FP8 激活」语义，仅算子不同）。
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _quantize_fp8_per_tensor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_absmax = torch.max(torch.abs(x)).float().clamp_min(1e-8)
    scale = x_absmax / 448.0
    inv = 448.0 / x_absmax
    x_fp8 = (x * inv).to(torch.float8_e4m3fn)
    return x_fp8, scale.reshape(1)


def _quantize_weight_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    max_abs = torch.max(torch.abs(w)).float().clamp_min(1e-8)
    scale = max_abs / 448.0
    w_fp8 = (w / scale).to(torch.float8_e4m3fn)
    return w_fp8, scale.reshape(1)


class PureFP8Linear(nn.Module):
    """(out, in) 权重全量 FP8 + 标量 scale；无 fp_indices / 无 mixlib。"""

    def __init__(self, in_features: int, out_features: int, bias: bool):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_fp8", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "PureFP8Linear":
        dev = linear.weight.device
        mod = cls(linear.in_features, linear.out_features, linear.bias is not None).to(dev)
        w_fp8, w_scale = _quantize_weight_fp8(linear.weight.data.float())
        mod.weight_fp8.copy_(w_fp8)
        mod.weight_scale.copy_(w_scale.to(dev))
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.data.to(torch.float16).to(dev))
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x2 = x.reshape(-1, self.in_features)
        x_fp8, x_scale = _quantize_fp8_per_tensor(x2)

        use_mm = hasattr(torch, "_scaled_mm") and x2.is_cuda and (self.in_features % 16 == 0) and (self.out_features % 16 == 0)
        if use_mm:
            try:
                w_t = self.weight_fp8.t().contiguous()
                out = torch._scaled_mm(
                    x_fp8.contiguous(),
                    w_t,
                    x_scale.to(device=x_fp8.device, dtype=torch.float32),
                    self.weight_scale.to(device=x_fp8.device, dtype=torch.float32),
                    bias=self.bias,
                    out_dtype=torch.float16,
                )
                y = out[0] if isinstance(out, tuple) else out
            except Exception:
                x_dq = (x_fp8.float() * x_scale).to(torch.float16)
                w_dq = (self.weight_fp8.float() * self.weight_scale).to(torch.float16)
                y = x_dq @ w_dq.t()
                if self.bias is not None:
                    y = y + self.bias
        else:
            x_dq = (x_fp8.float() * x_scale).to(torch.float16)
            w_dq = (self.weight_fp8.float() * self.weight_scale).to(torch.float16)
            y = x_dq @ w_dq.t()
            if self.bias is not None:
                y = y + self.bias

        if x.dim() > 2:
            return y.reshape(*x_shape[:-1], self.out_features)
        return y
