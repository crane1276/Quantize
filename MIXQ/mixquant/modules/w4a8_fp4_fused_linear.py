"""W4A8-FP4 graph-level fusion: QKV and gate+up single FP8xFP4 matmul."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mixquant.modules.w4a8_fp4_linear import W4A8FP4Linear, dequantize_fp4_e2m1


def _dense_fp16_from_w4a8_fp4(m: W4A8FP4Linear) -> torch.Tensor:
    w = dequantize_fp4_e2m1(m.weight_fp4_packed, m.weight_scale, m.int_features_num)
    full = torch.zeros((m.out_features, m.in_features), dtype=torch.float16, device=w.device)
    full[:, m.int_indices] = w
    if m.fp_features_num > 0:
        full[:, m.fp_indices] = m.fp_weight.to(full.dtype)
    return full


class W4A8FP4QKVLinear(W4A8FP4Linear):
    """One FP8xFP4 matmul for Q||K||V with union outlier columns."""

    @classmethod
    def from_three_fp4(cls, q: W4A8FP4Linear, k: W4A8FP4Linear, v: W4A8FP4Linear) -> "W4A8FP4QKVLinear":
        if q.in_features != k.in_features or q.in_features != v.in_features:
            raise ValueError("Q/K/V in_features must match for W4A8-FP4 fusion")
        dev = q.weight_fp4_packed.device
        W = torch.cat(
            [
                _dense_fp16_from_w4a8_fp4(q),
                _dense_fp16_from_w4a8_fp4(k),
                _dense_fp16_from_w4a8_fp4(v),
            ],
            dim=0,
        ).float()
        has_bias = q.bias is not None and k.bias is not None and v.bias is not None
        lin = nn.Linear(q.in_features, W.shape[0], bias=has_bias).to(dev)
        lin.weight.data.copy_(W)
        if has_bias:
            lin.bias.data.copy_(torch.cat([q.bias.float(), k.bias.float(), v.bias.float()], dim=0))
        fp_u = torch.unique(torch.cat([q.fp_indices, k.fp_indices, v.fp_indices]))
        fp_arg = fp_u if fp_u.numel() > 0 else None
        return cls.from_linear(lin, fp_indices=fp_arg)


class W4A8FP4GateUpLinear(W4A8FP4Linear):
    """One FP8xFP4 matmul for gate||up."""

    @classmethod
    def from_two_fp4(cls, gate: W4A8FP4Linear, up: W4A8FP4Linear) -> "W4A8FP4GateUpLinear":
        if gate.in_features != up.in_features:
            raise ValueError("gate/up in_features must match for W4A8-FP4 fusion")
        dev = gate.weight_fp4_packed.device
        W = torch.cat([_dense_fp16_from_w4a8_fp4(gate), _dense_fp16_from_w4a8_fp4(up)], dim=0).float()
        has_bias = gate.bias is not None and up.bias is not None
        lin = nn.Linear(gate.in_features, W.shape[0], bias=has_bias).to(dev)
        lin.weight.data.copy_(W)
        if has_bias:
            lin.bias.data.copy_(torch.cat([gate.bias.float(), up.bias.float()], dim=0))
        fp_u = torch.unique(torch.cat([gate.fp_indices, up.fp_indices]))
        fp_arg = fp_u if fp_u.numel() > 0 else None
        return cls.from_linear(lin, fp_indices=fp_arg)


class W4A8FP4MixLlamaMLP(nn.Module):
    """SiLU(gate) * up then down; gate+up fused into one W4A8-FP4 linear."""

    def __init__(self, gate_up: W4A8FP4GateUpLinear, down_proj: W4A8FP4Linear):
        super().__init__()
        self.gate_up = gate_up
        self.down_proj_ = down_proj
        self.intermediate_size = gate_up.out_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up(x)
        g, u = gu.split(self.intermediate_size, dim=-1)
        return self.down_proj_(F.silu(g) * u)
