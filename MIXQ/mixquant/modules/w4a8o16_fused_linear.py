"""Llama graph fusion for W4A8O16 route."""

import torch
import torch.nn as nn

from mixquant.modules.w4a8o16_linear import W4A8O16Linear, dense_fp16_from_w4a8o16


class W4A8O16QKVLinear(W4A8O16Linear):
    @classmethod
    def from_three(cls, q: W4A8O16Linear, k: W4A8O16Linear, v: W4A8O16Linear) -> "W4A8O16QKVLinear":
        if q.in_features != k.in_features or q.in_features != v.in_features:
            raise ValueError("Q/K/V in_features must match for fusion")
        dev = q.q_weight.device
        W = torch.cat(
            [dense_fp16_from_w4a8o16(q), dense_fp16_from_w4a8o16(k), dense_fp16_from_w4a8o16(v)],
            dim=0,
        ).float()
        has_bias = q.bias is not None and k.bias is not None and v.bias is not None
        lin = nn.Linear(q.in_features, W.shape[0], bias=has_bias).to(dev)
        lin.weight.data.copy_(W)
        if has_bias:
            lin.bias.data.copy_(torch.cat([q.bias.float(), k.bias.float(), v.bias.float()], dim=0))
        fp_u = torch.unique(torch.cat([q.fp_indices, k.fp_indices, v.fp_indices]))
        return cls.from_linear(lin, fp_indices=fp_u)


class W4A8O16GateUpLinear(W4A8O16Linear):
    @classmethod
    def from_two(cls, gate: W4A8O16Linear, up: W4A8O16Linear) -> "W4A8O16GateUpLinear":
        if gate.in_features != up.in_features:
            raise ValueError("gate/up in_features must match")
        dev = gate.q_weight.device
        W = torch.cat([dense_fp16_from_w4a8o16(gate), dense_fp16_from_w4a8o16(up)], dim=0).float()
        has_bias = gate.bias is not None and up.bias is not None
        lin = nn.Linear(gate.in_features, W.shape[0], bias=has_bias).to(dev)
        lin.weight.data.copy_(W)
        if has_bias:
            lin.bias.data.copy_(torch.cat([gate.bias.float(), up.bias.float()], dim=0))
        fp_u = torch.unique(torch.cat([gate.fp_indices, up.fp_indices]))
        return cls.from_linear(lin, fp_indices=fp_u)


class W4A8O16MixLlamaMLP(nn.Module):
    def __init__(self, gate_up: W4A8O16GateUpLinear, down_proj: W4A8O16Linear):
        super().__init__()
        self.gate_up = gate_up
        self.down_proj_ = down_proj
        self.intermediate_size = gate_up.out_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up(x)
        g, u = gu.split(self.intermediate_size, dim=-1)
        return self.down_proj_(torch.nn.functional.silu(g) * u)

