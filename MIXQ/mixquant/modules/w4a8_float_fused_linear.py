"""Llama 图级融合：QKV 与 gate+up，与 FP8 fused 结构一致，底层为 W4A8FloatLinear。"""

import torch
import torch.nn as nn

from mixquant.modules.w4a8_float_linear import W4A8FloatLinear, dense_fp16_from_w4a8_float


class W4A8FloatQKVLinear(W4A8FloatLinear):
    @classmethod
    def from_three(cls, q: W4A8FloatLinear, k: W4A8FloatLinear, v: W4A8FloatLinear) -> "W4A8FloatQKVLinear":
        if q.in_features != k.in_features or q.in_features != v.in_features:
            raise ValueError("Q/K/V in_features must match for fusion")
        dev = q.q_weight.device
        Wq, Wk, Wv = dense_fp16_from_w4a8_float(q), dense_fp16_from_w4a8_float(k), dense_fp16_from_w4a8_float(v)
        W = torch.cat([Wq, Wk, Wv], dim=0).float()
        out_total = W.shape[0]
        in_features = q.in_features
        has_bias = q.bias is not None and k.bias is not None and v.bias is not None
        lin = nn.Linear(in_features, out_total, bias=has_bias).to(dev)
        lin.weight.data.copy_(W)
        if has_bias:
            lin.bias.data.copy_(torch.cat([q.bias.float(), k.bias.float(), v.bias.float()], dim=0))
        fp_u = torch.unique(torch.cat([q.fp_indices, k.fp_indices, v.fp_indices]))
        if fp_u.numel() == 0:
            raise ValueError("W4A8FloatQKVLinear.from_three: union of fp_indices is empty")
        return cls.from_linear(lin, fp_indices=fp_u)


class W4A8FloatGateUpLinear(W4A8FloatLinear):
    @classmethod
    def from_two(cls, gate: W4A8FloatLinear, up: W4A8FloatLinear) -> "W4A8FloatGateUpLinear":
        if gate.in_features != up.in_features:
            raise ValueError("gate/up in_features must match")
        dev = gate.q_weight.device
        Wg, Wu = dense_fp16_from_w4a8_float(gate), dense_fp16_from_w4a8_float(up)
        W = torch.cat([Wg, Wu], dim=0).float()
        out_total = W.shape[0]
        in_features = gate.in_features
        has_bias = gate.bias is not None and up.bias is not None
        lin = nn.Linear(in_features, out_total, bias=has_bias).to(dev)
        lin.weight.data.copy_(W)
        if has_bias:
            lin.bias.data.copy_(torch.cat([gate.bias.float(), up.bias.float()], dim=0))
        fp_u = torch.unique(torch.cat([gate.fp_indices, up.fp_indices]))
        if fp_u.numel() == 0:
            raise ValueError("W4A8FloatGateUpLinear.from_two: union of fp_indices is empty")
        return cls.from_linear(lin, fp_indices=fp_u)


class W4A8FloatMixLlamaMLP(nn.Module):
    def __init__(self, gate_up: W4A8FloatGateUpLinear, down_proj: W4A8FloatLinear):
        super().__init__()
        self.gate_up = gate_up
        self.down_proj_ = down_proj
        self.intermediate_size = gate_up.out_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up(x)
        g, u = gu.split(self.intermediate_size, dim=-1)
        return self.down_proj_(torch.nn.functional.silu(g) * u)
