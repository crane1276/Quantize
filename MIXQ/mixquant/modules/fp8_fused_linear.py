"""FP8 graph-level fusion: QKV and gate+up single matmul (no mixlib)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mixquant.modules.fp8_linear import FP8Linear


def _dense_fp16_from_fp8linear(m: FP8Linear) -> torch.Tensor:
    """Reconstruct full fp16 weight [out, in] from FP8Linear buffers."""
    if m.weight_fp8_main.numel() > 0:
        out_features = m.weight_fp8_main.shape[0]
        w = torch.zeros(
            (out_features, m.in_features),
            device=m.weight_fp8_main.device,
            dtype=torch.float16,
        )
        w[:, m.int_indices] = (m.weight_fp8_main.float() * m.weight_scale).to(torch.float16)
    else:
        w = (m.weight_fp8.float() * m.weight_scale).to(torch.float16)
    if m.fp_features_num > 0:
        w = w.clone()
        w[:, m.fp_indices] = m.fp_weight.to(w.dtype)
    return w


class FP8QKVLinear(FP8Linear):
    """One FP8 matmul for Q||K||V; same numerics as three FP8Linears with union outlier columns."""

    @classmethod
    def from_three_fp8(cls, q: FP8Linear, k: FP8Linear, v: FP8Linear) -> "FP8QKVLinear":
        if q.in_features != k.in_features or q.in_features != v.in_features:
            raise ValueError("Q/K/V in_features must match for fusion")
        dev = q.weight_fp8.device
        Wq, Wk, Wv = _dense_fp16_from_fp8linear(q), _dense_fp16_from_fp8linear(k), _dense_fp16_from_fp8linear(v)
        W = torch.cat([Wq, Wk, Wv], dim=0).float()
        out_total = W.shape[0]
        in_features = q.in_features
        has_bias = q.bias is not None and k.bias is not None and v.bias is not None
        lin = nn.Linear(in_features, out_total, bias=has_bias).to(dev)
        lin.weight.data.copy_(W)
        if has_bias:
            lin.bias.data.copy_(
                torch.cat([q.bias.float(), k.bias.float(), v.bias.float()], dim=0)
            )
        fp_u = torch.unique(torch.cat([q.fp_indices, k.fp_indices, v.fp_indices]))
        fp_arg = fp_u if fp_u.numel() > 0 else None
        mod = cls.from_linear(lin, fp_indices=fp_arg, use_scaled_mm=q.use_scaled_mm)
        return mod


class FP8GateUpLinear(FP8Linear):
    """One FP8 matmul for gate||up (Llama MLP)."""

    @classmethod
    def from_two_fp8(cls, gate: FP8Linear, up: FP8Linear) -> "FP8GateUpLinear":
        if gate.in_features != up.in_features:
            raise ValueError("gate/up in_features must match")
        dev = gate.weight_fp8.device
        Wg, Wu = _dense_fp16_from_fp8linear(gate), _dense_fp16_from_fp8linear(up)
        W = torch.cat([Wg, Wu], dim=0).float()
        out_total = W.shape[0]
        in_features = gate.in_features
        has_bias = gate.bias is not None and up.bias is not None
        lin = nn.Linear(in_features, out_total, bias=has_bias).to(dev)
        lin.weight.data.copy_(W)
        if has_bias:
            lin.bias.data.copy_(torch.cat([gate.bias.float(), up.bias.float()], dim=0))
        fp_u = torch.unique(torch.cat([gate.fp_indices, up.fp_indices]))
        fp_arg = fp_u if fp_u.numel() > 0 else None
        return cls.from_linear(lin, fp_indices=fp_arg, use_scaled_mm=gate.use_scaled_mm)


class FP8MixLlamaMLP(nn.Module):
    """SiLU(gate)*up then down; gate+up fused FP8 matmul."""

    def __init__(self, gate_up: FP8GateUpLinear, down_proj: FP8Linear):
        super().__init__()
        self.gate_up = gate_up
        self.down_proj_ = down_proj
        self.intermediate_size = gate_up.out_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up(x)
        g, u = gu.split(self.intermediate_size, dim=-1)
        return self.down_proj_(F.silu(g) * u)
