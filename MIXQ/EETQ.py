import torch


def quant_weights(weight: torch.Tensor, dtype=torch.int8, transpose=False):
    if transpose:
        weight = weight.t().contiguous()
    maxv = torch.amax(torch.abs(weight), dim=1, keepdim=True).clamp_min(1e-6)
    scale = maxv / 127.0
    q = torch.clamp((weight / scale).round(), -128, 127).to(dtype).contiguous()
    return q, scale.squeeze(1).contiguous()


def preprocess_weights(weight: torch.Tensor):
    return weight.contiguous()


def w8_a16_gemm(x: torch.Tensor, q_weight: torch.Tensor, scale_col: torch.Tensor):
    # Fallback path for weight-only API compatibility.
    w = q_weight.to(torch.float16) * scale_col.to(torch.float16).view(1, -1)
    return x.to(torch.float16) @ w
