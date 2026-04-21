import torch


class WindowedCacheFP8:
    """Parallel FP8 KV cache that stores K/V in compressed form."""

    def __init__(self, cache_v_shape, cache_k_shape, device, kv_dtype: str = "fp8"):
        self.kv_dtype = kv_dtype
        self.v_scale = torch.tensor(1.0, device=device, dtype=torch.float32)
        self.k_scale = torch.tensor(1.0, device=device, dtype=torch.float32)

        if kv_dtype == "fp8":
            self.v = torch.zeros(cache_v_shape, device=device, dtype=torch.float8_e4m3fn)
            self.k = torch.zeros(cache_k_shape, device=device, dtype=torch.float8_e4m3fn)
        elif kv_dtype == "bf16":
            self.v = torch.zeros(cache_v_shape, device=device, dtype=torch.bfloat16)
            self.k = torch.zeros(cache_k_shape, device=device, dtype=torch.bfloat16)
        else:
            self.v = torch.zeros(cache_v_shape, device=device, dtype=torch.float16)
            self.k = torch.zeros(cache_k_shape, device=device, dtype=torch.float16)

    def _to_store(self, x: torch.Tensor, is_v: bool):
        if self.kv_dtype != "fp8":
            return x.to(self.v.dtype if is_v else self.k.dtype)
        scale = x.abs().max().clamp_min(1e-8) / 448.0
        q = (x / scale).to(torch.float8_e4m3fn)
        if is_v:
            self.v_scale = scale.float()
        else:
            self.k_scale = scale.float()
        return q

    def _to_compute(self, x: torch.Tensor, is_v: bool):
        if self.kv_dtype != "fp8":
            return x.to(torch.float16)
        scale = self.v_scale if is_v else self.k_scale
        return (x.float() * scale).to(torch.float16)

    def update_kv(self, values_store, keys_store, batch_size, start_pos, seqlen):
        self.v[:batch_size, :, start_pos : start_pos + seqlen, :] = self._to_store(values_store, True)
        self.k[:batch_size, :, :, start_pos : start_pos + seqlen, :] = self._to_store(keys_store, False)

    def get_kv(self, batch_size, start_pos, seqlen, head_dim):
        xv = self.v[:batch_size, :, : start_pos + seqlen, :].transpose(1, 2).contiguous()
        xk = self.k[:batch_size, :, :, : start_pos + seqlen, :].transpose(2, 3).contiguous()
        xk = xk.reshape(xk.shape[:-2] + (head_dim,)).transpose(1, 2).contiguous()
        return self._to_compute(xv, True), self._to_compute(xk, False)
