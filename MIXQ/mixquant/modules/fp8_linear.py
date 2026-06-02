import importlib
import os
import torch
import torch.nn as nn

_MIXLIB_MOD = None
_DEEP_GEMM_MOD = None
_DEEP_GEMM_PER_TOKEN_CAST = None
_DEEP_GEMM_PER_BLOCK_CAST = None


def _mixlib_mod():
    global _MIXLIB_MOD
    if _MIXLIB_MOD is None:
        _MIXLIB_MOD = importlib.import_module("mixlib")
    return _MIXLIB_MOD


def _deep_gemm_objs():
    global _DEEP_GEMM_MOD, _DEEP_GEMM_PER_TOKEN_CAST, _DEEP_GEMM_PER_BLOCK_CAST
    if _DEEP_GEMM_MOD is None:
        _DEEP_GEMM_MOD = importlib.import_module("deep_gemm")
    if _DEEP_GEMM_PER_TOKEN_CAST is None or _DEEP_GEMM_PER_BLOCK_CAST is None:
        utils = importlib.import_module("deep_gemm.utils")
        _DEEP_GEMM_PER_TOKEN_CAST = getattr(utils, "per_token_cast_to_fp8")
        _DEEP_GEMM_PER_BLOCK_CAST = getattr(utils, "per_block_cast_to_fp8")
    return _DEEP_GEMM_MOD, _DEEP_GEMM_PER_TOKEN_CAST, _DEEP_GEMM_PER_BLOCK_CAST


class FP8Linear(nn.Module):
    """FP8 mixed linear: FP8 main channels + FP16 outlier channels.

    When ``use_scaled_mm`` is True and running on CUDA, the main GEMM **only** goes through
    ``mixlib.fp8_gemm_forward`` (cuBLASLt FP8), same spirit as INT8 using mixlib — no ``torch._scaled_mm``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        use_scaled_mm: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fp_features_num = 0
        self.int_features_num = in_features
        self.use_scaled_mm = use_scaled_mm
        self.fp8_backend = os.getenv("MIXQ_FP8_BACKEND", "mixlib").strip().lower()
        self.register_buffer("weight_fp8", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_fp8_main", torch.empty(0, dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("dg_weight_fp8", torch.empty(0, dtype=torch.float8_e4m3fn))
        self.register_buffer("dg_weight_sf", torch.empty(0, dtype=torch.float32))
        self.register_buffer("int_indices", torch.arange(in_features, dtype=torch.long))
        self.register_buffer("fp_indices", torch.tensor([], dtype=torch.long))
        self.register_buffer("scaled_mm_hits", torch.zeros(1, dtype=torch.long))
        self.register_buffer("mixlib_fp8_gemm_hits", torch.zeros(1, dtype=torch.long))
        self.register_buffer("fallback_hits", torch.zeros(1, dtype=torch.long))
        self.register_buffer("weight_main_cache", torch.empty(0, dtype=torch.float16))
        self.register_buffer("fp_weight", torch.empty(0, dtype=torch.float16))
        self.register_buffer("fp_weight_t", torch.empty(0, dtype=torch.float16))
        self.register_buffer("_empty_fp16_vec", torch.empty(0, dtype=torch.float16))
        self.register_buffer("_empty_fp16_mat", torch.empty(0, 0, dtype=torch.float16))
        self.enable_stats = os.getenv("MIXQ_FP8_STATS", "0") == "1"
        self._mixlib_fp8_fn = None
        self._mixlib_fp8_fused_fn = None
        self._dg_accepts_fp16_input = None
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @staticmethod
    def _quantize_to_fp8(weight: torch.Tensor):
        max_abs = torch.max(torch.abs(weight)).clamp_min(1e-8)
        scale = max_abs / 448.0  # e4m3fn dynamic range approx
        w_scaled = (weight / scale).to(torch.float8_e4m3fn)
        return w_scaled, scale.float()

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        fp_indices: torch.Tensor = None,
        use_scaled_mm: bool = True,
    ):
        mod = cls(
            linear.in_features,
            linear.out_features,
            linear.bias is not None,
            use_scaled_mm=use_scaled_mm,
        )
        dev = linear.weight.device
        mod = mod.to(dev)

        full_idx = torch.arange(linear.in_features, device=dev)
        if fp_indices is None:
            fp_indices = torch.tensor([], device=dev, dtype=full_idx.dtype)
        else:
            fp_indices = fp_indices.to(device=dev, dtype=full_idx.dtype)
        int_indices = full_idx[~torch.isin(full_idx, fp_indices)]

        mod.fp_features_num = int(fp_indices.numel())
        mod.int_features_num = int(int_indices.numel())
        mod.int_indices = int_indices
        mod.fp_indices = fp_indices
        if mod.fp_features_num > 0:
            mod.fp_weight = linear.weight.data[:, fp_indices].to(torch.float16).to(dev)
            mod.fp_weight_t = mod.fp_weight.t().contiguous()

        w_main = linear.weight.data[:, int_indices].float().contiguous().to(dev)
        w_fp8, scale = cls._quantize_to_fp8(w_main)
        w_full = torch.zeros(
            (linear.out_features, linear.in_features),
            dtype=torch.float16,
            device=dev,
        )
        w_full[:, int_indices] = w_fp8.float().to(torch.float16)
        mod.weight_fp8.copy_(w_full.to(torch.float8_e4m3fn))
        mod.weight_fp8_main = w_fp8.contiguous()
        mod.weight_scale.copy_(scale.reshape(1).to(dev))
        if mod.fp8_backend == "deepgemm":
            try:
                _, _, per_block_cast_to_fp8 = _deep_gemm_objs()
                dg_w_fp8, dg_w_sf = per_block_cast_to_fp8(w_main.to(torch.bfloat16), use_ue8m0=False, gran_k=128)
                mod.dg_weight_fp8 = dg_w_fp8.contiguous()
                mod.dg_weight_sf = dg_w_sf.contiguous()
            except Exception:
                # Keep runtime functional by falling back to mixlib path.
                mod.fp8_backend = "mixlib"
        if not use_scaled_mm:
            mod.weight_main_cache = (mod.weight_fp8_main.float() * mod.weight_scale).to(torch.float16).contiguous()

        if linear.bias is not None:
            mod.bias.copy_(linear.bias.data.to(torch.float16).to(dev))
        return mod

    def _try_consume_ft_norm_cache(self, x2: torch.Tensor):
        """If FasterTransformerRMSNormFP8 filled mix_cache, reuse x_fp8 / scale (same numerics as below)."""
        mc = getattr(self, "mix_cache", None)
        if mc is None:
            return None
        x_fp8 = getattr(mc, "ft_x_fp8", None)
        if x_fp8 is None:
            return None
        expected_k = self.int_features_num if self.fp_features_num > 0 else x2.shape[1]
        if x_fp8.dim() != 2 or x_fp8.shape[0] != x2.shape[0] or x_fp8.shape[1] != expected_k:
            return None
        x_scale = mc.ft_x_scale
        x_out_fp_channels = getattr(mc, "ft_x_fp16_fp_channels", None)
        if x_out_fp_channels is None:
            x_full = getattr(mc, "ft_x_fp16_full", None)
            if x_full is None:
                return None
            x_out_fp_channels = x_full[:, self.fp_indices] if self.fp_features_num > 0 else None
        else:
            x_full = None
        mc.ft_x_fp8 = None
        mc.ft_x_scale = None
        if hasattr(mc, "ft_x_fp16_fp_channels"):
            mc.ft_x_fp16_fp_channels = None
        if hasattr(mc, "ft_x_fp16_full"):
            mc.ft_x_fp16_full = None
        if hasattr(mc, "ft_linear_out_shape"):
            delattr(mc, "ft_linear_out_shape")
        return x_fp8, x_scale, x_out_fp_channels

    def _mixlib_fp8_main_gemm(self, x_fp8: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        fn = self._mixlib_fp8_fn
        if fn is None:
            fn = getattr(_mixlib_mod(), "fp8_gemm_forward", None)
            self._mixlib_fp8_fn = fn
        if fn is None:
            raise RuntimeError(
                "FP8Linear: mixlib has no fp8_gemm_forward; rebuild/install mixlib from QComplier/quantkernel."
            )
        return fn(x_fp8, self._main_weight_fp8(), x_scale.reshape(1), self.weight_scale.reshape(1))

    def _mixlib_fp8_main_gemm_fused(
        self, x_fp8: torch.Tensor, x_scale: torch.Tensor, x_fp: torch.Tensor | None
    ) -> torch.Tensor:
        fn = self._mixlib_fp8_fused_fn
        if fn is None:
            fn = getattr(_mixlib_mod(), "fp8_gemm_forward_fused", None)
            self._mixlib_fp8_fused_fn = fn
        if fn is None:
            # Keep compatibility with older mixlib builds.
            out = self._mixlib_fp8_main_gemm(x_fp8, x_scale)
            if x_fp is not None and x_fp.numel() > 0:
                fp_w_t = self.fp_weight_t if self.fp_weight_t.numel() > 0 else self.fp_weight.t().contiguous()
                self.fp_weight_t = fp_w_t
                fp_w_for_x = fp_w_t if fp_w_t.dtype == x_fp.dtype else fp_w_t.to(x_fp.dtype)
                out = torch.addmm(out, x_fp, fp_w_for_x, beta=1.0, alpha=1.0)
            if self.bias is not None:
                out = out + self.bias
            return out
        fp_w_t = self.fp_weight_t if self.fp_weight_t.numel() > 0 else self.fp_weight.t().contiguous()
        self.fp_weight_t = fp_w_t
        x_fp_arg = x_fp if (x_fp is not None and x_fp.numel() > 0) else self._empty_fp16_mat
        bias_arg = self.bias if self.bias is not None else self._empty_fp16_vec
        return fn(
            x_fp8,
            self._main_weight_fp8(),
            x_scale.reshape(1),
            self.weight_scale.reshape(1),
            x_fp_arg,
            fp_w_t,
            bias_arg,
        )

    def _main_weight_fp8(self) -> torch.Tensor:
        if self.weight_fp8_main.numel() == 0:
            self.weight_fp8_main = self.weight_fp8[:, self.int_indices].contiguous()
        # Runtime path only needs compact main weight; drop full tensor to save VRAM.
        if self.weight_fp8.numel() != 0:
            self.weight_fp8 = torch.empty(0, device=self.weight_scale.device, dtype=torch.float8_e4m3fn)
        return self.weight_fp8_main

    def _deepgemm_main_gemm_fused(self, x_main: torch.Tensor, x_fp: torch.Tensor | None) -> torch.Tensor:
        deep_gemm, per_token_cast_to_fp8, _ = _deep_gemm_objs()
        x_for_cast = x_main
        if self._dg_accepts_fp16_input is not False:
            try:
                x_fp8, x_sf = per_token_cast_to_fp8(x_for_cast, use_ue8m0=False, gran_k=128)
                self._dg_accepts_fp16_input = True
            except Exception:
                self._dg_accepts_fp16_input = False
                x_fp8, x_sf = per_token_cast_to_fp8(
                    x_for_cast.to(torch.bfloat16), use_ue8m0=False, gran_k=128
                )
        else:
            x_fp8, x_sf = per_token_cast_to_fp8(
                x_for_cast.to(torch.bfloat16), use_ue8m0=False, gran_k=128
            )
        out = torch.empty((x_main.shape[0], self.out_features), device=x_main.device, dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt(
            (x_fp8, x_sf),
            (self.dg_weight_fp8, self.dg_weight_sf),
            out,
            c=None,
            disable_ue8m0_cast=True,
        )
        out = out.to(torch.float16)
        if x_fp is not None and x_fp.numel() > 0:
            fp_w_t = self.fp_weight_t if self.fp_weight_t.numel() > 0 else self.fp_weight.t().contiguous()
            self.fp_weight_t = fp_w_t
            fp_w_for_x = fp_w_t if fp_w_t.dtype == x_fp.dtype else fp_w_t.to(x_fp.dtype)
            out = torch.addmm(out, x_fp, fp_w_for_x, beta=1.0, alpha=1.0)
        if self.bias is not None:
            out = out + self.bias
        return out

    def _select_main_inputs(self, x2: torch.Tensor) -> torch.Tensor:
        if self.fp_features_num <= 0:
            return x2
        return torch.index_select(x2, dim=1, index=self.int_indices)

    def _select_fp_inputs(self, x2: torch.Tensor) -> torch.Tensor | None:
        if self.fp_features_num <= 0:
            return None
        return torch.index_select(x2, dim=1, index=self.fp_indices)

    def _quantize_activation_fp8(self, x_main: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep computations on device and avoid elementwise division kernel.
        x_absmax = torch.max(torch.abs(x_main)).float().clamp_min(1e-8)
        x_scale = x_absmax / 448.0
        x_inv_scale = 448.0 / x_absmax
        x_fp8 = (x_main * x_inv_scale).to(torch.float8_e4m3fn)
        return x_fp8, x_scale

    def forward(self, x: torch.Tensor, cache=None, unfused: bool = False):
        _ = (cache, unfused)
        x_shape = x.shape
        if x.dim() > 2:
            x2 = x.reshape(-1, x_shape[-1])
        else:
            x2 = x

        ft_pack = self._try_consume_ft_norm_cache(x2)

        if ft_pack is not None:
            x_fp8, x_scale, x_fp_channels = ft_pack
            x_fp = x_fp_channels if (self.fp_features_num > 0) else None
        else:
            x_main = self._select_main_inputs(x2)
            x_fp = self._select_fp_inputs(x2)

        use_scaled_path = self.use_scaled_mm and x2.is_cuda
        if use_scaled_path:
            if self.enable_stats:
                self.scaled_mm_hits.add_(1)
            if self.fp8_backend == "deepgemm":
                out2 = self._deepgemm_main_gemm_fused(
                    x_main,
                    x_fp if self.fp_features_num > 0 else None,
                )
            else:
                if ft_pack is not None:
                    pass
                else:
                    x_fp8, x_scale = self._quantize_activation_fp8(x_main)
                out2 = self._mixlib_fp8_main_gemm_fused(
                    x_fp8,
                    x_scale,
                    x_fp if self.fp_features_num > 0 else None,
                )
            if self.enable_stats:
                self.mixlib_fp8_gemm_hits.add_(1)
        else:
            if self.enable_stats:
                self.fallback_hits.add_(1)
            if self.weight_main_cache.numel() == 0:
                w = (self._main_weight_fp8().float() * self.weight_scale).to(torch.float16)
            else:
                w = self.weight_main_cache
            in_main = (
                self._select_main_inputs(x2)
                if ft_pack is not None and self.fp_features_num > 0
                else (x2 if ft_pack is not None else x_main)
            )
            out2 = torch.nn.functional.linear(in_main, w.to(in_main.dtype), None)

        if self.fp_features_num > 0 and not use_scaled_path:
            fp_w_t = self.fp_weight_t
            if fp_w_t.numel() == 0:
                fp_w_t = self.fp_weight.t().contiguous()
                self.fp_weight_t = fp_w_t
            # Use addmm to fuse fp16 outlier GEMM and output accumulation.
            if self.bias is not None:
                fp_w_for_x = fp_w_t if fp_w_t.dtype == x_fp.dtype else fp_w_t.to(x_fp.dtype)
                out2 = torch.addmm(out2 + self.bias, x_fp, fp_w_for_x, beta=1.0, alpha=1.0)
            else:
                fp_w_for_x = fp_w_t if fp_w_t.dtype == x_fp.dtype else fp_w_t.to(x_fp.dtype)
                out2 = torch.addmm(out2, x_fp, fp_w_for_x, beta=1.0, alpha=1.0)
        elif self.bias is not None and not use_scaled_path:
            out2 = out2 + self.bias

        if x.dim() > 2:
            return out2.reshape(*x_shape[:-1], self.out_features)
        return out2
