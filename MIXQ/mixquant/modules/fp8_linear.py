import importlib
import os
import torch
import torch.nn as nn

_MIXLIB_MOD = None


def _mixlib_mod():
    global _MIXLIB_MOD
    if _MIXLIB_MOD is None:
        _MIXLIB_MOD = importlib.import_module("mixlib")
    return _MIXLIB_MOD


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
        # Keep only compact FP8 main weights at runtime/checkpoint.
        # `weight_fp8` is retained as an optional legacy-compat buffer.
        self.register_buffer("weight_fp8", torch.empty(0, dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_fp8_main", torch.empty(0, dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32))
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
        # Keep stats enabled by default so benchmark output is informative.
        # Set MIXQ_FP8_STATS=0 to disable if needed.
        self.enable_stats = os.getenv("MIXQ_FP8_STATS", "1") != "0"
        self.intlike_outlier_policy = os.getenv("MIXQ_FP8_INTLIKE_OUTLIER", "1") != "0"
        # Default off to reduce persistent VRAM; enable for speed-oriented runs.
        self.cache_fp_weight_t = os.getenv("MIXQ_FP8_CACHE_FP_WEIGHT_T", "0") != "0"
        self.cache_fp_weight_t_contig = os.getenv("MIXQ_FP8_CACHE_FP_WEIGHT_T_CONTIG", "0") != "0"
        # Reduce host syncs from per-call outlier gating (`.item()`) by checking
        # threshold every N calls and reusing the previous decision in between.
        self.outlier_check_interval = max(1, int(os.getenv("MIXQ_FP8_OUTLIER_CHECK_INTERVAL", "8")))
        self._outlier_check_countdown = 0
        self._cached_outlier_active = True
        self.sigma = 6.0
        self._mixlib_fp8_fn = None
        self._mixlib_fp8_fused_fn = None
        self._gather_indices_cat = None
        self.kernel_outlier_calls = 0
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @staticmethod
    def _quantize_to_fp8(weight: torch.Tensor):
        max_abs = torch.max(torch.abs(weight)).clamp_min(1e-8)
        scale = max_abs / 448.0  # e4m3fn dynamic range approx
        inv_scale = 448.0 / max_abs
        w_scaled = (weight * inv_scale).to(torch.float8_e4m3fn)
        return w_scaled, scale.float()

    @property
    def ind(self):
        # INT-style interface alias: outlier indices
        return self.fp_indices

    @property
    def weight_cache(self):
        # INT-style interface alias: outlier weight cache
        return self.fp_weight

    def kernel_contract_stats(self):
        return {
            "main_calls": int(self.mixlib_fp8_gemm_hits.item()),
            "outlier_calls": int(self.kernel_outlier_calls),
            "fallback_calls": int(self.fallback_hits.item()),
        }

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

        w_main = linear.weight.data[:, int_indices].float().contiguous().to(dev)
        w_fp8, scale = cls._quantize_to_fp8(w_main)
        mod.weight_fp8_main = w_fp8.contiguous()
        mod.weight_fp8 = torch.empty(0, device=dev, dtype=torch.float8_e4m3fn)
        mod.weight_scale.copy_(scale.reshape(1).to(dev))
        # Do not materialize fp16 main-weight cache at build/load time; it doubles VRAM.
        # Fallback path can reconstruct on demand in forward().

        if linear.bias is not None:
            mod.bias.copy_(linear.bias.data.to(torch.float16).to(dev))
        if hasattr(mod, "cache") and mod.cache is not None and hasattr(mod.cache, "sigma"):
            try:
                mod.sigma = float(mod.cache.sigma.item())
            except Exception:
                mod.sigma = float(mod.cache.sigma)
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
            # Cache prepared for a different linear; clear stale pack to avoid reusing wrong payload.
            mc.ft_x_fp8 = None
            mc.ft_x_scale = None
            if hasattr(mc, "ft_x_fp16_fp_channels"):
                mc.ft_x_fp16_fp_channels = None
            if hasattr(mc, "ft_x_fp16_full"):
                mc.ft_x_fp16_full = None
            if hasattr(mc, "ft_x_reuse_remaining"):
                mc.ft_x_reuse_remaining = 0
            return None
        x_scale = mc.ft_x_scale
        x_out_fp_channels = getattr(mc, "ft_x_fp16_fp_channels", None)
        if x_out_fp_channels is None and self.fp_features_num > 0:
            # FT cache should directly provide fp-channel activations.
            # Avoid fallback index-select from full tensor to reduce gather overhead.
            return None
        remaining = int(getattr(mc, "ft_x_reuse_remaining", 1)) - 1
        mc.ft_x_reuse_remaining = remaining
        if remaining <= 0:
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
            x_fp_use, fp_w_t = self._dynamic_fp_pack(x_fp)
            if x_fp_use is not None and fp_w_t is not None:
                self.kernel_outlier_calls += 1
                fp_w_for_x = fp_w_t if fp_w_t.dtype == x_fp_use.dtype else fp_w_t.to(x_fp_use.dtype)
                out = torch.addmm(out, x_fp_use, fp_w_for_x, beta=1.0, alpha=1.0)
            if self.bias is not None:
                out.add_(self.bias)
            return out
        x_fp_arg = self._empty_fp16_mat
        fp_w_t = self._empty_fp16_mat
        x_fp_use, fp_w_t_use = self._dynamic_fp_pack(x_fp)
        if x_fp_use is not None and fp_w_t_use is not None:
            self.kernel_outlier_calls += 1
            x_fp_arg = x_fp_use
            fp_w_t = fp_w_t_use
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
            # Backward compatibility for old checkpoints that stored full FP8 tensor.
            if self.weight_fp8.dim() == 2 and self.weight_fp8.numel() > 0:
                self.weight_fp8_main = self.weight_fp8[:, self.int_indices].contiguous()
            else:
                return self.weight_fp8_main
        # Runtime path only needs compact main weight; drop full tensor to save VRAM.
        if self.weight_fp8.numel() != 0:
            self.weight_fp8 = torch.empty(0, device=self.weight_scale.device, dtype=torch.float8_e4m3fn)
        return self.weight_fp8_main

    def _select_main_inputs(self, x2: torch.Tensor) -> torch.Tensor:
        if self.fp_features_num <= 0:
            return x2
        return torch.index_select(x2, dim=1, index=self.int_indices)

    def _select_fp_inputs(self, x2: torch.Tensor) -> torch.Tensor | None:
        if self.fp_features_num <= 0:
            return None
        return torch.index_select(x2, dim=1, index=self.fp_indices)

    def _select_main_and_fp_inputs(self, x2: torch.Tensor):
        if self.fp_features_num <= 0:
            return x2, None
        cat_idx = self._gather_indices_cat
        if (
            cat_idx is None
            or cat_idx.device != x2.device
            or cat_idx.dtype != self.int_indices.dtype
            or cat_idx.numel() != (self.int_features_num + self.fp_features_num)
        ):
            cat_idx = torch.cat((self.int_indices, self.fp_indices), dim=0)
            self._gather_indices_cat = cat_idx
        gathered = torch.index_select(x2, dim=1, index=cat_idx)
        split_k = self.int_features_num
        return gathered[:, :split_k], gathered[:, split_k:]

    def _outlier_threshold(self) -> float:
        return float(self.sigma) / 127.0

    def _dynamic_fp_pack(self, x_fp: torch.Tensor | None):
        if x_fp is None or x_fp.numel() == 0 or self.fp_features_num <= 0:
            return None, None
        def _get_fp_w_t():
            if self.cache_fp_weight_t and self.fp_weight_t.numel() > 0:
                return self.fp_weight_t
            fp_w_t_local = self.fp_weight.t()
            if self.cache_fp_weight_t_contig:
                fp_w_t_local = fp_w_t_local.contiguous()
            if self.cache_fp_weight_t or self.cache_fp_weight_t_contig:
                self.fp_weight_t = fp_w_t_local
            return fp_w_t_local
        if not self.intlike_outlier_policy:
            fp_w_t = _get_fp_w_t()
            return x_fp, fp_w_t
        # INT-like runtime gating: trigger outlier branch only when activation exceeds threshold.
        # Keep full outlier columns once triggered to avoid costly per-call dynamic column gather.
        if self.outlier_check_interval <= 1:
            active = float(torch.max(torch.abs(x_fp)).item()) > self._outlier_threshold()
        elif self._outlier_check_countdown <= 0:
            active = float(torch.max(torch.abs(x_fp)).item()) > self._outlier_threshold()
            self._cached_outlier_active = active
            self._outlier_check_countdown = self.outlier_check_interval - 1
        else:
            self._outlier_check_countdown -= 1
            active = self._cached_outlier_active
        if not active:
            return None, None
        fp_w_t = _get_fp_w_t()
        return x_fp, fp_w_t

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
            skip_fp_gather = (
                self.fp_features_num > 0
                and self.intlike_outlier_policy
                and self.outlier_check_interval > 1
                and (not self._cached_outlier_active)
                and self._outlier_check_countdown > 0
            )
            if skip_fp_gather:
                x_main = self._select_main_inputs(x2)
                self._outlier_check_countdown -= 1
                x_fp = None
            else:
                x_main, x_fp = self._select_main_and_fp_inputs(x2)

        use_scaled_path = self.use_scaled_mm and x2.is_cuda
        if use_scaled_path:
            if self.enable_stats:
                self.scaled_mm_hits.add_(1)
            if ft_pack is not None:
                pass
            else:
                max_abs = torch.max(torch.abs(x_main)).float().clamp_min(1e-8)
                x_scale = max_abs / 448.0
                inv_scale = 448.0 / max_abs
                x_fp8 = (x_main * inv_scale).to(torch.float8_e4m3fn)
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
            x_fp_use, fp_w_t = self._dynamic_fp_pack(x_fp)
            # Use addmm to fuse fp16 outlier GEMM and output accumulation.
            if x_fp_use is not None and fp_w_t is not None:
                self.kernel_outlier_calls += 1
                if self.bias is not None:
                    fp_w_for_x = fp_w_t if fp_w_t.dtype == x_fp_use.dtype else fp_w_t.to(x_fp_use.dtype)
                    out2.add_(self.bias)
                    out2 = torch.addmm(out2, x_fp_use, fp_w_for_x, beta=1.0, alpha=1.0)
                else:
                    fp_w_for_x = fp_w_t if fp_w_t.dtype == x_fp_use.dtype else fp_w_t.to(x_fp_use.dtype)
                    out2 = torch.addmm(out2, x_fp_use, fp_w_for_x, beta=1.0, alpha=1.0)
            elif self.bias is not None:
                out2.add_(self.bias)
        elif self.bias is not None and not use_scaled_path:
            out2.add_(self.bias)

        if x.dim() > 2:
            return out2.reshape(*x_shape[:-1], self.out_features)
        return out2
