import torch
import torch.nn.functional as F

from mixquant.modules.fp8_linear import FP8Linear


class MixLinear_FP8(FP8Linear):
    """
    FP8 counterpart with MixLinear_GEMM-like construction style.

    Goal: keep INT/FP8 loader and upper fusion pipeline structurally aligned:
      - similar ctor/from_linear signatures
      - expose q_weight/scale_col aliases for compatibility
      - forward(cache=...) contract mirrors MixLinear_GEMM
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool,
        dev,
        bit: int = 8,
        weight_only: bool = False,
        cache=None,
        fp_features_num: int = 256,
        name: str | None = None,
        use_scaled_mm: bool = True,
    ):
        if bit != 8:
            raise ValueError("MixLinear_FP8 only supports FP8 path with bit=8.")
        super().__init__(in_features, out_features, bias=bias, use_scaled_mm=use_scaled_mm)
        self.to(dev)
        self.bit = bit
        self.weight_only = weight_only
        self.cache = cache
        self.name = name
        self.fp_features_num = fp_features_num
        # MixLinear_GEMM compatibility aliases.
        self.q_weight = self.weight_fp8
        self.scale_col = self.weight_scale

    @classmethod
    def from_linear(
        cls,
        linear,
        bit: int = 8,
        weight_only: bool = False,
        init_only: bool = False,
        cache=None,
        layer_scales=None,
        dev: str = "cuda",
        name: str | None = None,
        fp_features_num: int = 256,
        use_scaled_mm: bool = True,
    ):
        # Keep signature close to MixLinear_GEMM.from_linear.
        fp_indices = None
        if layer_scales is not None and fp_features_num > 0:
            fp_indices = torch.sort(layer_scales.to(linear.weight.device))[1][-fp_features_num:]

        mod = cls(
            linear.in_features,
            linear.out_features,
            linear.bias is not None,
            dev=dev,
            bit=bit,
            weight_only=weight_only,
            cache=cache,
            fp_features_num=fp_features_num,
            name=name,
            use_scaled_mm=use_scaled_mm,
        )
        if init_only:
            # from_quantized pipeline will fill weights via state_dict.
            return mod

        return FP8Linear.from_linear(linear, fp_indices=fp_indices, use_scaled_mm=use_scaled_mm)

    @torch.no_grad()
    def forward(self, x, cache=None, unfused: bool = False):
        # Mirror MixLinear_GEMM forward signature.
        return super().forward(x, cache=cache, unfused=unfused)

    @torch.no_grad()
    def forward_without_preconditionFusedSilu(self, x, cache=None):
        # Keep MixLlamaMLP call pattern identical to INT path.
        return F.silu(self.forward(x, cache=cache))
