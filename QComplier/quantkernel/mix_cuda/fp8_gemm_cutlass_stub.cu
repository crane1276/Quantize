#include <torch/extension.h>

#include "fp8_gemm_internal.h"

torch::Tensor mixlib_fp8_gemm_cutlass_try(
    const torch::Tensor& x_fp8,
    const torch::Tensor& w_fp8,
    const torch::Tensor& scale_a,
    const torch::Tensor& scale_b,
    const torch::Tensor* bias_fp16_opt) {
  (void)x_fp8;
  (void)w_fp8;
  (void)scale_a;
  (void)scale_b;
  (void)bias_fp16_opt;
  // TODO: CUTLASS 3.x GemmUniversal (e4m3 x e4m3 -> fp16 + optional bias epilogue).
  return torch::Tensor();
}
