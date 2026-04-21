#pragma once

#include <torch/extension.h>

// Implemented in fp8_gemm_cutlass_stub.cu; extend with CUTLASS SM90 (etc.) kernels.
// Undefined tensor => caller continues with cuBLASLt.
torch::Tensor mixlib_fp8_gemm_cutlass_try(
    const torch::Tensor& x_fp8,
    const torch::Tensor& w_fp8,
    const torch::Tensor& scale_a,
    const torch::Tensor& scale_b,
    const torch::Tensor* bias_fp16_opt);
