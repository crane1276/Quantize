#pragma once

#include <torch/extension.h>

torch::Tensor fp8_gemm_forward(
    const torch::Tensor& x_fp8,
    const torch::Tensor& w_fp8,
    const torch::Tensor& scale_a,
    const torch::Tensor& scale_b);

torch::Tensor fp8_gemm_forward_fused(
    const torch::Tensor& x_fp8,
    const torch::Tensor& w_fp8,
    const torch::Tensor& scale_a,
    const torch::Tensor& scale_b,
    const torch::Tensor& x_fp16_outliers,
    const torch::Tensor& w_fp16_outliers_t,
    const torch::Tensor& bias_fp16);

torch::Tensor fp8_gemm_profile_snapshot();
void fp8_gemm_profile_reset();
