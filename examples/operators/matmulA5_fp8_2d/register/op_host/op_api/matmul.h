#pragma once
#include <ATen/ATen.h>

namespace ascendc_ops {

at::Tensor matmulA5_fp8_2d(const at::Tensor& A, const at::Tensor& B);

// Pybind-only.  CPU-only: computes tiling and returns a CPU byte tensor of
// MatmulTilingData.  No kernel launch.
at::Tensor matmulA5_fp8_2d_tiling(const at::Tensor& A, const at::Tensor& B);

namespace meta {
at::Tensor matmulA5_fp8_2d_meta(const at::Tensor& A, const at::Tensor& B);
} // namespace meta

} // namespace ascendc_ops
