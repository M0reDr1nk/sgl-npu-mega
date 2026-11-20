#pragma once
#include <ATen/ATen.h>

namespace ascendc_ops {

at::Tensor matmul(const at::Tensor& A, const at::Tensor& B);

// Pybind-only.  CPU-only: computes tiling and returns a CPU byte tensor of
// MatmulTilingData.  No kernel launch.
at::Tensor matmul_tiling(const at::Tensor& A, const at::Tensor& B);

namespace meta {
at::Tensor matmul_meta(const at::Tensor& A, const at::Tensor& B);
}  // namespace meta

}  // namespace ascendc_ops
