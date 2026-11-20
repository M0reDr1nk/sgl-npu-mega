#pragma once

#include <ATen/ATen.h>

namespace ascendc_ops {

std::tuple<at::Tensor, at::Tensor, at::Tensor>
add_rms_norm(const at::Tensor& x1, const at::Tensor& x2,
             const at::Tensor& gamma, double epsilon = 1e-5);

at::Tensor add_rms_norm_tiling(const at::Tensor& x1, const at::Tensor& x2,
                               const at::Tensor& gamma, double epsilon = 1e-5);

namespace meta {
std::tuple<at::Tensor, at::Tensor, at::Tensor>
add_rms_norm_meta(const at::Tensor& x1, const at::Tensor& x2,
                  const at::Tensor& gamma, double epsilon);
}

}  // namespace ascendc_ops
