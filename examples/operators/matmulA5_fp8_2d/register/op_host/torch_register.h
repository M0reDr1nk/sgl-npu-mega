#pragma once
#include <pybind11/pybind11.h>

namespace py = pybind11;

void register_matmulA5_fp8_2d_pybind(py::module_& m);
