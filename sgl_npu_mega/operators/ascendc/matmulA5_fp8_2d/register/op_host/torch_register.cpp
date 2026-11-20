#include "op_api/matmul.h"
#include "torch_register.h"

void register_matmulA5_fp8_2d_pybind(py::module_& m) {
    m.def("matmulA5_fp8_2d", &ascendc_ops::matmulA5_fp8_2d,
          py::arg("tensorA"), py::arg("tensorB"),
          "AscendC Matmul");
    m.def("matmulA5_fp8_2d_tiling", &ascendc_ops::matmulA5_fp8_2d_tiling,
          py::arg("tensorA"), py::arg("tensorB"),
          "AscendC Matmul tiling");
}
