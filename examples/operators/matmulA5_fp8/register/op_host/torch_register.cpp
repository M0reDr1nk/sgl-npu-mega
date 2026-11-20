#include "op_api/matmul.h"
#include "torch_register.h"

void register_matmulA5_fp8_pybind(py::module_& m) {
    m.def("matmul_fp8", &ascendc_ops::matmul_fp8,
          py::arg("tensorA"), py::arg("tensorB"),
          "AscendC Matmul");
    m.def("matmul_fp8_tiling", &ascendc_ops::matmul_fp8_tiling,
          py::arg("tensorA"), py::arg("tensorB"),
          "AscendC Matmul tiling");
}
