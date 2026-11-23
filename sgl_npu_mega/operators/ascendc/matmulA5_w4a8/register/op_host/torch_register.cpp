#include "op_api/matmul.h"
#include "torch_register.h"

void register_matmulA5_w4a8_pybind(py::module_& m) {
    m.def("matmul_w4a8", &ascendc_ops::matmul_w4a8,
          py::arg("tensorA"), py::arg("tensorB"),
          "AscendC Matmul");
    m.def("matmul_w4a8_tiling", &ascendc_ops::matmul_w4a8_tiling,
          py::arg("tensorA"), py::arg("tensorB"),
          "AscendC Matmul tiling");
}
