#include "op_api/matmul.h"
#include "torch_register.h"

void register_matmulA5_pybind(py::module_& m) {
    m.def("matmul", &ascendc_ops::matmul,
          py::arg("tensorA"), py::arg("tensorB"),
          "AscendC Matmul");
    m.def("matmul_tiling", &ascendc_ops::matmul_tiling,
          py::arg("tensorA"), py::arg("tensorB"),
          "AscendC Matmul tiling");
}
