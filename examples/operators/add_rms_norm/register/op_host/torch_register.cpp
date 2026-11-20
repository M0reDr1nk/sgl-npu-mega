#include <torch/extension.h>
#include "op_host/op_api/add_rms_norm.h"

void register_add_rms_norm_pybind(py::module_& m) {
    m.def("add_rms_norm", &ascendc_ops::add_rms_norm,
          py::arg("x1"), py::arg("x2"), py::arg("gamma"),
          py::arg("epsilon") = 1e-5,
          "AscendC AddRMSNorm (add + root-mean-square normalization)");
    m.def("add_rms_norm_tiling", &ascendc_ops::add_rms_norm_tiling,
          py::arg("x1"), py::arg("x2"), py::arg("gamma"),
          py::arg("epsilon") = 1e-5,
          "AscendC AddRMSNorm tiling (CPU-only, returns tiling byte tensor).");
}
