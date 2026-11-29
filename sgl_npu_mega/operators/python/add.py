"""``add`` — AscendC ewise add (BaseOp + ``@register`` paradigm).

Under capture the op records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

# Op types are registered by the module that needs them (the core enum is open).
ELEMENTWISE = OpType.register("ELEMENTWISE")


@register("mk_ascendc", op_type=ELEMENTWISE, kernel_type=KernelType.AscendC_VEC)
class AddOp(AscendCOp):
    schema = "add(Tensor x1, Tensor x2) -> Tensor"
    kernel = "add"

    def _preflight(self, x1: Tensor, x2: Tensor) -> None:
        # Runs for both entry points: eager used to validate here too.
        assert x1.shape == x2.shape

    def capture(self, x1: Tensor, x2: Tensor):
        self._preflight(x1, x2)
        out = torch.empty_like(x1, dtype=x1.dtype, device=x1.device)
        return CaptureResult(inputs=[x1, x2], outputs=[out])

    def eager(self, x1: Tensor, x2: Tensor):
        self._preflight(x1, x2)
        return blockrt_ops.add(x1, x2)
