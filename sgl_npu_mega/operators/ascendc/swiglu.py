"""``swiglu`` — AscendC SwiGLU activation.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import List

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context
from pathlib import Path

from sgl_npu_mega.operators.ascendc import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path
_KERNEL_O = kernel_object_path("swiglu")
_KERNEL_NAME = "swiglu_forward"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.SWIGLU,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_swiglu(x: Tensor, dim: int = -1) -> Tensor:
    """Capture-aware AscendC swiglu.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying the exported ``swiglu_forward`` kernel and returns a
      placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty(*x.shape[:-1], x.shape[-1] // 2,
                          dtype=x.dtype, device=x.device)
        print(f"{out.shape=}")
        # swiglu_forward_2d treats every input row as one group and reads
        # groupList as cumulative int32 row boundaries.  An uninitialized
        # tensor (and Python ``int``/int64 dtype) makes the kernel derive
        # arbitrary row ranges, leaving output rows unwritten or corrupt.
        groupList = torch.arange(
            1,
            x.shape[0] + 1,
            dtype=torch.int32,
            device=x.device,
        )
        opnode = OpNode.from_capture(
            op_name="swiglu_forward_2d",
            inputs=[x, groupList],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        ctx.record(opnode)
        return out

    return blockrt_ops.swiglu(x, dim)
