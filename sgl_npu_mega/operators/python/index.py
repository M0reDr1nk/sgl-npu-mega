"""``index`` / ``index_3d`` — AscendC gather with previous-value capture.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.

Maps to ``aclnnIndex_IndexAiCore_Index``: ``y[m][...] = x[indices[m]][...]``
(a single-indexed-dim index_select).  Inputs are ``x + indices`` and the output
shares ``x``'s dtype with shape ``[M, inner]``.  ``indexed_sizes``/
``indexed_strides`` are dropped: ``inner``/``dimSize`` are derived from ``x``'s
static shape.

INT32 输入产生 2 个输出:  ``y`` 为加 1 后的结果，``yBefore`` 为加 1 前的原始
结果。  BF16 输入只写 ``y``（纯拷贝），``yBefore`` 不由 kernel 写入。
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

ELEMENTWISE = OpType.register("ELEMENTWISE")


@register("mk_ascendc", op_type=ELEMENTWISE, kernel_type=KernelType.AscendC_VEC)
class IndexOp(AscendCOp):
    schema = "index(Tensor x, Tensor indices) -> (Tensor, Tensor)"
    kernel = "index"
    kernel_object = "index"

    def capture(self, x: Tensor, indices: Tensor):
        inner = x.shape[-1] if x.dim() > 1 else 1
        out = torch.empty(
            len(indices), inner, dtype=x.dtype, device=x.device,
        )
        out_before = torch.empty(
            len(indices), inner, dtype=x.dtype, device=x.device,
        )
        return CaptureResult(
            inputs=[x, indices],
            outputs=[out, out_before],
            options={"op_name": "index", "kernel_bundle": self._bundle},
        )

    def eager(self, x: Tensor, indices: Tensor):
        return blockrt_ops.index(x, indices)


@register("mk_ascendc", op_type=ELEMENTWISE, kernel_type=KernelType.AscendC_VEC)
class Index3DOp(AscendCOp):
    """3-D index: ``x[D, H, W]`` sliced by ``indices[M]`` → ``(y, yBefore)[M, H, W]``."""

    schema = "index_3d(Tensor x, Tensor indices) -> (Tensor, Tensor)"
    kernel = "index"
    kernel_object = "index"

    def capture(self, x: Tensor, indices: Tensor):
        h, w = x.shape[1], x.shape[2]
        shape = (len(indices), h, w)
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        out_before = torch.empty(shape, dtype=x.dtype, device=x.device)
        return CaptureResult(
            inputs=[x, indices],
            outputs=[out, out_before],
            options={"op_name": "index_3d", "kernel_bundle": self._bundle},
        )

    def eager(self, x: Tensor, indices: Tensor):
        return blockrt_ops.index_3d(x, indices)
