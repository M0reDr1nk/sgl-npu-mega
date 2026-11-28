"""``index`` — AscendC index_select over the leading dimension.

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

from typing import List, Tuple

import torch
from torch import Tensor

from blade.graph.capture import OpNode
from blade.graph.capture.kernel import KernelBundle
from blade.graph.capture.types import KernelType, OpType
from blade.graph.capture.registry import _get_capture_context
from pathlib import Path

from sgl_npu_mega.operators.python import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blade.graph.constants import kernel_object_path
_KERNEL_O = kernel_object_path("index")
_KERNEL_NAME = "index"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ELEMENTWISE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_index(x: Tensor, indices: Tensor) -> Tuple[Tensor, Tensor]:
    """Capture-aware AscendC index.

    Args:
        x: Input tensor, shape ``(D, inner)``, dtype int32/bf16.
        indices: INT32/INT64 ``[M]`` — indices into ``x``'s leading dimension.

    Returns:
        ``(y, yBefore)``: both gathered rows, shape ``(M, inner)``, same dtype
        as ``x``, where ``y[m][:] = x[indices[m]][:] + 1`` (int32) and
        ``yBefore[m][:] = x[indices[m]][:]`` (raw, int32 only).  For BF16 only
        ``y`` is written by the kernel; ``yBefore`` holds the raw copy.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        inner = x.shape[-1] if x.dim() > 1 else 1
        out = torch.empty(
            len(indices), inner, dtype=x.dtype, device=x.device,
        )
        out_before = torch.empty(
            len(indices), inner, dtype=x.dtype, device=x.device,
        )
        opnode = OpNode.from_capture(
            op_name="index",
            inputs=[x, indices],
            outputs=[out, out_before],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.index(x, indices)


def _impl_index_3d(x: Tensor, indices: Tensor) -> Tuple[Tensor, Tensor]:
    """Capture-aware AscendC 3-D index (index_3d).

    Same kernel as ``index`` (flattened inner), but slicing observes the first
    dimension of a 3-D ``x``: ``x[D, H, W] + indices[M] → (y, yBefore)[M, H, W]``
    where ``y[m][i][j] = x[indices[m]][i][j] (+ 1 for int32)``.

    Args:
        x: Input tensor, shape ``(D, H, W)``, dtype int32/bf16.
        indices: INT32/INT64 ``[M]`` — indices into ``x``'s first dimension.

    Returns:
        ``(y, yBefore)``: both gathered blocks, shape ``(M, H, W)``, same dtype
        as ``x``.  For BF16 only ``y`` is written by the kernel.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        h, w = x.shape[1], x.shape[2]
        shape = (len(indices), h, w)
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        out_before = torch.empty(shape, dtype=x.dtype, device=x.device)
        opnode = OpNode.from_capture(
            op_name="index_3d",
            inputs=[x, indices],
            outputs=[out, out_before],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.index_3d(x, indices)
