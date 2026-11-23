"""``argmax_v2`` — AscendC arg-max over the last dimension (logits.argmax(-1)).

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.

The underlying C++ op lives in ``sgl_npu_mega/operators/ascendc/arg_max_v2`` and is
registered under ``MK_DEFINE_OP(arg_max_v2, ...)``.  Its ``__global__`` entry
symbol is ``tiled_arg_max_v2``; the reduction is over the inner (vocab)
dimension and produces a per-batch token id (INT32, ``[batch]``).

The scratch workspace is framework-managed (declared via ``op.workspace`` in the
schema, like ``matmul_rope``), so it is *not* an input — the caller only passes
``logits``.
"""

from typing import List

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context
from pathlib import Path

from sgl_npu_mega.operators.python import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path
_KERNEL_O = kernel_object_path("arg_max_v2")
_KERNEL_NAME = "tiled_arg_max_v2"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ARGMAX,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_argmax_v2(x: Tensor, dim: int = -1, keepdim: int = 0) -> Tensor:
    """Capture-aware AscendC argmax_v2.

    Args:
        x: Input logits, shape ``(batch, vocab)``, dtype fp16/fp32/bf16.
        dim: Dimension along which to take the arg-max.  Only ``-1`` (the
            inner / vocab dimension) is supported; the kernel reduces over
            the last dimension per batch row.
        keepdim: Whether to keep the reduced dimension in the output
            (``1``) or squeeze it away (``0``).  Current schema always
            produces a 1-D ``(batch,)`` output, so only ``0`` is supported.

    Returns:
        ``y``: Arg-max token ids, shape ``(batch,)``, dtype int32.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty(
            x.shape[0], dtype=torch.int32, device=x.device,
        )
        opnode = OpNode.from_capture(
            op_name="arg_max_v2",
            inputs=[x],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            attrs={"dim": int(dim), "keepdim": int(keepdim)},
        )
        return ctx.record(opnode)

    return blockrt_ops.argmax_v2(x, dim, keepdim)
