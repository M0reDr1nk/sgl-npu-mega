"""``all_gather`` — AscendC all-gather collective with gather_dim support.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.

Supports gathering along any tensor dimension via the ``gather_dim`` parameter.
When ``gather_dim > 0``, the kernel performs strided DMAs to interleave per-rank
data along the chosen dimension.
"""

from typing import List

import torch
from torch import Tensor
import torch.distributed as dist

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context
from pathlib import Path

from sgl_npu_mega.operators.ascendc import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path
_KERNEL_O = kernel_object_path("all_gather")
_KERNEL_NAME = "mega_all_gather"
MB = 1024 * 1024

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.UNKNOWN,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_all_gather(
    x: Tensor,
    dim: int = 0,
) -> Tensor:
    """Capture-aware AscendC all_gather.

    Args:
        x: Input tensor.
        dim: Dimension along which to gather. Defaults to 0.

    Returns:
        All-gathered tensor with shape expanded by ``world_size``
        along ``dim``.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    ctx = _get_capture_context()
    if ctx is not None:
        # Pre-allocate output with expanded gather dim
        out_shape = list(x.shape)
        out_shape[dim] *= world_size
        out = torch.empty(
            out_shape,
            dtype=x.dtype, device=x.device,
        )
        # Schema requires allgather_ranks as 2nd input for shape inference:
        #   y.shape = {dim("x", 0), dim("x", 1) * dim("allgather_ranks", 0)}
        allgather_ranks = torch.empty(
            (world_size,), dtype=x.dtype, device=x.device,
        )
        opnode = OpNode.from_capture(
            op_name="all_gather",
            inputs=[x, allgather_ranks],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            attrs={'rank': rank, 'rank_size': world_size},
        )
        return ctx.record(opnode)

    return blockrt_ops.all_gather(x, rank, world_size,
                                   use_shmem=True,
                                   dim=dim)
