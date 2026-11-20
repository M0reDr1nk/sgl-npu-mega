"""``all_gather`` — AscendC all-gather with small-M onehot dispatch.

M<=8 uses one fused op by default. Larger inputs retain publish/consume, where
coarse dependencies order the local stage write before token-major scatter.
Set MK_ALL_GATHER_ONEHOT=0 to keep publish/consume for small inputs.
"""

import os

import torch
from torch import Tensor
import torch.distributed as dist

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context
from sgl_npu_mega.operators.ascendc import blockrt_ops
from blockrt.constants import kernel_object_path

_KERNEL_O = kernel_object_path("all_gather")

_onehot_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="all_gather_kernel",
    op_type=OpType.UNKNOWN,
    kernel_type=KernelType.AscendC_VEC,
)

_publish_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="all_gather_publish_kernel",
    op_type=OpType.UNKNOWN,
    kernel_type=KernelType.AscendC_VEC,
)

_consume_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="all_gather_consume_kernel",
    op_type=OpType.UNKNOWN,
    kernel_type=KernelType.AscendC_VEC,
)

_SYNC_I32 = (2 * 8 * 8 + 8) * 16


def _has_split_variant() -> bool:
    """Whether this build registered the publish/consume (and onehot) variants.

    A3 keeps only the fused ``all_gather`` op; A5 registers the split chain.
    """
    try:
        from ascendmk_rt import has_operator
    except ImportError:
        return True
    return has_operator("all_gather_publish")


def _impl_all_gather(
    x: Tensor,
    dim: int = 0,
) -> Tensor:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    ctx = _get_capture_context()
    if ctx is not None:
        if dim != 1:
            raise ValueError(
                f"mk_ascendc.all_gather capture currently supports dim=1 only, got {dim}"
            )
        attrs = {'rank': rank, 'rank_size': world_size}
        out_shape = list(x.shape)
        out_shape[dim] *= world_size
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        allgather_ranks = torch.empty((world_size,), dtype=x.dtype, device=x.device)
        if not _has_split_variant():
            return ctx.record(OpNode.from_capture(
                op_name="all_gather",
                inputs=[x, allgather_ranks],
                outputs=[out],
                kernel_bundle=_onehot_bundle,
                attrs=attrs,
            ))
        if x.shape[0] <= 8 and os.getenv("MK_ALL_GATHER_ONEHOT", "1") != "0":
            return ctx.record(OpNode.from_capture(
                op_name="all_gather_onehot",
                inputs=[x, allgather_ranks],
                outputs=[out],
                kernel_bundle=_onehot_bundle,
                attrs=attrs,
            ))
        stage = torch.empty_like(x)
        sync = torch.empty((_SYNC_I32,), dtype=torch.int32, device=x.device)
        ctx.record(OpNode.from_capture(
            op_name="all_gather_publish",
            inputs=[x, allgather_ranks],
            outputs=[stage, sync],
            kernel_bundle=_publish_bundle,
            attrs=attrs,
        ))
        ctx.record(OpNode.from_capture(
            op_name="all_gather_consume",
            inputs=[stage, sync, allgather_ranks],
            outputs=[out],
            kernel_bundle=_consume_bundle,
            attrs=attrs,
        ))
        return out

    return blockrt_ops.all_gather(x, rank, world_size,
                                   use_shmem=True,
                                   dim=dim)
