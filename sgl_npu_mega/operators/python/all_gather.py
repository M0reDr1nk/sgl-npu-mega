"""``all_gather`` — AscendC all-gather (fused, or publish/consume chain).

Under capture the split chain records **two** nodes: the auxiliary publish node
is recorded explicitly, and the returned :class:`CaptureResult` describes the
final consume node (same pattern as upstream ``matmul_rope``).
"""

import os

import torch
from torch import Tensor
import torch.distributed as dist

from blade.graph.ops import (
    AscendCOp,
    CaptureResult,
    KernelBundle,
    KernelType,
    OpNode,
    OpType,
    register,
)
from blade.graph.constants import kernel_object_path
from blade.graph.capture import OpNode as _OpNode  # noqa: F401  (kept for shim parity)
from blade.graph.capture.registry import _get_capture_context

from sgl_npu_mega.operators.python import blockrt_ops

ALL_GATHER = OpType.register("UNKNOWN")

_KERNEL_O = kernel_object_path("all_gather")

_onehot_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="all_gather_kernel",
    op_type=ALL_GATHER,
    kernel_type=KernelType.AscendC_VEC,
)

_publish_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="all_gather_publish_kernel",
    op_type=ALL_GATHER,
    kernel_type=KernelType.AscendC_VEC,
)

_consume_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="all_gather_consume_kernel",
    op_type=ALL_GATHER,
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


@register("mk_ascendc", op_type=ALL_GATHER, kernel_type=KernelType.AscendC_VEC)
class AllGatherOp(AscendCOp):
    schema = "all_gather(Tensor x, int dim=0) -> Tensor"
    # The concrete kernel name depends on the branch; each branch names it.
    kernel = "all_gather_kernel"
    kernel_object = "all_gather"

    def _rank_info(self):
        return dist.get_rank(), dist.get_world_size()

    def capture(self, x: Tensor, dim: int = 0):
        rank, world_size = self._rank_info()
        if dim != 1:
            raise ValueError(
                f"mk_ascendc.all_gather capture currently supports dim=1 only, got {dim}"
            )
        attrs = {"rank": rank, "rank_size": world_size}
        out_shape = list(x.shape)
        out_shape[dim] *= world_size
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        allgather_ranks = torch.empty((world_size,), dtype=x.dtype, device=x.device)
        if not _has_split_variant():
            return CaptureResult(
                inputs=[x, allgather_ranks],
                outputs=[out],
                options={"op_name": "all_gather", "kernel_bundle": _onehot_bundle,
                         "attrs": attrs},
            )
        if x.shape[0] <= 8 and os.getenv("MK_ALL_GATHER_ONEHOT", "1") != "0":
            return CaptureResult(
                inputs=[x, allgather_ranks],
                outputs=[out],
                options={"op_name": "all_gather_onehot", "kernel_bundle": _onehot_bundle,
                         "attrs": attrs},
            )
        stage = torch.empty_like(x)
        sync = torch.empty((_SYNC_I32,), dtype=torch.int32, device=x.device)
        # Auxiliary node first; the base class records the consume node described
        # by the CaptureResult below.
        _get_capture_context().record(OpNode.from_capture(
            op_name="all_gather_publish",
            inputs=[x, allgather_ranks],
            outputs=[stage, sync],
            kernel_bundle=_publish_bundle,
            attrs=attrs,
        ))
        return CaptureResult(
            inputs=[stage, sync, allgather_ranks],
            outputs=[out],
            options={"op_name": "all_gather_consume", "kernel_bundle": _consume_bundle,
                     "attrs": attrs},
        )

    def eager(self, x: Tensor, dim: int = 0):
        rank, world_size = self._rank_info()
        return blockrt_ops.all_gather(x, rank, world_size, use_shmem=True, dim=dim)
