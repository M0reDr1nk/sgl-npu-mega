"""``allreduce`` — AscendC shared-memory one-shot allreduce.

M<=8 uses one fused op by default except the TP8 BF16 [1, 6144] path.
MK_ALLREDUCE_ONEHOT=0 opts out. TP8 BF16 inputs of width 6144 whose token
count is a multiple of 8 (rank size) and at least 64 use the RSAG
chain by default. Everything else retains
publish/consume. When rank size divides the token count, per-chunk schema
regions give upstream/downstream tiles fine-grained edges. The
publish→consume edge stays all-to-all as an AIV FIFO-deadlock guard.
"""

import os
from typing import Tuple

import torch
import torch.distributed as dist
from torch import Tensor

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
from blade.graph.capture.registry import _get_capture_context

from sgl_npu_mega.operators.python import blockrt_ops

ALLREDUCE = OpType.register("UNKNOWN")

_KERNEL_O = kernel_object_path("all_reduce")

_onehot_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="allreduce_kernel",
    op_type=ALLREDUCE,
    kernel_type=KernelType.AscendC_VEC,
)

_publish_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="allreduce_publish_kernel",
    op_type=ALLREDUCE,
    kernel_type=KernelType.AscendC_VEC,
)

_consume_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="allreduce_consume_kernel",
    op_type=ALLREDUCE,
    kernel_type=KernelType.AscendC_VEC,
)

# sync layout: (2*R*R + R) slots * 16 i32 words, R=kMaxRank=8
_SYNC_I32 = (2 * 8 * 8 + 8) * 16

# Second A5 implementation: ordered RSAG (stage/scatter/publish/gather).
# Default-on for every TP8 BF16 [M,6144] whose M is a multiple of rank_size=8
# and at least rank_size**2=64: each PE owns an equal M/8-row shard and the
# eight scatter tiles split it as evenly as possible (M/8 % 8 tiles take one
# extra row), so the flag layout and per-tile UB slots are unchanged by M.
# Matching megakernel_opt's unconditional dispatch avoids the
# publish/consume chain whose coarse-edge serialization is measurably slower
# at BS8 TP8. Set MK_ALLREDUCE_RSAG=0 to force the publish/consume fallback.
# Dispatch keys on this invocation's tensor geometry, so a process can cache
# graphs of either variant side by side.
_rsag_bundles = {
    phase: KernelBundle(
        kernel_fn=_KERNEL_O,
        kernel_name=f"allreduce_rsag_{phase}_kernel",
        op_type=ALLREDUCE,
        kernel_type=KernelType.AscendC_VEC,
    )
    for phase in ("stage", "scatter", "publish", "gather")
}


def _has_split_variant() -> bool:
    """Whether this build registered the publish/consume (and onehot) variants.

    A3 keeps only the fused ``all_reduce`` op; A5 registers the split chain.
    """
    try:
        from ascendmk_rt import has_operator
    except ImportError:
        return True
    return has_operator("all_reduce_publish")


def _rsag_geometry(x: torch.Tensor) -> int:
    """Token rows schedulable by RSAG, or 0 when it cannot take this input."""
    shape = tuple(x.shape)
    if len(shape) != 2 or shape[1] != 6144:
        return 0
    rows = shape[0]
    # Equal shards need M % rank_size == 0; eight positive scatter runs need
    # M >= rank_size**2.
    return rows if rows >= 64 and rows % 8 == 0 else 0


@register("mk_ascendc", op_type=ALLREDUCE, kernel_type=KernelType.AscendC_VEC)
class AllreduceOp(AscendCOp):
    schema = "allreduce(Tensor x) -> Tensor"
    kernel = "allreduce_kernel"
    kernel_object = "all_reduce"

    def _rank_info(self) -> Tuple[int, int]:
        return dist.get_rank(), dist.get_world_size()

    def capture(self, x: Tensor) -> CaptureResult:
        rank, world_size = self._rank_info()
        attrs = {"rank": rank, "rank_size": world_size}
        out = torch.empty_like(x)

        if not _has_split_variant():
            return CaptureResult(
                inputs=[x],
                outputs=[out],
                options={
                    "op_name": "all_reduce",
                    "kernel_bundle": _onehot_bundle,
                    "attrs": attrs,
                },
            )

        rsag_rows = 0
        if (os.getenv("MK_ALLREDUCE_RSAG", "1") != "0" and world_size == 8
                and x.dtype == torch.bfloat16):
            rsag_rows = _rsag_geometry(x)

        if rsag_rows:
            stage = torch.empty_like(x)
            state = torch.empty((4 * 8 * 16,), dtype=torch.int32, device=x.device)
            owned = torch.empty((rsag_rows // 8, 6144), dtype=x.dtype, device=x.device)
            published = torch.empty((1,), dtype=torch.int32, device=x.device)
            ctx = _get_capture_context()
            for phase, inputs, outputs in (
                ("stage", [x], [stage, state]),
                ("scatter", [stage, state], [owned]),
                ("publish", [owned, state], [published]),
            ):
                ctx.record(OpNode.from_capture(
                    op_name=f"all_reduce_rsag_{phase}",
                    inputs=inputs,
                    outputs=outputs,
                    kernel_bundle=_rsag_bundles[phase],
                    attrs=attrs,
                ))
            return CaptureResult(
                inputs=[owned, state, published],
                outputs=[out],
                options={
                    "op_name": "all_reduce_rsag_gather",
                    "kernel_bundle": _rsag_bundles["gather"],
                    "attrs": attrs,
                },
            )

        glm_tp8 = world_size == 8 and x.dtype == torch.bfloat16
        # Keep the Q1 publish/consume path alongside Q8 double-bank onehot.
        glm_q1 = glm_tp8 and tuple(x.shape) == (1, 6144)
        if (
            not glm_q1
            and x.shape[0] <= 8
            and os.getenv("MK_ALLREDUCE_ONEHOT", "1") != "0"
        ):
            attrs["double_bank"] = int(glm_tp8 and tuple(x.shape) == (8, 6144))
            return CaptureResult(
                inputs=[x],
                outputs=[out],
                options={
                    "op_name": "all_reduce_onehot",
                    "kernel_bundle": _onehot_bundle,
                    "attrs": attrs,
                },
            )

        # Placeholders only; Session keeps Shmem* pools from the schema once
        # these intermediate capture addresses are released.
        stage = torch.empty_like(x)
        sync = torch.empty((_SYNC_I32,), dtype=torch.int32, device=x.device)
        _get_capture_context().record(OpNode.from_capture(
            op_name="all_reduce_publish",
            inputs=[x],
            outputs=[stage, sync],
            kernel_bundle=_publish_bundle,
            attrs=attrs,
        ))
        return CaptureResult(
            inputs=[stage, sync],
            outputs=[out],
            options={
                "op_name": "all_reduce_consume",
                "kernel_bundle": _consume_bundle,
                "attrs": attrs,
            },
        )

    def eager(self, x: Tensor):
        rank, world_size = self._rank_info()
        return blockrt_ops.allreduce_shmem(x, rank, world_size)
