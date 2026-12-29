"""Capture-only contiguous last-dimension split for MLA projections."""

from __future__ import annotations

import logging
from functools import cache

import torch
from torch import Tensor

from bladert.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.paths import resolve_operator_home

from ._payload import ASCENDC_OPS

_DMA_ALIGN_ELEMS = 16  # 32 bytes for BF16
_MAX_ROW_ELEMS = 8192  # 16 KiB BF16 row
_MAX_BLOCKS = 64

logger = logging.getLogger(__name__)


@register("mk_ascendc", op_type=OpType.register("SPLIT_LAST_DIM"), kernel_type=KernelType.AscendC_VEC)
class SplitLastDimOp(AscendCOp):
    """Split a contiguous 2D BF16 tensor along the last dimension into two contiguous tensors."""

    kernel = "split_last_dim"
    schema = "split_last_dim(Tensor x, int first_width, int blocks) -> (Tensor, Tensor)"

    def capture(self, x: Tensor, first_width: int, blocks: int) -> CaptureResult:
        second_width = x.shape[1] - int(first_width)
        first = torch.empty((x.shape[0], int(first_width)), dtype=x.dtype, device=x.device)
        second = torch.empty((x.shape[0], second_width), dtype=x.dtype, device=x.device)
        return CaptureResult(
            inputs=[x],
            outputs=[first, second],
            options={"attrs": {"first_width": int(first_width), "blocks": int(blocks)}},
        )

    def eager(self, *args, **kwargs):
        raise NotImplementedError("split_last_dim is capture-only")


@cache
def _available() -> bool:
    if ASCENDC_OPS is None or not (resolve_operator_home() / "kernels" / "split_last_dim.o").is_file():
        logger.warning("split_last_dim payload missing; falling back to index_select")
        return False
    return True


def _supported(projected: Tensor, first_width: int) -> bool:
    if projected.device.type != "npu" or projected.dtype != torch.bfloat16:
        return False
    if not projected.is_contiguous() or projected.ndim < 2:
        return False
    total_width = projected.shape[-1]
    second_width = total_width - first_width
    if first_width <= 0 or second_width <= 0 or total_width > _MAX_ROW_ELEMS:
        return False
    if first_width % _DMA_ALIGN_ELEMS != 0 or second_width % _DMA_ALIGN_ELEMS != 0:
        return False
    rows = projected.numel() // total_width
    return rows > 0


def try_split_last_dim(
    projected: Tensor, first_width: int, capture
) -> tuple[Tensor, Tensor] | None:
    if capture is None or not _available() or not _supported(projected, int(first_width)):
        return None
    fw = int(first_width)
    total_width = projected.shape[-1]
    sw = total_width - fw
    lead_shape = projected.shape[:-1]
    rows = projected.numel() // total_width
    blocks = min(rows, _MAX_BLOCKS)
    # Keep blocks even when >= 24 so 2-thread bcFwAiv splits cleanly on A5.
    if blocks >= 24 and (blocks & 1):
        blocks -= 1
    first_2d, second_2d = torch.ops.mk_ascendc.split_last_dim(
        projected.view(rows, total_width), fw, blocks
    )
    return first_2d.view(*lead_shape, fw), second_2d.view(*lead_shape, sw)
