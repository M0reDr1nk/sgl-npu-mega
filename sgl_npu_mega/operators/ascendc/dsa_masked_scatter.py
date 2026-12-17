"""Capture-only DSA cache update with a replayed, storage-aliased output."""

import logging
from functools import cache

import torch
from bladert.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.paths import resolve_operator_home

from ._payload import ASCENDC_OPS

_MAX_ROWS = 128
_MAX_ROW_BYTES = 4096


@register("mk_ascendc", op_type=OpType.register("DSA_MASKED_SCATTER"), kernel_type=KernelType.AscendC_VEC)
class DsaMaskedScatterOp(AscendCOp):
    """Expose the external table as a distinct output ID on the same storage."""

    kernel = "dsa_masked_scatter"
    schema = (
        "dsa_masked_scatter(Tensor(a) table, Tensor rows, Tensor mask, Tensor values, "
        "bool protect_zero=False) -> Tensor(a)"
    )

    def capture(self, table, rows, mask, values, protect_zero=False):
        # The dispatcher call is read-only. BladeRT schedules the deferred in-place
        # write using the input/output storage alias and the retained output ID.
        return CaptureResult(
            inputs=[table, rows, mask, values],
            outputs=[table.detach()],
            options={"attrs": {"protect_zero": int(protect_zero), "blocks": min(rows.numel(), 32)}},
        )

    def eager(self, *args, **kwargs):
        raise NotImplementedError("dsa_masked_scatter is capture-only")


@cache
def _available():
    if ASCENDC_OPS is None or not (resolve_operator_home() / "kernels" / "dsa_masked_scatter.o").is_file():
        logging.getLogger(__name__).warning("GLM-5.3-Flash masked scatter payload missing, using the existing cache update")
        return False
    return True


def _supported(table, rows, mask, values):
    n = rows.numel()
    return (
        table.ndim in (1, 2) and 0 < table.shape[0] <= 0xFFFFFFFF and 0 < n <= _MAX_ROWS
        and table.dtype in (torch.bfloat16, torch.float32) and values.dtype == table.dtype
        and 0 < (table.shape[1] if table.ndim == 2 else 1) * table.element_size() <= _MAX_ROW_BYTES
        and rows.shape == (n,) and rows.dtype in (torch.int32, torch.int64)
        and mask.shape in ((n,), (n, 1)) and mask.dtype in (torch.bool, torch.uint8)
        and values.shape == (n, *table.shape[1:])
        and all(t.is_contiguous() and t.device == table.device for t in (table, rows, mask, values))
    )


def try_dsa_masked_scatter(capture, table, rows, mask, values, *, protect_zero=False):
    if capture is None or table.device.type != "npu" or not _available() or not _supported(table, rows, mask, values):
        return None
    # Normalize rank and reinterpret the one-byte mask without a Cast node.
    table_2d = table.view(table.shape[0], -1)
    mask_bytes = mask.view(torch.uint8).view(-1) if mask.dtype == torch.bool else mask.view(-1)
    written = torch.ops.mk_ascendc.dsa_masked_scatter(
        table_2d, rows, mask_bytes, values.view(rows.numel(), -1), protect_zero,
    )
    capture.retain_output(written)
    return written.view_as(table)
