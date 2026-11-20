"""``mask_embedding`` — AscendC token-id speculative vocab offsetting + mask.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.

Semantics per token-id ``idx`` (INT64 ``[M, numCol]``)::

    in_org(idx)   = (idx >= org_vocab_start_index) && (idx < org_vocab_end_index)
    in_added(idx) = (idx >= added_vocab_start_index) && (idx < added_vocab_end_index)
    in_vocab(idx) = in_org(idx) || in_added(idx)
    y[idx]    = (idx - (in_org*org_start + in_added*added_offset_val)) * in_vocab(idx)
    mask[idx] = in_vocab(idx) ? 1 : 0

where ``added_offset_val = added_start - org_end - org_start - padding`` (computed
by the C++ tiling func from the five vocab-range attributes).  Outputs are
``y`` (INT64, same shape as ``x``) and ``mask`` (UINT8, same shape).
"""

from typing import List, Tuple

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
_KERNEL_O = kernel_object_path("mask_embedding")
_KERNEL_NAME = "mask_embedding"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ELEMENTWISE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_mask_embedding(
    x: Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> Tuple[Tensor, Tensor]:
    """Capture-aware AscendC mask_embedding.

    Args:
        x: Input token ids, shape ``(M, numCol)``, dtype int64.
        org_vocab_start_index: Start (inclusive) of the original vocab range.
        org_vocab_end_index: End (exclusive) of the original vocab range.
        num_org_vocab_padding: Padding known to the tiling func; participates
            in ``added_offset_val`` (``added_start - org_end - org_start``
            minus this value).
        added_vocab_start_index: Start (inclusive) of the added vocab range.
        added_vocab_end_index: End (exclusive) of the added vocab range.

    Returns:
        ``(y, mask)``: ``y`` — offset token ids, same shape/dtype as ``x``;
        ``mask`` — UINT8 ``[M, numCol]``, 1 for in-vocab ids else 0.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        y = torch.empty_like(x)
        mask = torch.zeros(
            x.shape, dtype=torch.uint8, device=x.device,
        )
        opnode = OpNode.from_capture(
            op_name="mask_embedding",
            inputs=[x],
            outputs=[y, mask],
            kernel_bundle=_kernel_bundle,
            attrs={
                "org_vocab_start_index": int(org_vocab_start_index),
                "org_vocab_end_index": int(org_vocab_end_index),
                "num_org_vocab_padding": int(num_org_vocab_padding),
                "added_vocab_start_index": int(added_vocab_start_index),
                "added_vocab_end_index": int(added_vocab_end_index),
            },
        )
        return ctx.record(opnode)

    return blockrt_ops.mask_embedding(
        x,
        org_vocab_start_index,
        org_vocab_end_index,
        num_org_vocab_padding,
        added_vocab_start_index,
        added_vocab_end_index,
    )
