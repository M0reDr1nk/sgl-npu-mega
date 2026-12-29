"""``pack_scatter_dsa_index_k_fold`` — fused Hadamard + FP8 quant + index_k scatter.

Extends :mod:`pack_scatter_dsa_index_k` one step upstream: instead of receiving
the already-quantized FP8 rows, the kernel takes the BF16 post-RoPE ``rotated_k``
rows and folds the normalized 128x128 Hadamard rotation and the symmetric
per-token FP8 e4m3 dynamic quantization into the scatter. That removes the
``F.linear`` and ``npu_dynamic_quant`` graph nodes from the indexer key path.

Capture-only, like the op it extends: the Python side records an OpNode and the
graph runtime dispatches the pre-compiled kernel.
"""

from __future__ import annotations

import logging
from functools import cache

import torch
from torch import Tensor

from bladert.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.ascendc._payload import ASCENDC_OPS
from sgl_npu_mega.operators.ascendc.pack_scatter_dsa_c8_kv import _max_vector_blocks
from sgl_npu_mega.paths import resolve_operator_home

_INDEX_K_FOLD = OpType.register("PACK_SCATTER_DSA_INDEX_K_FOLD")
_MAX_ROWS = 256
_INDEX_HEAD_DIM = 128


@cache
def _payload_available() -> bool:
    if (resolve_operator_home() / "kernels" / "pack_scatter_dsa_index_k_fold.o").is_file():
        return True
    logging.getLogger(__name__).warning(
        "pack_scatter_dsa_index_k_fold payload missing, using the existing quantize + cache updates"
    )
    return False


@register("mk_ascendc", op_type=_INDEX_K_FOLD, kernel_type=KernelType.AscendC_VEC)
class PackScatterDsaIndexKFoldOp(AscendCOp):
    """Rotate, quantize and scatter index_k rows and scales into two cache aliases."""

    schema = (
        "pack_scatter_dsa_index_k_fold(Tensor k, Tensor slot_mapping, "
        "Tensor(a) k_cache, Tensor(b) scale_cache, int blocks, int fold) "
        "-> (Tensor(a), Tensor(b))"
    )
    kernel = "pack_scatter_dsa_index_k_fold"

    def capture(
        self,
        k: Tensor,
        slot_mapping: Tensor,
        k_cache: Tensor,
        scale_cache: Tensor,
        blocks: int,
        fold: int,
    ) -> CaptureResult:
        """Record in-place byte writes into the two cache aliases."""
        return CaptureResult(
            inputs=[k, slot_mapping, k_cache, scale_cache],
            outputs=[k_cache.detach(), scale_cache.detach()],
            options={
                "attrs": {
                    "blocks": int(blocks),
                    "num_slots": int(k_cache.shape[0]),
                    "fold": int(fold),
                }
            },
        )

    def eager(  # pylint: disable=unused-argument
        self,
        k: Tensor,
        slot_mapping: Tensor,
        k_cache: Tensor,
        scale_cache: Tensor,
        blocks: int,
        fold: int,
    ):
        raise NotImplementedError("pack_scatter_dsa_index_k_fold is capture-only")


def _supported(
    k: Tensor,
    slot_mapping: Tensor,
    k_cache: Tensor,
    scale_cache: Tensor,
):
    """Validate the BF16 index_k input and the fixed FP8 / FP32 cache layout."""
    if k.device.type != "npu":
        return None
    if k.device != slot_mapping.device:
        return None
    if k.device != k_cache.device or k.device != scale_cache.device:
        return None
    if (
        k.dtype != torch.bfloat16
        or k.ndim != 2
        or k.shape[1] != _INDEX_HEAD_DIM
        or not k.is_contiguous()
    ):
        return None
    rows = k.shape[0]
    if rows <= 0 or rows > _MAX_ROWS:
        return None
    if slot_mapping.dtype not in (torch.int32, torch.int64) or slot_mapping.numel() != rows:
        return None
    if (
        k_cache.dtype != torch.float8_e4m3fn
        or k_cache.ndim != 2
        or k_cache.shape[1] != _INDEX_HEAD_DIM
        or not k_cache.is_contiguous()
    ):
        return None
    slots = k_cache.shape[0]
    if slots <= 0 or slots > 0xFFFFFFFF:
        return None
    if (
        scale_cache.dtype != torch.float32
        or scale_cache.ndim != 2
        or scale_cache.shape != (slots, 1)
        or not scale_cache.is_contiguous()
    ):
        return None
    return rows, slots


def try_pack_scatter_dsa_index_k_fold(
    capture,
    k_cache: Tensor,
    scale_cache: Tensor,
    slot_mapping: Tensor,
    k: Tensor,
    fold: int = 1,
):
    """Fuse the rotation, quantization and both cache writes under capture.

    ``fold`` selects whether the kernel applies the normalized Hadamard
    (``1``, the DSA indexer key path) or quantizes an already-rotated row
    (``0``). Returns ``None`` to fall back to ``_quantize_indexer`` plus the
    plain pack/scatter.
    """
    if capture is None or ASCENDC_OPS is None or not _payload_available():
        return None
    validated = _supported(k, slot_mapping, k_cache, scale_cache)
    if validated is None:
        return None
    rows, _ = validated

    slot_1d = slot_mapping.reshape(-1)
    if not slot_1d.is_contiguous():
        slot_1d = slot_1d.contiguous()
    # Pass the real element dtypes/shapes: BladeRT resolves dtype views to
    # their base tensor for graph edges, so byte views would inherit the
    # producer dtype. The tiling converts element counts to row bytes.
    # Detach the per-layer cache slices so each slice keeps its own storage
    # offset instead of aliasing layer 0.
    k_cache_in = k_cache.detach()
    scale_cache_in = scale_cache.detach()
    blocks = min(rows, _max_vector_blocks(k_cache.device))
    k_written, scale_written = torch.ops.mk_ascendc.pack_scatter_dsa_index_k_fold(
        k, slot_1d, k_cache_in, scale_cache_in, blocks, int(fold),
    )
    capture.retain_output(k_written)
    capture.retain_output(scale_written)
    return k_written, scale_written
