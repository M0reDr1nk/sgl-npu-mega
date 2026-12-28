"""``pack_scatter_dsa_c8_kv`` — fused AscendC C8 KV-cache pack & scatter.

Replaces the 1-AIV ``torch.cat`` + 2-AIV ``npu_scatter_nd_update_`` tail in
``NPUMLATokenToKVPool._set_kv_buffer_npu`` (``dsa_kv_cache_store_c8``) with a
single bit-exact byte-copy kernel launched across ``min(rows, vector_cores)``
AIV lanes.
"""

from __future__ import annotations

import logging
import torch
from torch import Tensor
import torch_npu

from bladert.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.ascendc._payload import ASCENDC_OPS

logger = logging.getLogger(__name__)
_PACK_SCATTER_KV = OpType.register("PACK_SCATTER_DSA_C8_KV")
_MAX_ROWS = 256
_WARNED_PAYLOAD_UNAVAILABLE = False


@register("mk_ascendc", op_type=_PACK_SCATTER_KV, kernel_type=KernelType.AscendC_VEC)
class PackScatterDsaC8KvOp(AscendCOp):
    """Pack FP8 latent, BF16 RoPE, and FP32 scales and scatter into C8 KV cache."""

    schema = (
        "pack_scatter_dsa_c8_kv(Tensor latent, Tensor rope, Tensor scale, "
        "Tensor slot_mapping, Tensor kv_cache, int blocks) -> Tensor"
    )
    kernel = "pack_scatter_dsa_c8_kv"

    def capture(
        self,
        latent: Tensor,
        rope: Tensor,
        scale: Tensor,
        slot_mapping: Tensor,
        kv_cache: Tensor,
        blocks: int,
    ) -> CaptureResult:
        """Record an in-place scatter into ``kv_cache``."""
        # Return a fresh detached alias so Session::buildOpGraph() sees distinct
        # input/output tensor IDs backed by the same storage (matching TiledOperator).
        return CaptureResult(
            inputs=[latent, rope, scale, slot_mapping, kv_cache],
            outputs=[kv_cache.detach()],
            options={"attrs": {"blocks": int(blocks), "num_slots": int(kv_cache.shape[0])}},
        )

    def eager(  # pylint: disable=unused-argument
        self,
        latent: Tensor,
        rope: Tensor,
        scale: Tensor,
        slot_mapping: Tensor,
        kv_cache: Tensor,
        blocks: int,
    ) -> Tensor:
        raise NotImplementedError("pack_scatter_dsa_c8_kv is capture-only")


def _max_vector_blocks(device) -> int:
    try:
        from sgl_npu_mega.operators.collectives.provider import (  # pylint: disable=import-outside-toplevel
            _vector_core_count,
        )

        if device.type == "npu" and device.index is not None:
            return min(72, max(1, int(_vector_core_count(device.index))))
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    return 64


def try_pack_scatter_dsa_c8_kv(
    kv_pool,
    layer_id: int,
    slot_mapping: Tensor,
    k_nope: Tensor,
    k_pe: Tensor,
    capture,
) -> bool:
    """Fuse C8 KV-cache pack+scatter under capture; return False to fall back."""
    global _WARNED_PAYLOAD_UNAVAILABLE
    if capture is None:
        return False
    if ASCENDC_OPS is None:
        if not _WARNED_PAYLOAD_UNAVAILABLE:
            _WARNED_PAYLOAD_UNAVAILABLE = True
            logger.warning(
                "pack_scatter_dsa_c8_kv payload unavailable; falling back to "
                "kv_pool.set_kv_buffer (torch.cat + scatter)"
            )
        return False
    if not getattr(kv_pool, "dsa_kv_cache_store_c8", False):
        return False
    quant_block_size = getattr(kv_pool, "quant_block_size", None)
    kv_lora_rank = getattr(kv_pool, "kv_lora_rank", None)
    qk_rope_head_dim = getattr(kv_pool, "qk_rope_head_dim", None)
    kv_cache_dim = getattr(kv_pool, "kv_cache_dim", None)
    if (
        quant_block_size != 128
        or kv_lora_rank is None
        or qk_rope_head_dim is None
        or kv_lora_rank % 32 != 0
        or (qk_rope_head_dim * 2) % 32 != 0
        or kv_cache_dim != kv_lora_rank + qk_rope_head_dim * 2 + (kv_lora_rank // 128) * 4
    ):
        return False

    latent = k_nope.reshape(-1, kv_lora_rank)
    rows = latent.shape[0]
    if rows <= 0 or rows > _MAX_ROWS:
        return False
    if slot_mapping.dtype not in (torch.int32, torch.int64) or slot_mapping.numel() != rows:
        return False
    if k_pe.numel() != rows * qk_rope_head_dim:
        return False

    k_buf = kv_pool.k_buffer[kv_pool._kv_local_offset(layer_id)]
    if not k_buf.is_contiguous() or k_buf.element_size() != 1:
        return False
    if not (k_nope.device == k_pe.device == slot_mapping.device == k_buf.device):
        return False
    # Detach per-layer slice from a stacked 5D k_buffer so BladeRT resolves each
    # layer to its own storage offset rather than aliasing Layer 0 under no_grad().
    kv_cache_u8 = k_buf.view(-1, kv_cache_dim).view(torch.uint8).detach()

    quantized, scale = torch_npu.npu_dynamic_quant(
        latent.reshape(-1, quant_block_size), dst_type=kv_pool.dtype,
    )
    latent_u8 = quantized.reshape(rows, kv_lora_rank).contiguous().view(torch.uint8)
    rope_u8 = k_pe.to(torch.bfloat16).reshape(rows, qk_rope_head_dim).contiguous().view(torch.uint8)
    scale_u8 = (
        scale.to(torch.float32)
        .reshape(rows, kv_lora_rank // quant_block_size)
        .contiguous()
        .view(torch.uint8)
    )
    loc = slot_mapping.reshape(-1).contiguous()
    blocks = min(rows, _max_vector_blocks(k_buf.device))
    written = torch.ops.mk_ascendc.pack_scatter_dsa_c8_kv(
        latent_u8, rope_u8, scale_u8, loc, kv_cache_u8, blocks,
    )
    capture.retain_output(written)
    return True
