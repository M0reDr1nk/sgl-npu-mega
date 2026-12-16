"""``pack_scatter_dsa_c8_kv`` — fused AscendC C8 KV-cache pack & scatter.

Replaces the 1-AIV ``torch.cat`` + 2-AIV ``npu_scatter_nd_update_`` tail in
``NPUMLATokenToKVPool._set_kv_buffer_npu`` (``dsa_kv_cache_store_c8``) with a
single bit-exact byte-copy kernel launched across ``min(rows, vector_cores)``
AIV lanes.
"""

from __future__ import annotations

import torch
from torch import Tensor
import torch_npu

from bladert.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.ascendc._payload import ASCENDC_OPS

_PACK_SCATTER_KV = OpType.register("PACK_SCATTER_DSA_C8_KV")
_MAX_ROWS = 256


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
        return CaptureResult(
            inputs=[latent, rope, scale, slot_mapping],
            outputs=[kv_cache],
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


def try_pack_scatter_dsa_c8_kv(
    kv_pool,
    layer_id: int,
    slot_mapping: Tensor,
    k_nope: Tensor,
    k_pe: Tensor,
    capture,
) -> bool:
    """Fuse C8 KV-cache pack+scatter under capture; return False to fall back."""
    if capture is None or ASCENDC_OPS is None:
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
        or kv_cache_dim != kv_lora_rank + qk_rope_head_dim * 2 + (kv_lora_rank // 128) * 4
    ):
        return False

    latent = k_nope.reshape(-1, kv_lora_rank)
    rows = latent.shape[0]
    if rows <= 0 or rows > _MAX_ROWS:
        return False
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        return False

    k_buf = kv_pool.k_buffer[kv_pool._kv_local_offset(layer_id)]
    if not k_buf.is_contiguous():
        return False
    kv_cache_u8 = k_buf.view(-1, kv_cache_dim).view(torch.uint8)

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
    written = torch.ops.mk_ascendc.pack_scatter_dsa_c8_kv(
        latent_u8, rope_u8, scale_u8, loc, kv_cache_u8, min(rows, 72),
    )
    capture.retain_output(written)
    return True
