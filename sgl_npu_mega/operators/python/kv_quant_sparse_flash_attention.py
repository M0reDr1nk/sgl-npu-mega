"""``kv_quant_sparse_flash_attention`` — AscendC sparse attention."""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

KVQUANTSPARSEFLASHATTENTION = OpType.register("KVQUANTSPARSEFLASHATTENTION")


@register("mk_ascendc", op_type=KVQUANTSPARSEFLASHATTENTION, kernel_type=KernelType.AscendC_MIX)
class KvQuantSparseFlashAttentionOp(AscendCOp):
    schema = "kv_quant_sparse_flash_attention(Tensor query, Tensor key, Tensor value, Tensor sparse_indices, Tensor block_table, Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_kv, float scale_value, int sparse_mode, int rope_head_dim, bool contiguous_indices=False) -> Tensor"
    kernel = "kv_quant_sparse_flash_attention"

    def capture(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        sparse_indices: Tensor,
        block_table: Tensor,
        actual_seq_lengths_query: Tensor,
        actual_seq_lengths_kv: Tensor,
        scale_value: float = 1.0,
        sparse_mode: int = 3,
        rope_head_dim: int = 64,
        contiguous_indices: bool = False,
    ):
        output = torch.empty(
            (query.shape[0], query.shape[1], query.shape[2], query.shape[3] - rope_head_dim),
            dtype=query.dtype,
            device=query.device,
        )
        return CaptureResult(
            inputs=[
                query,
                key,
                value,
                sparse_indices,
                block_table,
                actual_seq_lengths_query,
                actual_seq_lengths_kv,
            ],
            outputs=[output],
            options={
                "op_name": self.kernel,
                "attrs": {
                    "layout_query": "BSND",
                    "layout_kv": "PA_BSND",
                    "sparse_mode": sparse_mode,
                    "scale_value": scale_value,
                    "contiguous_indices": int(contiguous_indices),
                },
            },
        )

    def eager(
        self,
        query,
        key,
        value,
        sparse_indices,
        block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        scale_value=1.0,
        sparse_mode=3,
        rope_head_dim=64,
        contiguous_indices=False,
    ):
        if contiguous_indices:
            raise NotImplementedError("Contiguous SFA indices require DAG capture.")
        return blockrt_ops.kv_quant_sparse_flash_attention(
            query,
            key,
            value,
            sparse_indices,
            block_table,
            actual_seq_lengths_query,
            actual_seq_lengths_kv,
            scale_value,
            sparse_mode,
            rope_head_dim,
        )
