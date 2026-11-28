"""A5 GLM-5.2 DSA indexer interleaved RoPE.

Each 128-wide head rotates its first 64 values as 32 adjacent GPT-J pairs and
leaves the final 64 values unchanged.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

INDEXER_ROPE = OpType.register("INDEXER_ROPE")


def _eager_interleave_rope(
    position: Tensor,
    x: Tensor,
    compact_cos_sin_cache: Tensor,
) -> Tensor:
    if x.ndim != 2 or x.shape[-1] % 128 != 0:
        raise ValueError(
            "indexer_rope expects a flattened [tokens, heads * 128] tensor; "
            f"got shape={tuple(x.shape)}"
        )
    cache = compact_cos_sin_cache.index_select(0, position.long())
    cos, sin = cache.chunk(2, dim=-1)
    x_heads = x.reshape(x.shape[0], -1, 128)
    x_rope = x_heads[..., :64]
    x_nope = x_heads[..., 64:]
    x_even = x_rope[..., 0::2]
    x_odd = x_rope[..., 1::2]
    out_even = x_even * cos.unsqueeze(1) - x_odd * sin.unsqueeze(1)
    out_odd = x_odd * cos.unsqueeze(1) + x_even * sin.unsqueeze(1)
    rotated = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return torch.cat((rotated, x_nope), dim=-1).reshape_as(x)


@register("mk_ascendc", op_type=INDEXER_ROPE, kernel_type=KernelType.AscendC_VEC)
class IndexerRopeOp(AscendCOp):
    schema = "indexer_rope(Tensor position, Tensor query, Tensor key, Tensor compact_cos_sin_cache) -> (Tensor, Tensor)"
    kernel = "indexer_rope"

    def _preflight(self, position, query, key, compact_cos_sin_cache) -> None:
        """Validation that used to precede both capture and eager execution."""
        if position.dtype != torch.int64 or position.ndim != 1:
            raise TypeError(
                "indexer_rope position must be a 1-D int64 tensor; "
                f"got dtype={position.dtype}, shape={tuple(position.shape)}"
            )
        if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16:
            raise TypeError(
                "A5 indexer_rope currently supports BF16 Q/K only; "
                f"got query={query.dtype}, key={key.dtype}"
            )
        if compact_cos_sin_cache.dtype != torch.bfloat16:
            raise TypeError(
                f"A5 indexer_rope cache must be BF16; got {compact_cos_sin_cache.dtype}"
            )
        if query.ndim != 2 or key.ndim != 2:
            raise ValueError(
                "indexer_rope Q/K must be flattened 2-D tensors; "
                f"got query={tuple(query.shape)}, key={tuple(key.shape)}"
            )
        if query.shape[0] != position.numel() or key.shape[0] != position.numel():
            raise ValueError(
                "indexer_rope token counts must match position; "
                f"position={position.numel()}, query={query.shape[0]}, "
                f"key={key.shape[0]}"
            )
        if query.shape[1] % 128 or key.shape[1] % 128:
            raise ValueError(
                "indexer_rope Q/K widths must be multiples of head_dim=128; "
                f"got query={query.shape[1]}, key={key.shape[1]}"
            )
        if compact_cos_sin_cache.ndim != 2 or compact_cos_sin_cache.shape[-1] != 64:
            raise ValueError(
                "indexer_rope cache must have shape [positions, 64] containing "
                f"[cos(32), sin(32)]; got {tuple(compact_cos_sin_cache.shape)}"
            )

    def capture(self, position: Tensor, query: Tensor, key: Tensor, compact_cos_sin_cache: Tensor):
        self._preflight(position, query, key, compact_cos_sin_cache)
        out_q = torch.empty_like(query)
        out_k = torch.empty_like(key)
        return CaptureResult(
            inputs=[position, query, key, compact_cos_sin_cache],
            outputs=[out_q, out_k],
        )

    def eager(self, position: Tensor, query: Tensor, key: Tensor, compact_cos_sin_cache: Tensor):
        self._preflight(position, query, key, compact_cos_sin_cache)
        return (
            _eager_interleave_rope(position, query, compact_cos_sin_cache),
            _eager_interleave_rope(position, key, compact_cos_sin_cache),
        )
