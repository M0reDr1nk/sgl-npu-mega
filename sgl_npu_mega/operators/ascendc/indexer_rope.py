"""A5 GLM-5.2 DSA indexer interleaved RoPE.

GLM-5.2 sets ``indexer_rope_interleave=True``.  Each 128-wide head rotates
the first 64 values as 32 adjacent GPT-J pairs with a compact
``[cos(32), sin(32)]`` cache row and leaves the final 64 values unchanged.
"""

from typing import Tuple

import torch
from torch import Tensor

from blockrt.constants import kernel_object_path
from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context


_KERNEL_O = kernel_object_path("indexer_rope")
_KERNEL_NAME = "indexer_rope"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.INDEXER_ROPE,
    kernel_type=KernelType.AscendC_VEC,
)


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


def _impl_indexer_rope(
    position: Tensor,
    query: Tensor,
    key: Tensor,
    compact_cos_sin_cache: Tensor,
) -> Tuple[Tensor, Tensor]:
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
            "A5 indexer_rope cache must be BF16; "
            f"got {compact_cos_sin_cache.dtype}"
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

    ctx = _get_capture_context()
    if ctx is not None:
        out_q = torch.empty_like(query)
        out_k = torch.empty_like(key)
        node = OpNode.from_capture(
            op_name="indexer_rope",
            inputs=[position, query, key, compact_cos_sin_cache],
            outputs=[out_q, out_k],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(node)

    # Eager/reference path follows SGLang's GPT-J interleave math. Runtime
    # model execution uses the captured AscendC kernel above.
    return (
        _eager_interleave_rope(position, query, compact_cos_sin_cache),
        _eager_interleave_rope(position, key, compact_cos_sin_cache),
    )
