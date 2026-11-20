"""Linear layers — BF16 matmul and W4A8 quantized matmul.

Follows vLLM's ``ReplicatedLinear`` pattern:

* ``self.weight`` — always present, dtype and shape vary by mode.
* When ``quantized=True`` the caller provides the exact weight/scale shapes
  from the checkpoint (zero shape inference — ``forward`` does no processing).
* ``ParallelLinear``: distributed variant with ``all_gather`` (kept for
  Attention / MoE use).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor


class Linear(nn.Module):
    """Unified linear — BF16 matmul or W4A8 quant matmul.

    In quantized mode the caller passes the logical W4 NZ ``weight_shape`` and
    the physical ``scale_shape``. FP4x2 stores two logical values per uint8, so
    the Parameter allocation halves the first (K-block) dimension. During DAG
    capture ``batchmatmul`` restores the logical weight shape for the op host
    tiler without changing this physical allocation.

    Args:
        in_features:  Input dimension.
        out_features: Output dimension.
        quantized: If True, allocate quantised weight + scale buffers.
        weight_shape: Logical quantized-weight shape. For 4D W4 NZ this is
            ``[K_blocks, N_blocks, N_blk, K_blk]``; the allocated uint8 tensor
            uses ``K_blocks / 2`` in its first dimension.
        weight_dtype: Dtype for the quantised weight.
        scale_shape: Explicit shape for ``self.weight_scale``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        quantized: bool = False,
        weight_shape: Optional[Tuple[int, ...]] = None,
        weight_dtype: torch.dtype = torch.bfloat16,
        scale_shape: Optional[Tuple[int, ...]] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.quantized = quantized

        if quantized:
            w_shape = weight_shape or (out_features, in_features)
            w_shape1 = [i for i in w_shape]
            # Physical FP4x2 storage: two logical FP4 values per uint8. The
            # logical K-block dimension is restored per-op during capture.
            w_shape1[0] = int(w_shape1[0] // 2)
            self.weight = nn.Parameter(
                torch.empty(*w_shape1, dtype=weight_dtype),
                requires_grad=False,
            )
            if scale_shape:
                self.weight_scale = nn.Parameter(
                    torch.empty(*scale_shape, dtype=torch.uint8),
                    requires_grad=False,
                )
        else:
            self.weight = nn.Parameter(
                torch.empty(out_features, in_features, dtype=torch.bfloat16),
                requires_grad=False,
            )

    def forward(
        self,
        x: Tensor,
        scale: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass — zero weight manipulation.

        Args:
            x:     BF16 input ``[*, in_features]``, or
                   FP8/quantized input ``[M, in_features]`` when *scale* is given.
            scale: ``None`` → BF16 matmul via ``matmul_colmajor``.
                   ``E8M0 Tensor`` → W4A8 quantized path via ``batchmatmul``.

        Returns:
            BF16 output ``[*, out_features]``.
        """
        if scale is not None and hasattr(self, "weight_scale"):
            return torch.ops.mk_ascendc.batchmatmul(
                x, self.weight, scale, self.weight_scale
            )
        return torch.ops.mk_ascendc.matmul_colmajor(x, self.weight, 1)


class ParallelLinear(nn.Module):
    """Distributed linear — row/column partitioned with all_gather."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        major: str = "row",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        if major == "row":
            out_dim = out_dim // self.world_size
            self.weight = nn.Parameter(torch.empty(in_dim, out_dim, dtype=dtype))
        else:
            out_dim = out_dim // self.world_size
            self.weight = nn.Parameter(torch.empty(out_dim, in_dim, dtype=dtype))
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.major = major
        self.dtype = dtype

    def forward(self, hidden_states: Tensor) -> Tensor:
        if self.major == "row":
            if self.dtype == torch.bfloat16:
                out = torch.ops.mk_ascendc.matmul(hidden_states, self.weight)
            elif self.dtype == torch.float8_e4m3fn:
                out = torch.ops.mk_ascendc.matmul_mxfp8(hidden_states, self.weight)
            else:
                raise RuntimeError(f"ParallelLinear {self.dtype=} not supported")
        else:
            if self.dtype == torch.bfloat16:
                out = torch.ops.mk_ascendc.matmul_colmajor(hidden_states, self.weight, self.world_size)
            else:
                raise RuntimeError(f"ParallelLinear {self.dtype=} not supported")
        if self.world_size > 1:
            return torch.ops.mk_ascendc.all_gather(out, dim=1)
        return out

class GateLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_dtype = torch.float32
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        w_shape = [out_features, in_features]
        self.weight = nn.Parameter(
            torch.empty(w_shape, dtype=weight_dtype),
            requires_grad=False,
        )

    def forward(
        self,
        x: Tensor,
        scale: Optional[Tensor] = None,
    ) -> Tensor:
        return torch.ops.mk_ascendc.matmul_f32_bf16(x, self.weight)
