"""BF16 projection layers using public Torch calls and TP output collection."""

from __future__ import annotations

from typing import Literal

import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F
from torch import Tensor


class Linear(nn.Module):
    """BF16 projection through Torch; quantized layers live in quant_linear."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.bfloat16),
            requires_grad=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply the dense projection ``x @ weight.T``."""
        return F.linear(x, self.weight)


class ParallelLinear(nn.Module):
    """Shard output features over TP, independently of weight storage order.

    Row layout stores [in, local_out], col layout stores [local_out, in].
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        weight_layout: Literal["row", "col"] | None = None,
        dtype: torch.dtype = torch.bfloat16,
        tp_size: int | None = None,
        tp_rank: int | None = None,
        *,
        major: str | None = None,
    ):
        super().__init__()
        if major is not None:
            if weight_layout is not None and weight_layout != major:
                raise ValueError("major and weight_layout disagree")
            weight_layout = major
        if weight_layout is None:
            weight_layout = "row"
        if weight_layout not in ("row", "col"):
            raise ValueError("weight_layout must be 'row' or 'col'")
        self.tp_size = dist.get_world_size() if tp_size is None else tp_size
        self.tp_rank = dist.get_rank() if tp_rank is None else tp_rank
        if self.tp_size < 1 or not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("invalid TP size or rank for ParallelLinear")
        if self.tp_size > 1 and self.tp_size != dist.get_world_size():
            raise NotImplementedError("TP subgroups are not implemented")
        if out_dim % self.tp_size:
            raise ValueError("ParallelLinear output dimension must be TP divisible")
        local_out = out_dim // self.tp_size
        shape = (in_dim, local_out) if weight_layout == "row" else (local_out, in_dim)
        self.weight = nn.Parameter(torch.empty(shape, dtype=dtype))
        self.rank = self.tp_rank
        self.world_size = self.tp_size
        self.weight_layout = weight_layout
        self.dtype = dtype

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Project inputs and all-gather the TP-partitioned output."""
        if self.dtype != torch.bfloat16:
            raise RuntimeError(f"ParallelLinear {self.dtype=} not supported")
        # Preserve the checkpoint layout; Torch handles its transpose view.
        weight = self.weight.t() if self.weight_layout == "row" else self.weight
        out = F.linear(hidden_states, weight)
        if self.tp_size == 1:
            return out
        matrix = out.reshape(-1, out.shape[-1])
        gathered = torch.ops._c10d_functional.all_gather_into_tensor(
            matrix.unsqueeze(0), self.tp_size, dist.group.WORLD.group_name,
        )
        gathered = torch.ops._c10d_functional.wait_tensor(gathered)
        token_major = gathered.transpose(0, 1)
        if not token_major.is_contiguous():
            token_major = torch.permute_copy(gathered, (1, 0, 2))
        return token_major.reshape(*out.shape[:-1], -1)
