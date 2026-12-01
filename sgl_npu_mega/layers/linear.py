"""BF16 projection layers using public Torch calls and TP output collection."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from sgl_npu_mega.operators import load_custom_operators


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
        return F.linear(x, self.weight)


class ParallelLinear(nn.Module):
    """TP-partitioned linear; EP ranks own independent model inputs."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        major: str = "row",
        dtype: torch.dtype = torch.bfloat16,
        total_tiles: int = -1,
        tp_size: int | None = None,
        tp_rank: int | None = None,
    ):
        super().__init__()
        self.tp_size = dist.get_world_size() if tp_size is None else tp_size
        self.tp_rank = dist.get_rank() if tp_rank is None else tp_rank
        if self.tp_size < 1 or not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("invalid TP size or rank for ParallelLinear")
        if self.tp_size > 1 and self.tp_size != dist.get_world_size():
            raise NotImplementedError("TP subgroups are not implemented")
        if out_dim % self.tp_size:
            raise ValueError("ParallelLinear output dimension must be TP divisible")
        if major == "row":
            out_dim = out_dim // self.tp_size
            self.weight = nn.Parameter(torch.empty(in_dim, out_dim, dtype=dtype))
        else:
            out_dim = out_dim // self.tp_size
            self.weight = nn.Parameter(torch.empty(out_dim, in_dim, dtype=dtype))
        self.rank = self.tp_rank
        self.world_size = self.tp_size
        self.major = major
        self.dtype = dtype
        self.total_tiles = total_tiles

    def forward(self, hidden_states: Tensor) -> Tensor:
        if self.major == "row":
            load_custom_operators()
            if self.dtype == torch.bfloat16:
                out = torch.ops.mk_ascendc.matmul(hidden_states, self.weight, self.total_tiles)
            elif self.dtype == torch.float8_e4m3fn:
                out = torch.ops.mk_ascendc.matmul_mxfp8(hidden_states, self.weight, self.total_tiles)
            else:
                raise RuntimeError(f"ParallelLinear {self.dtype=} not supported")
        else:
            if self.dtype == torch.bfloat16:
                out = F.linear(hidden_states, self.weight)
            else:
                raise RuntimeError(f"ParallelLinear {self.dtype=} not supported")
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
