import torch
import torch.nn as nn
import torch.distributed as dist

class AllReduce(nn.Module):
    def __init__(self, tp_size: int | None = None) -> None:
        super().__init__()
        self.tp_size = dist.get_world_size() if tp_size is None else tp_size
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = self.tp_size
        if self.tp_size < 1:
            raise ValueError("tp_size must be positive")
        if self.tp_size > 1 and self.tp_size != dist.get_world_size():
            raise NotImplementedError("TP subgroup AllReduce is not implemented")

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        if self.tp_size == 1:
            return x
        result = torch.ops._c10d_functional.all_reduce(x, "sum", dist.group.WORLD.group_name)
        return torch.ops._c10d_functional.wait_tensor(result)
