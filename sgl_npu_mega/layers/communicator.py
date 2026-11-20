import torch
import torch.nn as nn
import torch.distributed as dist

class AllReduce(nn.Module):
    def __init__(self,
                 )->None:
        super().__init__()
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        if self.world_size == 1:
            return x
        else:
            return torch.ops.mk_ascendc.allreduce(x)