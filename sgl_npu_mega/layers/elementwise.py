import torch
import torch.nn as nn
from torch import Tensor

class Add(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x1: Tensor, x2: Tensor):
        return torch.ops.mk_ascendc.add(x1, x2)
    
class Cumsum(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x: Tensor):
        return torch.ops.mk_ascendc.cumsum(x)

class Abs(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x: Tensor):
        return torch.ops.mk_ascendc.abs(x)
    
class CompactActiveExperts(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, expertCounts: Tensor):
        return torch.ops.mk_ascendc.compact_active_experts(expertCounts)