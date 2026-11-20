import torch
import torch.nn as nn
from torch import Tensor

class SwigluGroupQuant(nn.Module):
    def __init__(self, dim: int = -1, expert_num: int = 256):
        super().__init__()
        self.expert_num = expert_num
        self.dim = dim
    def forward(self, x: Tensor, group_list: Tensor, expert_depend: Tensor):
        return torch.ops.mk_ascendc.swiglu_group_quant(x, group_list, expert_depend, self.dim, self.expert_num)
    