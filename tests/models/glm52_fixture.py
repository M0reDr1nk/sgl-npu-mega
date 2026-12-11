"""Deterministic NPU weights for checkpoint-free GLM graph smoke tests."""

import torch

from sgl_npu_mega.models.glm52.glm5_2_layer import Glm52MoEExpert
from sgl_npu_mega.models.glm52.weight_loader import _pack_routed_fp4_weight


@torch.no_grad()
def initialize_synthetic_weights(module):
    for name, param in module.named_parameters():
        if param.element_size() == 1:
            param.view(torch.uint8).fill_(127 if "scale" in name else 0)
        else:
            param.fill_(1 if "norm" in name else 0)
    for expert in module.modules():
        if not isinstance(expert, Glm52MoEExpert) or expert.routed_mxfp8:
            continue
        for name in ("w13_weight", "w2_weight"):
            weight = getattr(expert, name)
            experts, columns = getattr(expert, f"{name}_scale").shape[:2]
            packed = _pack_routed_fp4_weight(weight.reshape(experts, columns, -1))
            setattr(expert, name, torch.nn.Parameter(packed, requires_grad=False))
