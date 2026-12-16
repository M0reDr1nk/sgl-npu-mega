"""GLM-5.3-Flash-specific composition of official Blade operator contracts."""

import torch


def cast_tensor(x, dtype):
    """Use the shared NPU Cast ABI: one dimension for IDs, two for activations."""
    if x.dtype == dtype:
        return x
    if x.device.type != "npu":
        return x.to(dtype)
    import torch_npu

    ids = x.dtype in (torch.int32, torch.int64)
    if x.ndim == (1 if ids else 2):
        return torch_npu.npu_dtype_cast(x, dtype)
    operand = x.view(-1) if ids else x.view(-1, x.shape[-1])
    return torch_npu.npu_dtype_cast(operand, dtype).view(x.shape)
