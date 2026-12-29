"""Device capabilities shared across operator providers."""

import ctypes
from functools import cache


def _vector_core_count(device=None):
    """Query once per resolved NPU, even when the current device changes."""
    if device is None:
        import torch

        device = torch.npu.current_device()
    return _query_vector_core_count(device)


@cache
def _query_vector_core_count(device):
    acl = ctypes.CDLL('libascendcl.so')
    count = ctypes.c_int64()
    if acl.aclrtGetDeviceInfo(device, 201, ctypes.byref(count)) or count.value <= 0:
        raise RuntimeError(f'Cannot query AIV core count for NPU {device}')
    return count.value
