"""Allocate temporary, valid KV addresses for startup Session calibration."""

from contextlib import contextmanager
from copy import copy

import torch

from sgl_npu_mega.models.glm52.sglang_bridge import use_request_table

from .routing import all_admit


@contextmanager
def warmup_batch(backend, batch, *, draft):
    """Use allocator-owned pages and a private request table during capture."""
    size = batch.batch_size
    allocator = backend._decode_runner.model_runner.token_to_kv_pool_allocator
    page_size = allocator.page_size
    # Draft suffix starts after a one-token prefix. Stepwise captures a single
    # write but still supplies the round's slot layout to the capture path.
    prefix = int(draft)
    width = backend.npu_binding.steps if draft else batch.input_ids.numel() // size
    slots_per_request = ((prefix + width + page_size - 1) // page_size) * page_size
    slots = allocator.alloc(size * slots_per_request)
    try:
        if not all_admit(slots is not None):
            yield None
            return

        request_table = slots.reshape(size, slots_per_request)
        prepared = copy(batch)
        prepared.req_pool_indices = torch.arange(
            size, dtype=batch.req_pool_indices.dtype, device=slots.device
        )
        prepared.out_cache_loc = request_table[:, prefix : prefix + width].flatten()
        positions = torch.arange(
            prefix,
            prefix + (1 if draft else width),
            dtype=batch.positions.dtype,
            device=slots.device,
        )
        prepared.positions = positions.repeat(size)
        if draft:
            backend.npu_binding.bridge.clear_warmup_prefix(
                request_table[:, 0].contiguous()
            )

        with use_request_table(request_table):
            yield prepared
    finally:
        if slots is not None:
            # Capture and calibration use the scratch pages asynchronously.
            backend._device_module.synchronize()
            allocator.free(slots)
