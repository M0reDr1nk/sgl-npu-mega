"""Local model and layout checks, evaluated before a TP admission vote."""

import torch

from .policy import greedy, window_fits


def forward_ready(forward_batch):
    """Shape of the draft forward batch. Capture and ``can_decode`` both use this."""
    if getattr(forward_batch, "batch_size", None) != 1:
        return False
    positions = getattr(forward_batch, "positions", None)
    if positions is None or positions.numel() != 1:
        return False
    seed = getattr(forward_batch, "spec_info", None)
    hidden = getattr(seed, "hidden_states", None) if seed is not None else None
    return hidden is not None and hidden.shape[0] == 1


def can_decode(binding, batch, forward_batch, hot_token_id):
    seed = forward_batch.spec_info
    count = binding.steps - 1
    hidden = seed.hidden_states
    return (
        forward_ready(forward_batch)
        and len(batch.reqs) == 1
        and greedy(batch)
        and hot_token_id is None
        and seed.topk_index is not None
        and seed.topk_index.shape == (1, 1)
        and hidden.dtype == torch.bfloat16
        and hidden.shape == (1, binding.bridge.model.config.hidden_size)
        and window_fits(batch, count, positive=True)
        and forward_batch.out_cache_loc is not None
        and forward_batch.out_cache_loc.numel() == binding.steps
    )
