"""Local model and layout checks, evaluated before a TP admission vote."""

import torch

from .policy import greedy, window_fits


def can_decode(binding, batch, forward_batch, hot_token_id):
    seed = forward_batch.spec_info
    count = binding.steps - 1
    return (
        len(batch.reqs) == 1
        and greedy(batch)
        and hot_token_id is None
        and seed.topk_index is not None
        and seed.topk_index.shape == (1, 1)
        and seed.hidden_states is not None
        and seed.hidden_states.dtype == torch.bfloat16
        and seed.hidden_states.shape == (1, binding.bridge.model.config.hidden_size)
        and window_fits(batch, count, positive=True)
        and forward_batch.out_cache_loc is not None
        and forward_batch.out_cache_loc.numel() == binding.steps
    )
