"""Local model and layout checks, evaluated before a TP admission vote."""

import torch

from .policy import greedy, window_fits


def can_fuse(binding, batch, result, hot_token_id):
    # The upstream allocator already double-buffers the verify window and
    # rounds to pages. Stay native when the last suffix write would overrun
    # the request's actual allocation, including at a page boundary.
    span = (binding.steps + 1) + binding.steps - 1
    hidden = result.logits_output.hidden_states
    return (
        len(batch.reqs) == 1
        and greedy(batch)
        and hot_token_id is None
        and window_fits(batch, span, positive=True)
        and int(batch.seq_lens_cpu[0]) + span <= batch.reqs[0].kv.kv_allocated_len
        and hidden is not None
        and hidden.dtype == torch.bfloat16
        and hidden.shape == (binding.steps + 1, binding.bridge.model.config.hidden_size)
        and result.accept_lens.shape == (1,)
        and result.next_token_ids.numel() == binding.steps + 1
    )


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
