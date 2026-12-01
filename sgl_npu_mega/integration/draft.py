"""Local model and layout checks, evaluated before a TP admission vote."""

import torch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.speculative.eagle_megakernel import EagleDraftRuntime

from .binding import all_admit
from .policy import greedy, window_fits


def replicated_draft_decline(npu_binding, batch, forward_batch):
    """Draft decline every TP rank reaches from replicated inputs.

    Every True branch also fails one can_decode condition, so a True verdict
    implies graph is None on every rank; the inputs are replicated, so all
    ranks reach the same verdict and skip the all_admit vote together.
    """
    if forward_batch.forward_mode.is_idle():
        return True
    if getattr(forward_batch, "batch_size", None) != 1:
        return True
    if not greedy(batch):
        return True
    return not window_fits(batch, npu_binding.steps - 1, positive=True)


class NpuEagleDraftRuntime(EagleDraftRuntime):
    def __init__(self, worker, npu_binding):
        self.worker = worker
        self.npu_binding = npu_binding

    def replay_draft_graph(self, *, runner, batch, forward_batch, shape_key):
        if self.npu_binding.mode != "decode_loop":
            # Stepwise mode: the fused suffix graph does not exist. SGLang drives
            # the loop and integration/draft_step.py runs each MK draft step.
            return None
        backend = getattr(runner, "backend", None)
        if getattr(backend, "npu_binding", None) is not self.npu_binding:
            return None

        vote_mode = self.npu_binding.vote_mode
        if vote_mode != "always" and replicated_draft_decline(
            self.npu_binding, batch, forward_batch
        ):
            return None

        graph = None
        if (
            shape_key is not None
            and not forward_batch.forward_mode.is_idle()
            and can_decode(
                self.npu_binding, batch, forward_batch, self.worker.hot_token_id
            )
        ):
            req = batch.reqs[0]
            if not self.npu_binding.pd_decode or (
                getattr(req, "npu_draft_kv_generation", None) == req.retraction_count
            ):
                graph = backend.get_draft_graph(shape_key)

        # Every rank agrees before the selected graph stages inputs or writes KV.
        if vote_mode == "replicated":
            if graph is None:
                return None
        elif not all_admit(graph is not None):
            return None

        attention = runner.draft_attn_backend.attn_backends[0]
        with forward_context(
            ForwardContext(attn_backend=attention), forward_batch=forward_batch
        ):
            tokens = backend.execute_draft_graph(graph, forward_batch, shape_key)
        if tokens.shape != (1, self.npu_binding.steps):
            raise RuntimeError("Invalid NextN suffix width")
        return tokens.to(dtype=forward_batch.spec_info.topk_index.dtype, copy=True)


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


def can_decode(npu_binding, batch, forward_batch, hot_token_id):
    if not forward_ready(forward_batch):
        return False
    seed = forward_batch.spec_info
    count = npu_binding.steps - 1
    hidden = seed.hidden_states
    return (
        len(batch.reqs) == 1
        and greedy(batch)
        and hot_token_id is None
        and seed.topk_index is not None
        and seed.topk_index.shape == (1, 1)
        and hidden.dtype == torch.bfloat16
        and hidden.shape == (1, npu_binding.bridge.model.config.hidden_size)
        and window_fits(batch, count, positive=True)
        and forward_batch.out_cache_loc is not None
        and forward_batch.out_cache_loc.numel() == npu_binding.steps
    )
