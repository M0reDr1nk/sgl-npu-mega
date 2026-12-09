"""Stepwise MK draft: SGLang drives the loop, MK runs one draft step.

This is the unfused half of the dual-mode draft contract in
``docs/SGLang接入.md`` §3.2 (Scheme 5, Scenario B): only the single-step execution body
is swapped to MK, while the recurrent loop and the sampler stay in SGLang. It is
selected by ``SGLANG_NPU_MK_DRAFT_DECODE=1`` with
``SGLANG_NPU_FUSE_DRAFT_DECODE=0``; the fused half lives in
``graph_backend.MegaGraphBackend.execute_draft_graph``.

``NpuEagleDraftRuntime`` selects a single-step Session once per round.
``MegaGraphBackend`` records and closes those Sessions.
"""

from __future__ import annotations

from .policy import window_fits


def eligible(binding, model_runner, forward_batch) -> bool:
    """Check the top-1 seed and KV layout for the whole round."""
    size = forward_batch.batch_size
    if not forward_batch.forward_mode.is_decode() or size < 1:
        return False

    import torch
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    # SGLang also runs warmup forwards before the native device capture starts.
    probe = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    if get_is_capture_mode() or (probe is not None and probe()):
        return False

    # draft_forward selects one write slot per request for each step.
    seed = getattr(forward_batch, "spec_info", None)
    ids = getattr(seed, "topk_index", None)
    hidden = getattr(seed, "hidden_states", None)
    num_slots = size * binding.steps
    return (
        getattr(ids, "shape", None) == (size, 1)
        and getattr(forward_batch.out_cache_loc, "shape", None) == (num_slots,)
        and getattr(forward_batch.positions, "shape", None) == (size,)
        and hidden is not None
        and hidden.dtype == torch.bfloat16
        and hidden.shape == (size, model_runner.model.config.hidden_size)
        and window_fits(
            forward_batch,
            binding.steps - 1,
            positive=True,
            max_window=binding.constraints.max_window,
        )
    )


def recorded_step(runner, backend, forward_batch):
    """The step Session recorded for this batch's shape, or ``None``.

    ``runner`` is the host's draft graph runner and ``backend`` its graph
    backend. Sessions are recorded per captured shape, so a batch that would
    need padding to reach a bucket has none and stays on the host.
    """
    if runner is None or getattr(backend, "get_draft_step_graph", None) is None:
        return None
    size = int(forward_batch.batch_size)
    if size not in runner.capture_bs:
        return None
    shape_key = runner._make_graph_key(
        size,
        variant_label=runner._sampling_variant(forward_batch),
        attention_variant=runner._resolve_attention_variant(forward_batch, size),
    )
    return backend.get_draft_step_graph(shape_key)


def run_step(model_runner, forward_batch, backend, unit):
    """Replay one MK draft step and hand logits back to SGLang's sampler."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput

    from .forward import run_model_forward

    model = model_runner.model

    def execute():
        hidden = backend.execute_draft_step(unit, forward_batch)
        logits = model.logits_processor(
            forward_batch.input_ids, hidden, model.lm_head, forward_batch, None
        )
        if not isinstance(logits, LogitsProcessorOutput):
            logits = LogitsProcessorOutput(next_token_logits=logits)
        return logits

    return run_model_forward(model, forward_batch, execute)
