"""Stepwise MK draft: SGLang drives the loop, MK runs one draft step.

This is the unfused half of the dual-mode draft contract in
``docs/SGLang接入.md`` §3.2 (Scheme 5, Scenario B): only the single-step execution body
is swapped to MK, while the recurrent loop and the sampler stay in SGLang. It is
selected by ``SGLANG_NPU_MK_DRAFT_DECODE=1`` with
``SGLANG_NPU_FUSE_DRAFT_DECODE=0``; the fused half lives in
``graph_backend.MegaGraphBackend.replay``.

``NpuEagleDraftRuntime`` selects a single-step Session once per round.
``MegaGraphBackend`` records and closes those Sessions.
"""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps

from .policy import window_fits
from .routing import TargetRoute


def eligible(binding, forward_batch) -> bool:
    """Check whether the whole round can use a single-step graph."""
    size = forward_batch.batch_size
    if not forward_batch.forward_mode.is_decode() or size < 1:
        return False

    import torch
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    # SGLang also runs warmup forwards before the native device capture starts.
    probe = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    if get_is_capture_mode() or (probe is not None and probe()):
        return False

    return (
        binding.bridge.supports_variant(
            forward_batch, "draft_decode_step", TargetRoute.GENERIC, steps=binding.steps
        )
        and window_fits(
            forward_batch,
            binding.steps - 1,
            positive=True,
            max_window=binding.constraints.max_window,
        )
    )


def install_forward_dispatch(worker):
    """Run the stock draft loop with a selected MK forward for this batch."""
    from sglang.srt.model_executor.model_runner import ModelRunnerOutput

    draft_runner = worker.draft_runner
    stock_loop = worker.draft_forward
    stock_forward = draft_runner.forward
    selected_forward = ContextVar("npu_mk_draft_step_forward", default=None)

    @wraps(stock_loop)
    def draft_forward(forward_batch, *args, **kwargs):
        step = vars(forward_batch).pop("_npu_mk_draft_step", None)
        if step is None:
            return stock_loop(forward_batch, *args, **kwargs)
        token = selected_forward.set((forward_batch, step))
        try:
            return stock_loop(forward_batch, *args, **kwargs)
        finally:
            selected_forward.reset(token)

    @wraps(stock_forward)
    def forward(forward_batch, *args, **kwargs):
        selection = selected_forward.get()
        if selection is not None and selection[0] is forward_batch:
            return ModelRunnerOutput(
                logits_output=selection[1](forward_batch), can_run_graph=False
            )
        return stock_forward(forward_batch, *args, **kwargs)

    worker.draft_forward = draft_forward
    draft_runner.forward = forward


def skip_native_metadata_for_mk(attention_backend, draft_runner):
    """The recorded MK steps stage their own attention inputs."""
    stock_init = attention_backend.init_forward_metadata
    if getattr(stock_init, "_npu_mk_stepwise", False) is True:
        return

    @wraps(stock_init)
    def init_forward_metadata(forward_batch):
        if (
            getattr(forward_batch, "_npu_mk_draft_step", None) is not None
            and draft_runner.canary_manager is None
        ):
            return
        return stock_init(forward_batch)

    init_forward_metadata._npu_mk_stepwise = True
    attention_backend.init_forward_metadata = init_forward_metadata


def run_step(model_runner, forward_batch, backend, unit):
    """Replay one MK draft step and hand logits back to SGLang's sampler."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput

    model = model_runner.model
    hidden = backend.execute_draft_step(unit, forward_batch)
    logits = model.logits_processor(
        forward_batch.input_ids, hidden, model.lm_head, forward_batch, None
    )
    if not isinstance(logits, LogitsProcessorOutput):
        logits = LogitsProcessorOutput(next_token_logits=logits)
    return logits
