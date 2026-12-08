"""Stepwise MK draft: SGLang drives the loop, MK runs one draft step.

This is the unfused half of the dual-mode draft contract in
``docs/SGLang接入.md`` §3.2 (Scheme 5, Scenario B): only the single-step execution body
is swapped to MK, while the recurrent loop and the sampler stay in SGLang. It is
selected by ``SGLANG_NPU_MK_DRAFT_DECODE=1`` with
``SGLANG_NPU_FUSE_DRAFT_DECODE=0``; the fused half lives in
``graph_backend.MegaGraphBackend.execute_draft_graph``.

Two host-side hooks, no SGLang source changes:

* ``EAGLEDraftCudaGraphRunner.can_run_graph`` defers to SGLang unless MK can
  run the steps of this draft round.
* ``ModelRunner.forward`` runs one MK draft step for an eligible draft decode
  batch and returns logits; SGLang then samples with its full sampler.
"""

from __future__ import annotations

import logging

from .policy import window_fits

logger = logging.getLogger(__name__)

_DRAFT_RUNNER = (
    "sglang.srt.speculative.eagle_draft_cuda_graph_runner."
    "EAGLEDraftCudaGraphRunner.can_run_graph"
)
_MODEL_FORWARD = "sglang.srt.model_executor.model_runner.ModelRunner.forward"


def stepwise_enabled() -> bool:
    """Return whether stepwise MK draft is enabled; ``False`` on inconsistent switches."""
    from .policy import stepwise_mk_draft

    try:
        return stepwise_mk_draft()
    except ValueError:
        logger.exception("[sgl_npu_mega] draft switches are inconsistent")
        return False


def _eligible(model_runner, binding, forward_batch, *, whole_round=False) -> bool:
    """Check the top-1 round before graph dispatch, or its current single step."""
    if getattr(binding, "role", None) != "nextn":
        return False

    from .binding import Binding, all_admit

    if not isinstance(binding, Binding) or binding.mode != "native":
        return False
    size = forward_batch.batch_size
    if not forward_batch.forward_mode.is_decode() or size < 1:
        return False

    import torch
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    # SGLang also runs warmup forwards before the native device capture starts.
    probe = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    if get_is_capture_mode() or (probe is not None and probe()):
        return False

    # The round carries all write slots. draft_forward selects one per request
    # for each call to ModelRunner.forward.
    seed = getattr(forward_batch, "spec_info", None)
    ids = getattr(seed, "topk_index", None) if whole_round else forward_batch.input_ids
    ids_shape = (size, 1) if whole_round else (size,)
    num_slots = size * (binding.steps if whole_round else 1)
    hidden = getattr(seed, "hidden_states", None)
    admitted = (
        getattr(ids, "shape", None) == ids_shape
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
    if binding.vote_mode == "replicated":
        return admitted
    return all_admit(admitted)


def _run_step(model_runner, binding, forward_batch):
    """Execute one MK draft step and hand logits back to SGLang's sampler."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.model_runner import ModelRunnerOutput

    hidden = forward_batch.spec_info.hidden_states
    step, _ = binding.bridge.suffix(
        forward_batch,
        forward_batch.input_ids,
        forward_batch.positions,
        hidden,
        forward_batch.out_cache_loc.unsqueeze(0),
    )
    output = binding.runtime.forward_mtp_phase(
        "mtp_decode",
        step.info,
        step.ids,
        step.positions,
        step.hidden,
    )
    model = model_runner.model
    logits = model.logits_processor(
        forward_batch.input_ids, output.hidden_states, model.lm_head, forward_batch, None
    )
    binding.hit("replay_draft_decode_step")
    if not isinstance(logits, LogitsProcessorOutput):
        logits = LogitsProcessorOutput(next_token_logits=logits)
    return ModelRunnerOutput(logits_output=logits, can_run_graph=False)


def _around_model_forward(original, model_runner, forward_batch, *args, **kwargs):
    binding = getattr(model_runner, "npu_binding", None)
    if _eligible(model_runner, binding, forward_batch):
        return _run_step(model_runner, binding, forward_batch)
    return original(model_runner, forward_batch, *args, **kwargs)


def _around_can_run_graph(original, runner, forward_batch):
    model_runner = runner.model_runner
    binding = getattr(model_runner, "npu_binding", None)
    if _eligible(model_runner, binding, forward_batch, whole_round=True):
        return False
    return original(runner, forward_batch)


def install_draft_step() -> bool:
    """Register the stepwise draft hooks. Never raises and never writes env."""
    if not stepwise_enabled():
        return False
    try:
        import importlib

        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        for path in (_DRAFT_RUNNER, _MODEL_FORWARD):
            module_name, _, attribute = path.rpartition(".")
            module_name, _, class_name = module_name.rpartition(".")
            target = getattr(importlib.import_module(module_name), class_name)
            if not hasattr(target, attribute):
                raise AttributeError(f"{path} is missing")
        HookRegistry.register(_DRAFT_RUNNER, _around_can_run_graph, HookType.AROUND)
        HookRegistry.register(_MODEL_FORWARD, _around_model_forward, HookType.AROUND)
    except Exception:
        logger.exception("[sgl_npu_mega] stepwise MK draft is not installed")
        return False
    logger.info(
        "[sgl_npu_mega] stepwise MK draft installed: SGLang drives the loop and "
        "the sampler, MK runs one draft step"
    )
    return True
