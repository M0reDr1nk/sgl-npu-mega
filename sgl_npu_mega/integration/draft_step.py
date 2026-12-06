"""Stepwise MK draft: SGLang drives the loop, MK runs one draft step.

This is the unfused half of the dual-mode draft contract in
``docs/SGLang接入.md`` §3.2 (方案 5, 场景 B): only the single-step execution body
is swapped to MK, while the recurrent loop and the sampler stay in SGLang. It is
selected by ``SGLANG_NPU_MK_DRAFT_DECODE=1`` with
``SGLANG_NPU_FUSE_DRAFT_DECODE=0``; the fused half lives in
``graph_backend.MegaGraphBackend.execute_draft_graph``.

Two host-side hooks, no SGLang source changes:

* ``EAGLEDraftCudaGraphRunner.can_run_graph`` is forced false so SGLang keeps
  driving ``draft_forward`` step by step instead of replaying one whole-loop
  graph. MK and SGLang own separate capture engines and must not record the
  same forward twice.
* ``ModelRunner.forward`` runs one MK draft step for an eligible draft decode
  batch and returns logits; SGLang then samples with its full sampler.
"""

from __future__ import annotations

import logging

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


def _eligible(model_runner, binding, forward_batch) -> bool:
    """One request, one query, one physical write slot -- no sampler gate.

    The unfused mode exists to keep SGLang's full sampler, so unlike the fused
    suffix path this must not require a greedy batch.
    """
    import torch

    # SGLang still captures its draft graph at startup even though replay is
    # disabled here. MK owns a separate capture engine, so a draft step must
    # never be recorded inside a live device graph capture.
    probe = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    if probe is not None and probe():
        return False
    mode = forward_batch.forward_mode
    if not mode.is_decode() or mode.is_idle():
        return False
    if getattr(model_runner, "is_draft_worker", False) is not True:
        return False
    if getattr(binding, "role", None) != "nextn":
        return False
    if getattr(binding, "mode", None) == "decode_loop":
        return False
    if forward_batch.batch_size != 1:
        return False
    ids = forward_batch.input_ids
    if ids is None or ids.numel() != 1:
        return False
    slots = forward_batch.out_cache_loc
    if slots is None or slots.numel() != ids.numel():
        return False
    positions = forward_batch.positions
    if positions is None or positions.shape != (ids.numel(),):
        return False
    seed = getattr(forward_batch, "spec_info", None)
    hidden = getattr(seed, "hidden_states", None)
    if hidden is None or hidden.ndim != 2 or hidden.shape[0] != ids.numel():
        return False
    if hidden.dtype != torch.bfloat16:
        return False
    model = model_runner.model
    return hasattr(model, "logits_processor") and hasattr(model, "lm_head")


def _run_step(model_runner, binding, forward_batch):
    """Execute one MK draft step and hand logits back to SGLang's sampler."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.model_runner import ModelRunnerOutput

    hidden = forward_batch.spec_info.hidden_states
    step = binding.bridge.build(
        forward_batch,
        forward_batch.input_ids,
        forward_batch.positions,
        hidden,
        None,
        buffer_phase="mtp_decode",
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
    if binding is not None and _eligible(model_runner, binding, forward_batch):
        from .binding import all_admit

        # Every eligible input is replicated, so replicated vote mode skips
        # the collective; every other mode votes before any KV write,
        # exactly like the fused path.
        if binding.vote_mode == "replicated" or all_admit(True):
            return _run_step(model_runner, binding, forward_batch)
    return original(model_runner, forward_batch, *args, **kwargs)


def _no_draft_graph(self, forward_batch):
    del forward_batch
    return False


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
        HookRegistry.register(_DRAFT_RUNNER, _no_draft_graph, HookType.REPLACE)
        HookRegistry.register(_MODEL_FORWARD, _around_model_forward, HookType.AROUND)
    except Exception:
        logger.exception("[sgl_npu_mega] stepwise MK draft is not installed")
        return False
    logger.info(
        "[sgl_npu_mega] stepwise MK draft installed: SGLang drives the loop and "
        "the sampler, MK runs one draft step"
    )
    return True
