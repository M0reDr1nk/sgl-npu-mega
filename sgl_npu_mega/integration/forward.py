"""Model forward entry points for already admitted BlockRT executions."""

from contextvars import ContextVar
from functools import wraps

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_forward_context,
)


_selected_forward = ContextVar("sgl_npu_mega_selected_forward", default=None)


def install_model_forward(model):
    """Keep the model's normal capture and eager forwards available as fallback."""
    original = model.forward

    @wraps(original)
    def forward(input_ids, positions, forward_batch, *args, **kwargs):
        selected = _selected_forward.get()
        if (
            selected is not None
            and selected[0] is model
            and selected[1] is forward_batch
        ):
            return selected[2]()
        return original(input_ids, positions, forward_batch, *args, **kwargs)

    model.forward = forward


def run_model_forward(model, batch, execute):
    """Scope a preselected execution to the model call that consumes it."""
    token = _selected_forward.set((model, batch, execute))
    try:
        return model.forward(batch.input_ids, batch.positions, batch)
    finally:
        _selected_forward.reset(token)


def forward_target(backend, shape_key, batch, unit, *, short):
    verify = batch.forward_mode.is_target_verify()
    with forward_context(get_forward_context(), forward_batch=batch):
        step = backend._build_target_step(
            batch, batch.input_ids, batch.positions, short=short
        )
        unit.update(step.info, step.ids, step.positions)
        unit.replay()
        logits, hidden = unit.outputs
        role = "target_verify" if verify else "target_decode"
        if short:
            role += "_short"
        backend.npu_binding.hit("replay_" + role)
        return LogitsProcessorOutput(
            next_token_logits=backend._copy_output((shape_key, "logits"), logits),
            hidden_states=(
                backend._copy_output((shape_key, "hidden"), hidden) if verify else None
            ),
        )


def forward_draft_round(backend, unit, batch, *, short):
    seed = batch.spec_info
    inputs = backend._draft_inputs(
        batch, seed.topk_index.reshape(-1), seed.hidden_states, short=short
    )
    unit.update(**inputs)
    unit.replay()
    backend.npu_binding.hit("replay_draft_decode")
    return unit.outputs.token_ids


def forward_draft_step(backend, unit, batch):
    step, _ = backend.npu_binding.bridge.suffix(
        batch,
        batch.input_ids,
        batch.positions,
        batch.spec_info.hidden_states,
        batch.out_cache_loc.unsqueeze(0),
    )
    unit.update(
        first_batch_info=step.info,
        input_ids=step.ids,
        positions=step.positions,
        target_hidden_states=step.hidden,
        token_indices_to_sample=backend._sample_rows(batch.batch_size, step.ids.device),
        next_batch_infos=None,
    )
    unit.replay()
    backend.npu_binding.hit("replay_draft_decode_step")
    return unit.outputs.final_hidden_states[: batch.input_ids.numel()]
