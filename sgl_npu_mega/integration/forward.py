"""Model forward entry points for already admitted BlockRT executions."""

from contextvars import ContextVar
from functools import wraps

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
