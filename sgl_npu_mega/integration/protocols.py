"""Optional model extensions; the base bridge does not require these hooks."""

from typing import Protocol


class GraphStrategy(Protocol):
    """Manage model entries in the backend's session tables."""

    def capture_one(self, backend, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None): ...

    def can_run(self, backend, forward_batch, shape_key) -> bool: ...

    def cleanup(self, backend) -> None: ...


class FusedDraftAdmission(Protocol):
    def bind(self, runner, in_capture) -> None: ...

    def unbind(self, runner) -> None: ...

    def clear_candidate(self, forward_batch) -> None: ...

    def remember_candidate(self, runner, forward_batch) -> None: ...

    def deliver_candidate(self, runner, batch, draft_input, active, select_fused): ...


def validate_strategy(strategy: GraphStrategy, role: str) -> None:
    """Validate callables on the strategy instance, as resolved at dispatch."""
    required = ("capture_one", "can_run", "cleanup")
    optional = ()
    if role == "target":
        required += ("replay",)
    elif role == "nextn":
        optional = ("replay_draft",)
    else:
        raise ValueError(f"Unsupported graph strategy role: {role}")
    for name in required + optional:
        method = getattr(strategy, name, None)
        if method is None and name in optional:
            continue
        if not callable(method):
            raise TypeError(f"{role} graph strategy requires callable {name}")
