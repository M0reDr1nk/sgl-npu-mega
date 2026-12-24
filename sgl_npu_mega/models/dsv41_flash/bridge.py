"""DeepSeek-V4.1-Flash host bridge and zero-copy weight admission for SGLang."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass

from .graph_strategy import Dsv41FlashGraphStrategy

logger = logging.getLogger(__name__)


@dataclass
class Dsv41FlashRuntime:
    """Lightweight handle owned by Binding; SGLang's host model stays authoritative."""

    model: object
    draft: bool = False
    decode_mode: bool = False


class Dsv41FlashBridge:
    """ModelBridge implementation delegating graph capture/replay to Dsv41FlashGraphStrategy."""

    def __init__(self, *, steps: int, draft: bool):
        self.steps = steps
        self.draft = draft
        self.decode_mode = steps == 0

    def graph_strategy(self, runner, npu_binding):
        return Dsv41FlashGraphStrategy(npu_binding, draft=self.draft)

    def supports_batch_layout(self, batch, mode, *, steps, capture=False) -> bool:
        return batch is not None and getattr(batch, "batch_size", 0) > 0

    def can_use_short_context(
        self, batch, mode, *, steps, capture=False, seq_lens=None
    ) -> bool:
        return False

    def stage_capture_batch(self, batch, *, mode, steps, borrow_kv):
        return nullcontext(batch)

    def make_capture_recorder(self, runtime, batch, *, mode, variant, steps):
        return None

    def replay(self, unit, batch, *, mode, variant, steps, shape_key, copy_output):
        return unit.replay()


def accept(model, token_to_kv_pool, *, draft: bool = False, steps: int = 0):
    """Validate that the host model is DeepSeek-V4.1-Flash Target or DSpark Draft."""
    reasons: list[str] = []
    cls_name = type(model).__name__
    expected = "DeepseekV4ForCausalLMDSpark" if draft else "DeepseekV4ForCausalLM"
    if cls_name != expected:
        reasons.append(f"model class {cls_name!r} != {expected!r}")
    if token_to_kv_pool is None:
        reasons.append("token_to_kv_pool is None")
    if reasons:
        return reasons, None
    return [], Dsv41FlashBridge(steps=steps, draft=draft)


def build_runtime(model, *, draft: bool = False, decode_mode: bool = False):
    """Construct runtime without mutating any host weight storage."""
    return Dsv41FlashRuntime(model=model, draft=draft, decode_mode=decode_mode)
