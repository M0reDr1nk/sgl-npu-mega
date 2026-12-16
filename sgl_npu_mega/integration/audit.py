"""Opt-in per-rank binding reports for models that expose a layout snapshot."""

import json
import logging
import os
import re
from hashlib import sha256
from pathlib import Path

from .env import env_int

logger = logging.getLogger(__name__)


def write_binding(binding):
    """Write only model-provided metadata, without inspecting private tensors."""
    snapshot = getattr(binding.bridge, "binding_layout", None)
    if snapshot is None:
        return

    write_json_binding(binding, snapshot(binding.runtime))


def directory(binding):
    path = Path(binding.audit) / f"tp{_current_rank()}"
    path.mkdir(exist_ok=True, parents=True)
    return path


def parse_dispatch_log_every() -> int:
    raw = os.getenv("MK_DISPATCH_LOG_EVERY")
    if raw is None or not raw.strip():
        return 0
    try:
        return env_int("MK_DISPATCH_LOG_EVERY", default=0, minimum=0, strict=True)
    except ValueError:
        raise ValueError(f"MK_DISPATCH_LOG_EVERY must be a non-negative integer, got {raw!r}") from None


def _current_rank() -> int:
    try:
        from sglang.srt.runtime_context import get_parallel

        return int(get_parallel().tp_rank)
    except Exception:
        import torch.distributed as dist

        return int(dist.get_rank()) if dist.is_available() and dist.is_initialized() else 0


class DispatchTracker:
    """Log first-hit ``Ascend MK dispatch=<route>`` entries and optional periodic route counts."""

    def __init__(self, *, log_every: int | None = None):
        self.counts: dict[str, int] = {}
        self.hits: set[str] = set()
        self.log_every = parse_dispatch_log_every() if log_every is None else int(log_every)
        self._total = 0

    def hit(self, route: str, *, shape=None, steps=None) -> None:
        self.counts[route] = self.counts.get(route, 0) + 1
        self._total += 1
        periodic = self.log_every and self._total % self.log_every == 0
        if not periodic and route in self.hits:
            return
        rank = _current_rank()
        if periodic:
            logger.info("Ascend MK dispatch counts rank=%s %s", rank, dict(self.counts))
        if route not in self.hits:
            self.hits.add(route)
            if steps is not None and shape is not None:
                logger.info("Ascend MK dispatch=%s shape=%s N=%s rank=%s", route, shape, steps, rank)
            elif steps is not None:
                logger.info("Ascend MK dispatch=%s N=%s rank=%s", route, steps, rank)
            else:
                logger.info("Ascend MK dispatch=%s shape=%s rank=%s", route, shape, rank)


def write_json_binding(npu_binding, report: dict[str, object], *, suffix: str = "", shape_key=None) -> None:
    """Write a model-defined JSON binding summary under ``MK_AUDIT_DIR``."""
    if not getattr(npu_binding, "audit", None):
        return
    try:
        if shape_key is not None:
            raw = repr(shape_key)
            # A digest distinguishes keys that collide after sanitizing or truncating.
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")[:64] or "shape"
            suffix += f"-{safe}-{sha256(raw.encode('utf-8')).hexdigest()[:16]}"
        path = directory(npu_binding) / f"bind-{npu_binding.role}{suffix}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except Exception:
        logger.exception("[sgl_npu_mega] audit write_json_binding failed")
