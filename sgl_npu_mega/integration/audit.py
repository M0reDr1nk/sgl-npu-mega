"""Opt-in per-rank binding reports for models that expose a layout snapshot."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def write_binding(binding):
    """Write only model-provided metadata, without inspecting private tensors."""
    snapshot = getattr(binding.bridge, "binding_layout", None)
    if snapshot is None:
        return

    report = snapshot(binding.runtime)
    try:
        (directory(binding) / f"bind-{binding.role}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    except Exception:
        logger.exception("[sgl_npu_mega] binding audit failed")


def directory(binding):
    path = Path(binding.audit) / f"tp{_current_rank()}"
    path.mkdir(exist_ok=True, parents=True)
    return path


def _current_rank() -> int:
    try:
        from sglang.srt.runtime_context import get_parallel

        return int(get_parallel().tp_rank)
    except Exception:
        import torch.distributed as dist

        return int(dist.get_rank()) if dist.is_available() and dist.is_initialized() else 0
