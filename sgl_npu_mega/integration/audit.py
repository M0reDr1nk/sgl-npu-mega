"""Opt-in per-rank binding reports for models that expose a layout snapshot."""

import json
from pathlib import Path


def write_binding(binding):
    """Write only model-provided metadata, without inspecting private tensors."""
    snapshot = getattr(binding.bridge, "binding_layout", None)
    if snapshot is None:
        return

    from sglang.srt.runtime_context import get_parallel

    report = snapshot(binding.runtime)
    directory = Path(binding.audit) / f"tp{get_parallel().tp_rank}"
    directory.mkdir(exist_ok=True, parents=True)
    (directory / f"bind-{binding.role}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
