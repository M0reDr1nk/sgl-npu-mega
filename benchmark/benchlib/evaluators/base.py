"""Dataset-quality evaluator protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol


class Evaluator(Protocol):
    name: str

    def run(self, spec: dict[str, Any], out: Path, cfg: Any) -> dict[str, Any]: ...


class EvaluatorError(RuntimeError):
    """Raised when a quality evaluator cannot produce a result."""
