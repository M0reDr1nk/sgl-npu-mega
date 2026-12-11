"""Dataset-quality point execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import Config
from ..evaluators import get_evaluator
from ..schemas import Point


def run_point(
    cfg: Config,
    point: Point,
    out: Path,
    evaluator_name: str | None = None,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(point.quality or {})
    evaluator = get_evaluator(evaluator_name or str(spec.get("evaluator", "ais_bench")))
    return evaluator.run(spec, out, cfg)
