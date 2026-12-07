"""Optional EvalScope quality backend.

EvalScope is kept as a fallback for datasets or graders AISBench does not
cover.  It is not part of the default dependency set; enable it only after the
same dataset version, prompt and grader have been fixed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import EvaluatorError


class EvalScopeEvaluator:
    name = "evalscope"

    def run(self, spec: dict[str, Any], out: Path, cfg: Any) -> dict[str, Any]:
        raise EvaluatorError(
            "EvalScope evaluator is not enabled in this version; use evaluator=ais_bench "
            "or add a pinned EvalScope command/scenario in benchlib/evaluators/evalscope.py"
        )
