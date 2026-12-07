"""Quality evaluator registry."""

from __future__ import annotations

from .ais_bench import AISBenchEvaluator
from .base import Evaluator, EvaluatorError
from .evalscope import EvalScopeEvaluator

EVALUATORS: dict[str, type] = {
    "ais_bench": AISBenchEvaluator,
    "evalscope": EvalScopeEvaluator,
}


def get_evaluator(name: str):
    try:
        cls = EVALUATORS[name]
    except KeyError as exc:
        raise EvaluatorError(
            f"unknown evaluator {name!r}; available: {', '.join(sorted(EVALUATORS))}"
        ) from exc
    return cls()


__all__ = ["EVALUATORS", "Evaluator", "EvaluatorError", "get_evaluator"]
