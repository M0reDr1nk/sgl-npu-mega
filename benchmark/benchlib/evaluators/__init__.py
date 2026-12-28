"""Quality evaluator registry."""

from __future__ import annotations

from .base import Evaluator, EvaluatorError

EVALUATORS = ("ais_bench",)


def get_evaluator(name: str):
    if name not in EVALUATORS:
        raise EvaluatorError(
            f"unknown evaluator {name!r}; available: {', '.join(EVALUATORS)}"
        )
    from .ais_bench import AISBenchEvaluator

    return AISBenchEvaluator()


__all__ = ["EVALUATORS", "Evaluator", "EvaluatorError", "get_evaluator"]
