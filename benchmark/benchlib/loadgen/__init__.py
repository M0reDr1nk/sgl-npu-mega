"""Load-generator registry."""

from __future__ import annotations

from .aiperf import AiPerfLoadGen
from .ais_bench import AISBenchLoadGen
from .base import LoadGenError, LoadGenerator
from .openai import OpenAILoadGen

LOADGENS: dict[str, type] = {
    "aiperf": AiPerfLoadGen,
    "ais_bench": AISBenchLoadGen,
    "openai": OpenAILoadGen,
}


def get_loadgen(name: str):
    try:
        cls = LOADGENS[name]
    except KeyError as exc:
        raise LoadGenError(
            f"unknown loadgen {name!r}; available: {', '.join(sorted(LOADGENS))}"
        ) from exc
    return cls()


__all__ = ["LOADGENS", "LoadGenError", "LoadGenerator", "get_loadgen"]
