"""Load-generator registry."""

from __future__ import annotations

from .base import LoadGenError, LoadGenerator

LOADGENS = ("ais_bench",)


def get_loadgen(name: str):
    if name not in LOADGENS:
        raise LoadGenError(
            f"unknown loadgen {name!r}; available: {', '.join(LOADGENS)}"
        )
    from .ais_bench import AISBenchLoadGen

    return AISBenchLoadGen()


__all__ = ["LOADGENS", "LoadGenError", "LoadGenerator", "get_loadgen"]
