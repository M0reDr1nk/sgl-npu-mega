"""Warmup execution that must not build or replay a MegaKernel session."""

from __future__ import annotations

import contextvars
from contextlib import contextmanager

_execute_only: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "mk_execute_only", default=False
)


def execute_only_active() -> bool:
    return _execute_only.get()


@contextmanager
def execute_only():
    token = _execute_only.set(True)
    try:
        yield
    finally:
        _execute_only.reset(token)
