"""Test fixtures shared across CPU and NPU unit tests."""

from contextlib import ExitStack


def enter_context(case, context):
    """Register context cleanup on Python 3.10 and later."""
    stack = ExitStack()
    case.addCleanup(stack.close)
    return stack.enter_context(context)
