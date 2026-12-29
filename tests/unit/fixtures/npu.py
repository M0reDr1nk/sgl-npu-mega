"""The NPU-only dependency guard shared by the unit suite.

``scripts/ci/unit_tests.py`` expects that a module needing ``bladert``, ``torch_npu`` or the
host SGLang skips itself on a CPU runner instead of failing collection, so the
guard lives in one place and every module states the dependencies it needs.
"""

from importlib import import_module
import unittest


def require(*modules):
    """Import every dependency or skip the calling module.

    Call it at module level, above the imports that need the dependencies: a
    missing one must skip the module, never fail collection and take the whole
    suite down with it. The message names every dependency the module needs, so
    a skip says what to install rather than which import happened to run first.
    """
    for name in modules:
        try:
            import_module(name)
        except Exception as exc:  # pragma: no cover - depends on the runner
            raise unittest.SkipTest(f"requires {', '.join(modules)}: {exc}") from exc
