import sys
import unittest
from types import ModuleType, SimpleNamespace as NS

from sgl_npu_mega.plugin import _around_resolve_decode_backend


def _call_with_memory_saver(memory_saver, fn):
    """Supply get_exec without importing SGLang."""
    saved = {
        name: sys.modules.get(name)
        for name in ("sglang", "sglang.srt", "sglang.srt.runtime_context")
    }
    sglang = saved["sglang"] or ModuleType("sglang")
    srt = saved["sglang.srt"] or ModuleType("sglang.srt")
    sglang.__path__ = getattr(sglang, "__path__", [])
    srt.__path__ = getattr(srt, "__path__", [])
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_exec = lambda: NS(features=NS(enable_memory_saver=memory_saver))
    sys.modules["sglang"] = sglang
    sys.modules["sglang.srt"] = srt
    sys.modules["sglang.srt.runtime_context"] = runtime
    try:
        return fn()
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class ResolveBackendTests(unittest.TestCase):
    def test_non_npu_keeps_the_original_backend(self):
        runner = NS(model_runner=NS(device="cuda"))
        seen = []
        result = _around_resolve_decode_backend(
            lambda item: seen.append(item) or "native", runner
        )
        self.assertEqual(result, "native")
        self.assertEqual(seen, [runner])

    def test_missing_binding_keeps_the_original_backend(self):
        runner = NS(model_runner=NS(device="npu", ascend_binding=None))
        result = _around_resolve_decode_backend(lambda item: "native", runner)
        self.assertEqual(result, "native")

    def test_none_from_graph_backend_keeps_the_original_backend(self):
        seen = {}

        def graph_backend(runner, memory_saver):
            seen["saver"] = memory_saver
            return None

        runner = NS(
            model_runner=NS(
                device="npu", ascend_binding=NS(graph_backend=graph_backend)
            )
        )
        result = _call_with_memory_saver(
            True,
            lambda: _around_resolve_decode_backend(lambda item: "native", runner),
        )
        self.assertEqual(result, "native")
        self.assertIs(seen["saver"], True)

    def test_accepted_runner_uses_the_plugin_backend(self):
        sentinel = object()
        runner = NS(
            model_runner=NS(
                device="npu",
                ascend_binding=NS(graph_backend=lambda item, saver: sentinel),
            )
        )
        result = _call_with_memory_saver(
            False,
            lambda: _around_resolve_decode_backend(
                lambda item: self.fail("original backend was used"), runner
            ),
        )
        self.assertIs(result, sentinel)


if __name__ == "__main__":
    unittest.main()
