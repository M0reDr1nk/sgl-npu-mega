"""Session replay warm-up inside the capture context."""

import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock
from unittest.mock import Mock

if __package__:
    from .graph_backend_fixtures import warmup_modules
else:
    from graph_backend_fixtures import warmup_modules

graph, _ = warmup_modules()
TargetRoute = graph.TargetRoute


class SessionWarmupTests(unittest.TestCase):
    def setUp(self):
        for name in ("SGLANG_NPU_MK_SESSION_WARMUP", "SGLANG_NPU_MK_SESSION_WARMUP_COUNT"):
            self.addCleanup(lambda n=name: os.environ.pop(n, None))
        os.environ["SGLANG_NPU_MK_SESSION_WARMUP"] = "1"

    def _backend(self):
        backend = graph.MegaGraphBackend.__new__(graph.MegaGraphBackend)
        backend.npu_binding = SimpleNamespace(role="target", draft_mode="fused", steps=5, bridge=Mock())
        backend._decode_runner = SimpleNamespace(eagle_worker=Mock())
        backend._device_module = Mock()
        return backend

    def test_replays_the_unit_once_and_synchronizes(self):
        backend = self._backend()
        unit, batch = Mock(), Mock()
        backend._warm_session(unit, batch, mode="target_verify",
                              variant=TargetRoute.GENERIC, shape_key="k")
        replay = backend.npu_binding.bridge.replay
        replay.assert_called_once()
        self.assertIs(replay.call_args.args[0], unit)
        self.assertIs(replay.call_args.args[1], batch)
        self.assertEqual(replay.call_args.kwargs["mode"], "target_verify")
        self.assertEqual(replay.call_args.kwargs["variant"], TargetRoute.GENERIC)
        self.assertNotIn("worker", replay.call_args.kwargs)
        backend._device_module.synchronize.assert_called_once()

    def test_disabled_by_env(self):
        os.environ["SGLANG_NPU_MK_SESSION_WARMUP"] = "0"
        backend = self._backend()
        backend._warm_session(Mock(), Mock(), mode="target_verify",
                              variant=TargetRoute.GENERIC, shape_key="k")
        backend.npu_binding.bridge.replay.assert_not_called()

    def test_count_is_respected(self):
        os.environ["SGLANG_NPU_MK_SESSION_WARMUP_COUNT"] = "3"
        backend = self._backend()
        backend._warm_session(Mock(), Mock(), mode="draft_decode",
                              variant=TargetRoute.SHORT, shape_key="k")
        self.assertEqual(backend.npu_binding.bridge.replay.call_count, 3)

    def test_replay_failure_propagates(self):
        backend = self._backend()
        backend.npu_binding.bridge.replay.side_effect = RuntimeError("boom")
        with self.assertRaisesRegex(RuntimeError, "boom"):
            backend._warm_session(Mock(), Mock(), mode="target_verify",
                                  variant=TargetRoute.GENERIC, shape_key="k")
        self.assertEqual(backend.npu_binding.bridge.replay.call_count, 1)

    def _draft_backend(self, attn_backends=(Mock(),)):
        backend = self._backend()
        backend.npu_binding.role = "nextn"
        backend._decode_runner.draft_attn_backend = SimpleNamespace(
            attn_backends=list(attn_backends)
        )
        return backend

    @staticmethod
    def _record_context(events):
        @contextmanager
        def fake_forward_context(forward_ctx, forward_batch=None):
            events.append(("enter", forward_batch))
            yield
            events.append(("exit", None))

        return fake_forward_context

    def test_draft_replay_runs_inside_the_draft_forward_context(self):
        backend = self._draft_backend()
        batch, events = Mock(), []
        backend.npu_binding.bridge.replay.side_effect = lambda *a, **k: events.append(
            ("replay", None)
        )
        with mock.patch.object(graph, "forward_context", self._record_context(events)):
            backend._warm_session(Mock(), batch, mode="draft_decode",
                                  variant=TargetRoute.GENERIC, shape_key="k")
        self.assertEqual([name for name, _ in events], ["enter", "replay", "exit"])
        self.assertIs(events[0][1], batch)
        self.assertNotIn("worker", backend.npu_binding.bridge.replay.call_args.kwargs)

    def test_target_replay_does_not_enter_a_forward_context(self):
        backend = self._backend()
        events = []
        backend.npu_binding.bridge.replay.side_effect = lambda *a, **k: events.append(
            ("replay", None)
        )
        with mock.patch.object(graph, "forward_context", self._record_context(events)):
            backend._warm_session(Mock(), Mock(), mode="target_verify",
                                  variant=TargetRoute.GENERIC, shape_key="k")
        self.assertEqual([name for name, _ in events], ["replay"])

    def test_draft_without_attn_backends_still_replays(self):
        backend = self._draft_backend(attn_backends=())
        events = []
        backend.npu_binding.bridge.replay.side_effect = lambda *a, **k: events.append(
            ("replay", None)
        )
        with mock.patch.object(graph, "forward_context", self._record_context(events)):
            backend._warm_session(Mock(), Mock(), mode="draft_decode",
                                  variant=TargetRoute.GENERIC, shape_key="k")
        self.assertEqual([name for name, _ in events], ["replay"])

    def test_capture_session_replays_before_the_scratch_kv_is_released(self):
        backend = graph.MegaGraphBackend.__new__(graph.MegaGraphBackend)
        backend.npu_binding = SimpleNamespace(
            role="target", draft_mode="fused", steps=5, bridge=Mock(), hit=Mock()
        )
        backend._decode_runner = SimpleNamespace(eagle_worker=Mock())
        backend._device_module = Mock()
        backend._borrow_capture_kv = False
        backend._sessions, backend._short_sessions, backend._step_sessions = (
            {}, {}, {},
        )
        unit = Mock()
        backend._make_session_recorder = Mock(return_value="build")
        backend._capture_unit = Mock(return_value=unit)
        events = []

        @contextmanager
        def stage_capture_batch(batch, **_):
            events.append("open")
            try:
                yield batch
            finally:
                events.append("close")

        backend.npu_binding.bridge.stage_capture_batch = stage_capture_batch
        backend.npu_binding.bridge.replay.side_effect = lambda *a, **k: events.append(
            "replay"
        )

        with mock.patch.object(graph, "all_admit", return_value=True):
            backend._capture_session("k", Mock())
            self.assertEqual(events, ["open", "replay", "close"])
            self.assertIs(backend._sessions["k"], unit)
            backend.npu_binding.hit.assert_any_call("warmup_replay_target_verify")

            failed_unit = Mock()
            backend._capture_unit.return_value = failed_unit
            backend.npu_binding.hit.reset_mock()
            backend.npu_binding.bridge.replay.side_effect = RuntimeError("boom")
            with self.assertRaisesRegex(RuntimeError, "boom"):
                backend._capture_session("failed", Mock())
            failed_unit.runtime.close.assert_called_once()
            self.assertNotIn("failed", backend._sessions)
            self.assertEqual(events[-2:], ["open", "close"])
            backend.npu_binding.hit.assert_called_once_with("warmup_target_verify")


if __name__ == "__main__":
    unittest.main()
