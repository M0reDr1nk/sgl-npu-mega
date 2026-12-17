"""Session replay warm-up inside the capture context."""

import os
import sys
from importlib import import_module
import sgl_npu_mega.integration as integration
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock
from unittest.mock import Mock

fixtures = import_module(".graph_backend_fixtures", __package__) if __package__ else import_module("graph_backend_fixtures")
graph, _ = fixtures.warmup_modules()
TargetRoute = graph.TargetRoute


class DraftHostHookTests(unittest.TestCase):
    def test_can_run_preserves_host_decision_without_strategy(self):
        backend = object.__new__(graph.MegaGraphBackend)
        backend._strategy = None
        batch, key = object(), object()
        for ready in (True, False):
            with mock.patch.object(graph.NPUCudaGraphBackend, "can_run", return_value=ready, create=True) as native:
                self.assertIs(backend.can_run(batch, key), ready)
                native.assert_called_once_with(batch, key)

    def test_tail_hook_filters_runner_and_is_removed_on_failure(self):
        hooks = [Mock()]
        runner = SimpleNamespace(model_runner=SimpleNamespace(capture_tail_hooks=hooks))
        batch = object()

        def capture():
            hooks[-1](runner, None, batch, 1)
            hooks[-1](object(), None, object(), 1)

        self.assertIs(graph.capture_draft_batch(runner, capture), batch)
        self.assertEqual(len(hooks), 1)
        with self.assertRaisesRegex(RuntimeError, "native capture"):
            graph.capture_draft_batch(runner, Mock(side_effect=RuntimeError("native capture")))
        self.assertEqual(len(hooks), 1)

    def test_host_processor_preserves_wrapped_output_and_wraps_raw_logits(self):
        model = SimpleNamespace(logits_processor=Mock(), lm_head=object())
        batch = SimpleNamespace(input_ids=object())
        hidden = object()
        modules = {"sglang.srt.layers.logits_processor": SimpleNamespace(LogitsProcessorOutput=SimpleNamespace)}
        modules["sglang.srt.speculative.eagle_megakernel"] = SimpleNamespace(EagleDraftRuntime=object)
        modules["sglang.srt.runtime_context"] = SimpleNamespace(get_parallel=Mock())
        for parent in ("sglang.srt.layers", "sglang.srt.speculative", "sglang.srt"):
            mod = sys.modules.get(parent)
            if mod is not None and hasattr(mod, "__dict__"):
                self.enterContext(mock.patch.dict(vars(mod)))
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(vars(integration)):
            draft = import_module("sgl_npu_mega.integration.draft")
            wrapped = SimpleNamespace(next_token_logits=object())
            model.logits_processor.return_value = wrapped
            self.assertIs(draft.process_logits(model, batch, hidden), wrapped)
            model.logits_processor.assert_called_once_with(batch.input_ids, hidden, model.lm_head, batch, None)
            model.logits_processor.return_value = wrapped.next_token_logits
            self.assertIs(draft.process_logits(model, batch, hidden).next_token_logits, wrapped.next_token_logits)


class SessionWarmupTests(unittest.TestCase):
    def setUp(self):
        for name in ("SGLANG_NPU_MK_SESSION_WARMUP", "SGLANG_NPU_MK_SESSION_WARMUP_COUNT"):
            self.addCleanup(lambda n=name: os.environ.pop(n, None))
        os.environ["SGLANG_NPU_MK_SESSION_WARMUP"] = "1"

    def test_flash_warmup_count_includes_one_tuning_launch(self):
        from sgl_npu_mega.models.glm53_flash import glm53_flash_session as session

        for enabled, raw, count in (("off", "3", 0), ("on", "0", 0), ("1", "3", 3), ("1", "bad", 1)):
            runtime = Mock()
            env = {"SGLANG_NPU_MK_SESSION_WARMUP": enabled, "SGLANG_NPU_MK_SESSION_WARMUP_COUNT": raw,
                   "SGLANG_NPU_MK_STAGE_PREWARM": "false"}
            with (self.subTest(enabled=enabled, raw=raw), mock.patch.dict(os.environ, env),
                  fixtures.tp_group(), mock.patch.object(session, "_tp_hashes_match", return_value=True),
                  mock.patch.dict(sys.modules, {"sgl_npu_mega.integration.graph_backend": graph})):
                self.assertEqual(graph.warmup_config(), (False, count))
                session.run_static_tuning(1, runtime, admit=bool)
                self.assertEqual(runtime.run_with_static_tuning.call_count, int(count > 0))
                self.assertEqual(runtime.run.call_count, max(count - 1, 0))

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

            failed_unit = Mock(runtime=Mock())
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
