"""SGLANG_NPU_MK_TP_VOTE mode parsing and the replicated-decline fast paths."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert, torch_npu: {exc}") from exc

from sgl_npu_mega.integration import binding, draft
from sgl_npu_mega.integration.binding import Binding, TargetRoute, replicated_target_decline
from sgl_npu_mega.integration.draft import replicated_draft_decline
from sgl_npu_mega.integration.supported_models import GLM52
from sgl_npu_mega.models.glm52.sglang_bridge import Glm52PackedDecodeBridge, NextNBridge


def make_batch(*, mode="decode", bs=1, greedy=True, seq_len=100, rows=1, logprob=False):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode=lambda: mode == "decode",
            is_target_verify=lambda: mode == "verify",
            is_idle=lambda: False,
        ),
        batch_size=bs,
        sampling_info=SimpleNamespace(is_all_greedy=greedy),
        return_logprob=logprob,
        seq_lens_cpu=[seq_len],
        input_ids=SimpleNamespace(numel=lambda: rows),
        out_cache_loc=SimpleNamespace(numel=lambda: rows),
        input_embeds=None,
    )


def make_forward(*, idle=False, bs=1):
    return SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: idle), batch_size=bs)


def make_binding(*, pd_decode=False, env=None):
    bridge = Glm52PackedDecodeBridge(SimpleNamespace(config=SimpleNamespace(num_attention_heads=64)))
    bridge.supports_batch_layout = lambda batch, mode, **kwargs: True
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("SGLANG_ASCEND", "SGLANG_NPU_MK"))}
    if env:
        clean.update(env)
    with patch.dict(os.environ, clean, clear=True):
        return Binding("target", "stepwise", 7, bridge, pd_decode=pd_decode, constraints=GLM52)


class VoteModeAndEnvTests(unittest.TestCase):
    def test_vote_mode_parsing_and_pd_override(self):
        self.assertEqual(make_binding().vote_mode, "replicated")
        for mode in ("auto", "always", "replicated", " Always "):
            self.assertEqual(
                make_binding(env={"SGLANG_NPU_MK_TP_VOTE": mode}).vote_mode,
                mode.strip().lower(),
            )
        self.assertEqual(make_binding(env={"SGLANG_NPU_MK_TP_VOTE": ""}).vote_mode, "replicated")
        for bad in ("never", "bogus"):
            with self.assertRaisesRegex(ValueError, "SGLANG_NPU_MK_TP_VOTE"):
                make_binding(env={"SGLANG_NPU_MK_TP_VOTE": bad})
        with patch.object(binding.logger, "warning") as warn:
            self.assertEqual(make_binding(pd_decode=True).vote_mode, "always")
        warn.assert_not_called()
        with self.assertLogs(binding.logger, level="WARNING") as logs:
            self.assertEqual(
                make_binding(pd_decode=True, env={"SGLANG_NPU_MK_TP_VOTE": "replicated"}).vote_mode,
                "always",
            )
        self.assertIn("ignored", logs.output[0])

    def test_debug_env_parsing(self):
        self.assertEqual(make_binding(env={"MK_DISPATCH_LOG_EVERY": "2"}).dispatch_log_every, 2)
        self.assertEqual(make_binding(env={"MK_AUDIT_DIR": "/tmp/audit"}).audit, "/tmp/audit")
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            make_binding(env={"MK_DISPATCH_LOG_EVERY": "-1"})


class ReplicatedDeclineAndFastPathTests(unittest.TestCase):
    def test_replicated_target_decline_cases(self):
        for label, batch, bs, capture, expected in (
            ("outside_decode", make_batch(mode="extend"), 1, False, True),
            ("empty_batch", make_batch(bs=0), 0, False, True),
            ("multi_batch", make_batch(bs=2, rows=2), 2, False, False),
            ("non_greedy", make_batch(greedy=False), 1, False, False),
            ("logprob", make_batch(logprob=True), 1, False, True),
            ("capture_skips_sampling", make_batch(logprob=True), 1, True, False),
            ("long_window", make_batch(seq_len=16385), 1, False, True),
            ("greedy_single_row", make_batch(), 1, False, False),
        ):
            with self.subTest(case=label):
                self.assertEqual(replicated_target_decline(batch, bs, capture), expected)

    def test_replicated_draft_decline_cases(self):
        stub = SimpleNamespace(steps=7, constraints=GLM52)
        for label, batch, forward, expected in (
            ("idle", make_batch(), make_forward(idle=True), True),
            ("empty_batch", make_batch(), make_forward(bs=0), True),
            ("multi_batch", make_batch(bs=2), make_forward(bs=2), False),
            ("non_greedy", make_batch(greedy=False), make_forward(), False),
            ("logprob", make_batch(logprob=True), make_forward(), True),
            ("long_window", make_batch(seq_len=16385), make_forward(), True),
            ("greedy_single_row", make_batch(), make_forward(), False),
        ):
            with self.subTest(case=label):
                self.assertEqual(replicated_draft_decline(stub, batch, forward), expected)

    def test_target_route_vote_modes(self):
        def run_route(mode, batch, *, generic_ready=True, capture=False):
            b = make_binding(env={"SGLANG_NPU_MK_TP_VOTE": mode})
            b.hit = Mock()
            with patch.object(binding, "agree_target_route", side_effect=lambda x: x) as vote:
                route = b.target_route(batch, generic_ready=generic_ready, short_ready=True, capture=capture)
            return route, vote, b.hit

        for mode in ("always", "auto", "replicated"):
            route, vote, hit = run_route(mode, make_batch(mode="verify", rows=8), capture=True)
            self.assertEqual(route, TargetRoute.SHORT)
            vote.assert_not_called()
            hit.assert_not_called()

        for mode, batch, generic_ready, expected_route, voted in (
            ("auto", make_batch(mode="extend"), True, TargetRoute.HOST, False),
            ("auto", make_batch(bs=0, rows=0), True, TargetRoute.HOST, False),
            ("auto", make_batch(greedy=False), True, TargetRoute.GENERIC, True),
            ("auto", make_batch(logprob=True), True, TargetRoute.HOST, False),
            ("auto", make_batch(seq_len=16385), True, TargetRoute.HOST, False),
            ("auto", make_batch(), True, TargetRoute.GENERIC, True),
            ("auto", make_batch(), False, TargetRoute.HOST, True),
            ("replicated", make_batch(), True, TargetRoute.GENERIC, False),
            ("always", make_batch(bs=0, rows=0), True, TargetRoute.HOST, True),
        ):
            with self.subTest(mode=mode, generic_ready=generic_ready, expected=expected_route):
                route, vote, _ = run_route(mode, batch, generic_ready=generic_ready)
                self.assertEqual(route, expected_route)
                if voted:
                    vote.assert_called_once_with(expected_route)
                else:
                    vote.assert_not_called()

    def test_draft_fast_path_vote_modes(self):
        def prepare(vote_mode, batch):
            b = object.__new__(Binding)
            b.role, b.draft_mode, b.steps, b.pd_decode = "nextn", "fused", 7, False
            b.constraints, b.vote_mode = GLM52, vote_mode
            b.bridge = NextNBridge(SimpleNamespace(config=SimpleNamespace(hidden_size=1)))
            runtime = draft.NpuEagleDraftRuntime(SimpleNamespace(hot_token_id=None), b)
            runner = SimpleNamespace(backend=SimpleNamespace(npu_binding=b), can_run_graph=Mock(return_value=True), capture_bs=[1])
            fwd = make_forward()
            fwd.spec_info = object()
            runtime.bind_draft_graphs(runner)
            with patch.object(draft, "all_admit", side_effect=bool) as vote:
                runtime.begin_draft_round(runner=runner, batch=batch, draft_input=fwd.spec_info, active=runner.can_run_graph(fwd))
            return getattr(fwd, "_npu_mk_draft_graph", None), vote

        for mode, batch, voted in (
            ("auto", make_batch(greedy=False), True),
            ("auto", make_batch(logprob=True), False),
            ("auto", make_batch(seq_len=16385), False),
            ("auto", make_batch(), True),
            ("replicated", make_batch(), False),
            ("always", make_batch(logprob=True), True),
        ):
            with self.subTest(mode=mode, voted=voted):
                res, vote = prepare(mode, batch)
                self.assertIsNone(res)
                vote.assert_called_once_with(False) if voted else vote.assert_not_called()


if __name__ == "__main__":
    unittest.main()
