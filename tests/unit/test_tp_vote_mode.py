"""SGLANG_NPU_MK_TP_VOTE mode parsing and the replicated-decline fast paths."""

import importlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.unit.fixtures.npu import require

require("bladert", "torch_npu")

from sgl_npu_mega.integration import binding, draft, routing
from sgl_npu_mega.integration.supported_models import GLM52
from sgl_npu_mega.integration.env import env_flag
from sgl_npu_mega.integration.binding import (
    Binding,
    TargetRoute,
    replicated_target_decline,
)
from sgl_npu_mega.integration.draft import replicated_draft_decline
from sgl_npu_mega.models.glm52.sglang_bridge import Glm52PackedDecodeBridge, NextNBridge


def make_batch(*, mode="decode", bs=1, greedy=True, seq_len=100, rows=1):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode=lambda: mode == "decode",
            is_target_verify=lambda: mode == "verify",
            is_idle=lambda: False,
        ),
        batch_size=bs,
        sampling_info=SimpleNamespace(is_all_greedy=greedy),
        return_logprob=False,
        seq_lens_cpu=[seq_len],
        input_ids=SimpleNamespace(numel=lambda: rows),
        out_cache_loc=SimpleNamespace(numel=lambda: rows),
        input_embeds=None,
    )


def make_forward(*, idle=False, bs=1):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: idle),
        batch_size=bs,
    )


def clean_env(extra=None):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("SGLANG_ASCEND", "SGLANG_NPU_MK"))
    }
    if extra:
        env.update(extra)
    return env


def make_binding(*, pd_decode=False, env=None):
    bridge = Glm52PackedDecodeBridge(
        SimpleNamespace(config=SimpleNamespace(num_attention_heads=64))
    )
    bridge.supports_batch_layout = lambda batch, mode, **kwargs: True
    with patch.dict(os.environ, clean_env(env), clear=True):
        return Binding(
            "target",
            "stepwise",
            7,
            bridge,
            pd_decode=pd_decode,
            constraints=GLM52,
        )


class VoteTimingEnv(unittest.TestCase):
    _KEYS = ("MK_VOTE_TIMING", "SGLANG_NPU_MK_VOTE_TIMING")

    def _reload_with(self, **env):
        saved = {key: os.environ.pop(key, None) for key in self._KEYS}
        os.environ.update(env)
        try:
            importlib.reload(routing)
            return routing._VOTE_TIMING
        finally:
            for key in self._KEYS:
                os.environ.pop(key, None)
            for key, value in saved.items():
                if value is not None:
                    os.environ[key] = value
            importlib.reload(routing)

    def test_reads_downgraded_name(self):
        self.assertTrue(self._reload_with(MK_VOTE_TIMING="1"))
        self.assertFalse(self._reload_with(MK_VOTE_TIMING="0"))

    def test_ignores_old_name(self):
        self.assertFalse(self._reload_with(SGLANG_NPU_MK_VOTE_TIMING="1"))


class VoteModeParsing(unittest.TestCase):
    def test_defaults_to_replicated(self):
        self.assertEqual(make_binding().vote_mode, "replicated")

    def test_env_selects_mode(self):
        for mode in ("auto", "always", "replicated"):
            self.assertEqual(
                make_binding(env={"SGLANG_NPU_MK_TP_VOTE": mode}).vote_mode, mode
            )

    def test_unknown_mode_is_rejected(self):
        # env_choice treats a blank value as unset, matching the official contract.
        self.assertEqual(
            make_binding(env={"SGLANG_NPU_MK_TP_VOTE": ""}).vote_mode, "replicated"
        )
        for bad in ("never", "bogus"):
            with self.assertRaisesRegex(ValueError, "SGLANG_NPU_MK_TP_VOTE"):
                make_binding(env={"SGLANG_NPU_MK_TP_VOTE": bad})

    def test_pd_decode_forces_always(self):
        binding_obj = make_binding(
            pd_decode=True, env={"SGLANG_NPU_MK_TP_VOTE": "replicated"}
        )
        self.assertEqual(binding_obj.vote_mode, "always")

    def test_pd_decode_warns_when_env_is_set(self):
        with self.assertLogs(binding.logger, level="WARNING") as logs:
            binding_obj = make_binding(
                pd_decode=True, env={"SGLANG_NPU_MK_TP_VOTE": "replicated"}
            )
        self.assertEqual(binding_obj.vote_mode, "always")
        self.assertIn("ignored", logs.output[0])

    def test_pd_decode_is_silent_without_env(self):
        with patch.object(binding.logger, "warning") as warn:
            make_binding(pd_decode=True)
        warn.assert_not_called()


class TargetDecline(unittest.TestCase):
    def test_declines_outside_decode(self):
        self.assertTrue(replicated_target_decline(make_batch(mode="extend"), 1, False))

    def test_declines_empty_batch(self):
        self.assertTrue(replicated_target_decline(make_batch(bs=0), 0, False))

    def test_admits_multi_batch(self):
        self.assertFalse(replicated_target_decline(make_batch(bs=2, rows=2), 2, False))

    def test_admits_non_greedy(self):
        self.assertFalse(
            replicated_target_decline(make_batch(greedy=False), 1, False)
        )

    def test_capture_skips_the_sampling_check(self):
        self.assertFalse(replicated_target_decline(make_batch(greedy=False), 1, True))

    def test_declines_long_window(self):
        self.assertTrue(
            replicated_target_decline(make_batch(seq_len=16385), 1, False)
        )

    def test_admits_greedy_single_row(self):
        self.assertFalse(replicated_target_decline(make_batch(), 1, False))


class TargetRouteFastPath(unittest.TestCase):
    def _route(
        self, binding_obj, batch, *, generic_ready=True, short_ready=True, capture=False
    ):
        binding_obj.hit = Mock()
        with patch.object(
            binding, "agree_target_route", side_effect=lambda local: local
        ) as vote:
            route = binding_obj.target_route(
                batch, generic_ready=generic_ready, short_ready=short_ready, capture=capture
            )
        return route, vote

    def test_capture_leaves_the_route_vote_to_the_backend(self):
        for mode in ("always", "auto", "replicated"):
            with self.subTest(mode=mode):
                binding_obj = make_binding(env={"SGLANG_NPU_MK_TP_VOTE": mode})
                route, vote = self._route(
                    binding_obj, make_batch(mode="verify", rows=8), capture=True
                )
                self.assertEqual(route, TargetRoute.SHORT)
                vote.assert_not_called()
                binding_obj.hit.assert_not_called()

    def test_replicated_decline_skips_the_vote(self):
        binding_obj = make_binding(env={"SGLANG_NPU_MK_TP_VOTE": "auto"})
        for batch in (
            make_batch(mode="extend"),
            make_batch(bs=0, rows=0),
            make_batch(seq_len=16385),
        ):
            route, vote = self._route(binding_obj, batch)
            self.assertEqual(route, TargetRoute.HOST)
            vote.assert_not_called()

    def test_admissible_batch_still_votes_in_auto(self):
        route, vote = self._route(
            make_binding(env={"SGLANG_NPU_MK_TP_VOTE": "auto"}), make_batch()
        )
        self.assertEqual(route, TargetRoute.GENERIC)
        vote.assert_called_once_with(TargetRoute.GENERIC)

    def test_non_greedy_batch_routes_and_votes_in_auto(self):
        route, vote = self._route(
            make_binding(env={"SGLANG_NPU_MK_TP_VOTE": "auto"}),
            make_batch(greedy=False),
        )
        self.assertEqual(route, TargetRoute.GENERIC)
        vote.assert_called_once_with(TargetRoute.GENERIC)

    def test_local_host_without_decline_still_votes_in_auto(self):
        binding_obj = make_binding(env={"SGLANG_NPU_MK_TP_VOTE": "auto"})
        route, vote = self._route(binding_obj, make_batch(), generic_ready=False)
        self.assertEqual(route, TargetRoute.HOST)
        vote.assert_called_once_with(TargetRoute.HOST)

    def test_default_replicated_mode_never_votes(self):
        binding_obj = make_binding()
        route, vote = self._route(binding_obj, make_batch())
        self.assertEqual(route, TargetRoute.GENERIC)
        vote.assert_not_called()

    def test_always_mode_votes_even_on_decline(self):
        binding_obj = make_binding(env={"SGLANG_NPU_MK_TP_VOTE": "always"})
        route, vote = self._route(binding_obj, make_batch(bs=0, rows=0))
        self.assertEqual(route, TargetRoute.HOST)
        vote.assert_called_once_with(TargetRoute.HOST)


class DraftDecline(unittest.TestCase):
    def test_declines_idle(self):
        self.assertTrue(
            replicated_draft_decline(
                SimpleNamespace(steps=7, constraints=GLM52), make_batch(), make_forward(idle=True)
            )
        )

    def test_declines_empty_batch(self):
        self.assertTrue(
            replicated_draft_decline(
                SimpleNamespace(steps=7, constraints=GLM52), make_batch(), make_forward(bs=0)
            )
        )

    def test_admits_multi_batch(self):
        self.assertFalse(
            replicated_draft_decline(
                SimpleNamespace(steps=7, constraints=GLM52), make_batch(bs=2), make_forward(bs=2)
            )
        )

    def test_admits_non_greedy(self):
        self.assertFalse(
            replicated_draft_decline(
                SimpleNamespace(steps=7, constraints=GLM52), make_batch(greedy=False), make_forward()
            )
        )

    def test_declines_long_window(self):
        self.assertTrue(
            replicated_draft_decline(
                SimpleNamespace(steps=7, constraints=GLM52), make_batch(seq_len=16385), make_forward()
            )
        )

    def test_admits_greedy_single_row(self):
        self.assertFalse(
            replicated_draft_decline(
                SimpleNamespace(steps=7, constraints=GLM52), make_batch(), make_forward()
            )
        )


class DraftFastPath(unittest.TestCase):
    def _prepare(self, vote_mode, batch, forward_batch):
        binding_obj = object.__new__(Binding)
        binding_obj.role, binding_obj.draft_mode, binding_obj.steps = (
            "nextn",
            "fused",
            7,
        )
        binding_obj.pd_decode = False
        binding_obj.constraints = GLM52
        binding_obj.vote_mode = vote_mode
        binding_obj.bridge = NextNBridge(SimpleNamespace(config=SimpleNamespace(hidden_size=1)))
        worker = SimpleNamespace(hot_token_id=None)
        runtime = draft.NpuEagleDraftRuntime(worker, binding_obj)
        runner = SimpleNamespace(
            backend=SimpleNamespace(npu_binding=binding_obj),
            can_run_graph=Mock(return_value=True),
            capture_bs=[1],
        )
        forward_batch.spec_info = object()
        runtime.bind_draft_graphs(runner)
        with patch.object(draft, "all_admit", side_effect=bool) as vote:
            active = runner.can_run_graph(forward_batch)
            runtime.begin_draft_round(
                runner=runner,
                batch=batch,
                draft_input=forward_batch.spec_info,
                active=active,
            )
        return getattr(forward_batch, "_npu_mk_draft_graph", None), vote

    def test_replicated_decline_skips_admission(self):
        for batch in (make_batch(seq_len=16385),):
            result, vote = self._prepare("auto", batch, make_forward())
            self.assertIsNone(result)
            vote.assert_not_called()

    def test_admissible_batch_still_votes(self):
        result, vote = self._prepare("auto", make_batch(), make_forward())
        self.assertIsNone(result)
        vote.assert_called_once_with(False)

    def test_replicated_mode_uses_local_graph_state(self):
        result, vote = self._prepare("replicated", make_batch(), make_forward())
        self.assertIsNone(result)
        vote.assert_not_called()

    def test_always_mode_votes_even_on_decline(self):
        result, vote = self._prepare("always", make_batch(seq_len=16385), make_forward())
        self.assertIsNone(result)
        vote.assert_called_once_with(False)


class EnvFlagTests(unittest.TestCase):
    def test_truthy_spellings(self):
        for value in ("1", "true", "TRUE", "yes", "y", "on", " on "):
            with self.subTest(value=value), patch.dict(
                os.environ, {"TEST_ENV_FLAG": value}, clear=True
            ):
                self.assertTrue(env_flag("TEST_ENV_FLAG"))

    def test_other_spellings_are_false(self):
        for value in ("", "0", "false", "n", "no", "off", "2"):
            with self.subTest(value=value), patch.dict(
                os.environ, {"TEST_ENV_FLAG": value}, clear=True
            ):
                self.assertFalse(env_flag("TEST_ENV_FLAG"))

        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(env_flag("TEST_ENV_FLAG"))


class DebugEnvTests(unittest.TestCase):
    def test_debug_dispatch_log_every_is_read(self):
        self.assertEqual(
            make_binding(env={"MK_DISPATCH_LOG_EVERY": "2"}).dispatch_log_every, 2
        )

    def test_old_dispatch_name_is_ignored(self):
        self.assertEqual(
            make_binding(env={"SGLANG_NPU_MK_DISPATCH_LOG_EVERY": "2"}).dispatch_log_every,
            0,
        )

    def test_invalid_debug_dispatch_log_every_raises(self):
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            make_binding(env={"MK_DISPATCH_LOG_EVERY": "-1"})

    def test_debug_audit_dir_is_read(self):
        self.assertEqual(make_binding(env={"MK_AUDIT_DIR": "/tmp/audit"}).audit, "/tmp/audit")

    def test_old_audit_name_is_ignored(self):
        self.assertIsNone(
            make_binding(env={"SGLANG_NPU_MK_AUDIT_DIR": "/tmp/audit"}).audit
        )


if __name__ == "__main__":
    unittest.main()
