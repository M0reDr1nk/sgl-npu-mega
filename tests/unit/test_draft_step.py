import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sgl_npu_mega.integration import draft_step
from sgl_npu_mega.integration.binding import Binding, open_role
from sgl_npu_mega.integration.policy import (
    draft_mode,
    mk_draft_enabled,
    stepwise_mk_draft,
)


def _clear_caches():
    for fn in (draft_mode, mk_draft_enabled, stepwise_mk_draft):
        cache_clear = getattr(fn, "cache_clear", None)
        if cache_clear is not None:
            cache_clear()


def _cfg():
    return NS(
        cuda_graph_config=None,
        device="npu",
        max_running_requests=1,
        page_size=128,
        kv_cache_dtype="fp8_e4m3",
        disaggregation_mode="null",
        disable_overlap_schedule=False,
        attn_dp_size=1,
        dwdp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        attn_cp_size=1,
        moe_dp_size=1,
        dcp_size=1,
        tp_size=8,
        enable_return_hidden_states=False,
        enable_return_routed_experts=False,
        enable_return_indexer_topk=False,
        enable_hisparse=False,
        enable_hierarchical_cache=False,
        enable_watermark=False,
        enable_lora=False,
        enable_two_batch_overlap=False,
        speculative_adaptive=False,
        enable_multi_layer_eagle=False,
        speculative_use_rejection_sampling=False,
        return_hidden_states_mode=None,
        speculative_algorithm="NEXTN",
        speculative_eagle_topk=1,
        speculative_num_steps=7,
        speculative_num_draft_tokens=8,
    )


def _open_nextn():
    return open_role(
        NS(physical_slots=True, model=Mock(), token_to_kv_pool=Mock()),
        _cfg(),
        "nextn",
        accept=lambda model, pool, *, draft: ([], Mock()),
        shape_ok=lambda batch, steps: True,
        build_runtime=Mock(),
    )


class DraftSwitchTests(unittest.TestCase):
    def setUp(self):
        _clear_caches()
        self.addCleanup(_clear_caches)

    def test_switches_are_independent(self):
        for env, mk, mode in (
            ({}, False, "native"),
            ({"SGLANG_NPU_FUSE_DRAFT_DECODE": "1"}, True, "decode_loop"),
            ({"SGLANG_NPU_MK_DRAFT_DECODE": "1"}, True, "native"),
            (
                {"SGLANG_NPU_MK_DRAFT_DECODE": "1", "SGLANG_NPU_FUSE_DRAFT_DECODE": "1"},
                True,
                "decode_loop",
            ),
            (
                {"SGLANG_NPU_MK_DRAFT_DECODE": "0", "SGLANG_NPU_FUSE_DRAFT_DECODE": "0"},
                False,
                "native",
            ),
        ):
            with self.subTest(env=env):
                with patch.dict(os.environ, env, clear=True):
                    _clear_caches()
                    self.assertEqual(mk_draft_enabled(), mk)
                    self.assertEqual(draft_mode(), mode)

    def test_fusing_without_mk_draft_is_rejected(self):
        with patch.dict(
            os.environ,
            {"SGLANG_NPU_MK_DRAFT_DECODE": "0", "SGLANG_NPU_FUSE_DRAFT_DECODE": "1"},
            clear=True,
        ):
            _clear_caches()
            with self.assertRaises(ValueError):
                mk_draft_enabled()

    def test_stepwise_is_mk_draft_without_fusion(self):
        with patch.dict(
            os.environ,
            {"SGLANG_NPU_MK_DRAFT_DECODE": "1", "SGLANG_NPU_FUSE_DRAFT_DECODE": "0"},
            clear=True,
        ):
            _clear_caches()
            self.assertTrue(stepwise_mk_draft())
        with patch.dict(
            os.environ,
            {"SGLANG_NPU_MK_DRAFT_DECODE": "1", "SGLANG_NPU_FUSE_DRAFT_DECODE": "1"},
            clear=True,
        ):
            _clear_caches()
            self.assertFalse(stepwise_mk_draft())

    def test_nextn_binds_for_stepwise_but_not_for_sglang_draft(self):
        with patch.dict(os.environ, {"SGLANG_NPU_MK_DRAFT_DECODE": "1"}, clear=True):
            _clear_caches()
            binding = _open_nextn()
            self.assertIsInstance(binding, Binding)
            self.assertEqual(binding.role, "nextn")
            self.assertEqual(binding.mode, "native")
        with patch.dict(os.environ, {}, clear=True):
            _clear_caches()
            declined = _open_nextn()
            self.assertTrue(declined.expected)
            self.assertIn("MK does not run the draft model", declined.reason)

    def test_stepwise_binding_does_not_install_the_fused_backend(self):
        binding = Binding("nextn", "native", 7, Mock())
        runner = Mock()
        self.assertIsNone(binding.graph_backend(runner, False))


class StepwiseDispatchTests(unittest.TestCase):
    def _batch(self, **overrides):
        batch = NS(
            forward_mode=NS(is_decode=lambda: True, is_idle=lambda: False),
            batch_size=1,
            input_ids=torch.zeros(1, dtype=torch.int32),
            out_cache_loc=torch.zeros(1, dtype=torch.int64),
            positions=torch.zeros(1, dtype=torch.int64),
            spec_info=NS(hidden_states=torch.zeros(1, 8, dtype=torch.bfloat16)),
        )
        for key, value in overrides.items():
            setattr(batch, key, value)
        return batch

    def _runner(self):
        return NS(
            is_draft_worker=True,
            model=NS(logits_processor=Mock(), lm_head=Mock()),
        )

    def test_eligible_step_does_not_require_greedy(self):
        binding = Binding("nextn", "native", 7, Mock())
        batch = self._batch()
        # No sampling_info at all: the unfused mode keeps SGLang's full sampler.
        self.assertTrue(draft_step._eligible(self._runner(), binding, batch))

    def test_ineligible_shapes_fall_back(self):
        binding = Binding("nextn", "native", 7, Mock())
        runner = self._runner()
        for overrides in (
            {"batch_size": 2},
            {"input_ids": torch.zeros(2, dtype=torch.int32)},
            {"out_cache_loc": None},
            {"positions": torch.zeros(2, dtype=torch.int64)},
            {"spec_info": NS(hidden_states=None)},
            {"spec_info": NS(hidden_states=torch.zeros(1, 8, dtype=torch.float16))},
        ):
            with self.subTest(overrides=list(overrides)):
                self.assertFalse(
                    draft_step._eligible(runner, binding, self._batch(**overrides))
                )

    def test_fused_binding_is_left_to_the_suffix_graph(self):
        binding = Binding("nextn", "decode_loop", 7, Mock())
        self.assertFalse(draft_step._eligible(self._runner(), binding, self._batch()))

    def test_never_taken_over_inside_a_device_graph_capture(self):
        binding = Binding("nextn", "native", 7, Mock())
        with patch.object(
            torch.npu, "is_current_stream_capturing", return_value=True
        ):
            self.assertFalse(
                draft_step._eligible(self._runner(), binding, self._batch())
            )
        with patch.object(
            torch.npu, "is_current_stream_capturing", return_value=False
        ):
            self.assertTrue(
                draft_step._eligible(self._runner(), binding, self._batch())
            )

    def test_target_runner_is_never_taken_over(self):
        binding = Binding("target", "native", 7, Mock())
        runner = self._runner()
        runner.is_draft_worker = False
        self.assertFalse(draft_step._eligible(runner, binding, self._batch()))

    def test_around_forward_runs_one_step_or_defers(self):
        # "always" exercises the vote path; the default replicated mode skips
        # the collective and never defers on all_admit.
        with patch.dict(os.environ, {"SGLANG_ASCEND_TP_VOTE": "always"}):
            binding = Binding("nextn", "native", 7, Mock())
        runner = self._runner()
        runner.npu_binding = binding
        original = Mock(return_value="stock")
        batch = self._batch()
        with patch.object(draft_step, "_run_step", return_value="mk") as step, patch(
            "sgl_npu_mega.integration.binding.all_admit", return_value=True
        ):
            self.assertEqual(
                draft_step._around_model_forward(original, runner, batch), "mk"
            )
            step.assert_called_once()
            original.assert_not_called()
        with patch.object(draft_step, "_run_step") as step, patch(
            "sgl_npu_mega.integration.binding.all_admit", return_value=False
        ):
            self.assertEqual(
                draft_step._around_model_forward(original, runner, batch), "stock"
            )
            step.assert_not_called()

    def test_no_binding_defers_to_sglang(self):
        original = Mock(return_value="stock")
        runner = self._runner()
        self.assertEqual(
            draft_step._around_model_forward(original, runner, self._batch()), "stock"
        )
        original.assert_called_once()

    def test_install_is_a_noop_unless_stepwise(self):
        with patch.dict(os.environ, {}, clear=True):
            _clear_caches()
            self.assertFalse(draft_step.install_draft_step())

    def test_draft_graph_replay_declines_in_stepwise_mode(self):
        from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime

        runtime = NpuEagleDraftRuntime(Mock(), Binding("nextn", "native", 7, Mock()))
        self.assertIsNone(
            runtime.replay_draft_graph(
                runner=Mock(), batch=Mock(), forward_batch=Mock(), shape_key=None
            )
        )


if __name__ == "__main__":
    unittest.main()
