import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, create_autospec, patch

import torch

from sgl_npu_mega.integration import draft_step
from sgl_npu_mega.integration.binding import Binding, open_role
from sgl_npu_mega.integration.policy import (
    ModelConstraints,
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
    def _batch(self, batch_size=1, **overrides):
        batch = NS(
            forward_mode=NS(is_decode=lambda: True, is_idle=lambda: False),
            batch_size=batch_size,
            input_ids=torch.arange(batch_size, dtype=torch.int32),
            out_cache_loc=torch.arange(32, 32 + batch_size, dtype=torch.int64),
            positions=torch.arange(8, 8 + batch_size, dtype=torch.int64),
            seq_lens_cpu=list(range(8, 8 + batch_size)),
            spec_info=NS(hidden_states=torch.zeros(batch_size, 8, dtype=torch.bfloat16)),
        )
        for key, value in overrides.items():
            setattr(batch, key, value)
        return batch

    def _runner(self):
        return NS(
            model=NS(config=NS(hidden_size=8), logits_processor=Mock(), lm_head=Mock()),
        )

    def test_graph_dispatch_uses_round_seed_and_preserves_native_decision(self):
        model_runner = self._runner()
        runner = NS(model_runner=model_runner)
        binding = Binding("nextn", "native", 7, Mock())
        batch = self._batch(input_ids=None, out_cache_loc=torch.arange(binding.steps))
        batch.spec_info.topk_index = torch.tensor([[42]])
        native = Mock(return_value=True)
        # The same runner can encounter both supported and unsupported rounds.
        for other_binding in (None, NS(role="nextn", mode="native")):
            model_runner.npu_binding = other_binding
            self.assertTrue(draft_step._around_can_run_graph(native, runner, batch))
            native.assert_called_once_with(runner, batch)
            native.reset_mock()
        model_runner.npu_binding = binding
        self.assertFalse(draft_step._around_can_run_graph(native, runner, batch))
        native.assert_not_called()

        for size in (2, 3, 4):
            with self.subTest(batch_size=size):
                batch = self._batch(
                    batch_size=size,
                    input_ids=None,
                    out_cache_loc=torch.arange(size * binding.steps),
                )
                batch.spec_info.topk_index = torch.arange(size).view(size, 1)
                self.assertFalse(draft_step._around_can_run_graph(native, runner, batch))
                native.assert_not_called()

        # A round with only one write slot per request stays on the native path.
        batch.out_cache_loc = torch.arange(batch.batch_size)
        for native_result in (True, False):
            native.return_value = native_result
            self.assertEqual(
                draft_step._around_can_run_graph(native, runner, batch), native_result
            )
            native.assert_called_once_with(runner, batch)
            native.reset_mock()

    def test_eligible_step_does_not_require_greedy(self):
        binding = Binding("nextn", "native", 7, Mock())
        batch = self._batch()
        # No sampling_info at all: the unfused mode keeps SGLang's full sampler.
        self.assertTrue(draft_step._eligible(self._runner(), binding, batch))

    def test_ineligible_shapes_fall_back(self):
        binding = Binding("nextn", "native", 7, Mock())
        runner = self._runner()
        for overrides in (
            {"batch_size": 0},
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

    def test_step_and_round_use_the_fused_decode_window_limit(self):
        binding = Binding(
            "nextn", "native", 7, Mock(), constraints=ModelConstraints(max_window=128)
        )
        runner = self._runner()
        batch = self._batch(batch_size=2, seq_lens_cpu=[8, 122])
        self.assertTrue(draft_step._eligible(runner, binding, batch))
        batch.seq_lens_cpu[1] = 123
        self.assertFalse(draft_step._eligible(runner, binding, batch))

        batch.spec_info.topk_index = batch.input_ids.view(2, 1)
        batch.out_cache_loc = torch.arange(2 * binding.steps)
        self.assertFalse(draft_step._eligible(runner, binding, batch, whole_round=True))
        batch.seq_lens_cpu[1] = 122
        self.assertTrue(draft_step._eligible(runner, binding, batch, whole_round=True))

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

    def test_run_step_hands_one_slot_per_request_and_hidden_to_nextn(self):
        from sgl_npu_mega.models.glm52.sglang_bridge import NextNBridge
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        runner, batch = self._runner(), self._batch(batch_size=2)
        step = NS(
            info=object(), ids=batch.input_ids, positions=batch.positions,
            hidden=batch.spec_info.hidden_states,
        )
        bridge = create_autospec(NextNBridge, instance=True)
        bridge.suffix.return_value = step, ()
        binding = Binding("nextn", "native", 7, bridge)
        binding.runtime = Mock()
        runner.npu_binding = binding
        output_hidden = torch.ones_like(step.hidden)
        binding.runtime.forward_mtp_phase.return_value = NS(hidden_states=output_hidden)
        logits = LogitsProcessorOutput(
            next_token_logits=torch.ones(2, 3), hidden_states=output_hidden
        )
        runner.model.logits_processor.return_value = logits

        original = Mock()
        with patch.object(binding, "hit") as hit:
            result = draft_step._around_model_forward(original, runner, batch)

        original.assert_not_called()
        hit.assert_called_once_with("replay_draft_decode_step")
        self.assertIs(result.logits_output, logits)
        slots = bridge.suffix.call_args.args[-1]
        self.assertEqual(slots.shape, (1, 2))
        self.assertEqual(slots.tolist(), [[32, 33]])
        self.assertEqual(slots.data_ptr(), batch.out_cache_loc.data_ptr())
        bridge.suffix.assert_called_once_with(
            batch, step.ids, step.positions, step.hidden, slots
        )
        binding.runtime.forward_mtp_phase.assert_called_once_with(
            "mtp_decode", step.info, step.ids, step.positions, step.hidden
        )
        runner.model.logits_processor.assert_called_once_with(
            step.ids, output_hidden, runner.model.lm_head, batch, None
        )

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
                runner=Mock(), batch=Mock(), forward_batch=Mock(), can_run_graph=True
            )
        )


if __name__ == "__main__":
    unittest.main()
