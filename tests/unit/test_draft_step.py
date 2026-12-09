import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)

from sgl_npu_mega.integration import draft_step
from sgl_npu_mega.integration.binding import Binding, open_role
from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime
from sgl_npu_mega.integration.policy import (
    ModelConstraints,
    draft_mode,
    mk_draft_enabled,
    stepwise_mk_draft,
)
from sgl_npu_mega.integration.supported_models import GLM52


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
        constraints=GLM52,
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

    def test_both_draft_modes_get_the_plugin_graph_backend(self):
        draft_runner = object.__new__(EAGLEDraftCudaGraphRunner)
        target_runner = object()
        with patch(
            "sgl_npu_mega.integration.graph_backend.MegaGraphBackend"
        ) as backend:
            for mode in ("native", "decode_loop"):
                with self.subTest(mode=mode):
                    binding = Binding("nextn", mode, 7, Mock(), constraints=GLM52)
                    self.assertIs(
                        binding.graph_backend(draft_runner, False), backend.return_value
                    )
                    backend.assert_called_once_with(draft_runner, binding)
                    backend.reset_mock()
            binding = Binding("target", "native", 7, Mock(), constraints=GLM52)
            # Only the runner class a role expects gets a backend.
            self.assertIsNone(binding.graph_backend(target_runner, False))
            self.assertIsNone(
                Binding("nextn", "native", 7, Mock(), constraints=GLM52).graph_backend(target_runner, False)
            )
            self.assertIsNone(
                Binding("nextn", "native", 7, Mock(), constraints=GLM52).graph_backend(
                    draft_runner, enable_memory_saver=True
                )
            )
            backend.assert_not_called()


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

    def _graph_runner(self, backend=None, capture_bs=(1, 2, 4)):
        runner = object.__new__(EAGLEDraftCudaGraphRunner)
        runner.capture_bs = list(capture_bs)
        runner._sampling_variant = lambda batch: None
        runner._resolve_attention_variant = lambda batch, bs: "dense"
        runner.backend = backend
        return runner

    def _runtime(self, binding, *, backend, model_runner=None):
        model_runner = model_runner or self._runner()
        graph_runner = self._graph_runner(backend)
        worker = NS(draft_runner=model_runner, cuda_graph_runner=graph_runner)
        return NpuEagleDraftRuntime(worker, binding), model_runner, graph_runner

    def _round_batch(self, binding, size=1):
        batch = self._batch(
            size, input_ids=None, out_cache_loc=torch.arange(size * binding.steps)
        )
        batch.spec_info.topk_index = torch.arange(size).view(size, 1)
        return batch

    def test_round_admission_uses_the_round_seed(self):
        binding = Binding("nextn", "native", 7, Mock(), constraints=GLM52)
        runner = self._runner()
        batch = self._batch(input_ids=None, out_cache_loc=torch.arange(binding.steps))
        batch.spec_info.topk_index = torch.tensor([[42]])
        self.assertTrue(draft_step.eligible(binding, runner, batch, whole_round=True))

        for size in (2, 3, 4):
            with self.subTest(batch_size=size):
                batch = self._batch(
                    batch_size=size,
                    input_ids=None,
                    out_cache_loc=torch.arange(size * binding.steps),
                )
                batch.spec_info.topk_index = torch.arange(size).view(size, 1)
                self.assertTrue(
                    draft_step.eligible(binding, runner, batch, whole_round=True)
                )

        # A round with only one write slot per request stays on the native path.
        batch.out_cache_loc = torch.arange(batch.batch_size)
        self.assertFalse(draft_step.eligible(binding, runner, batch, whole_round=True))

    def test_eligible_step_does_not_require_greedy(self):
        binding = Binding("nextn", "native", 7, Mock(), constraints=GLM52)
        batch = self._batch()
        # No sampling_info at all: the unfused mode keeps SGLang's full sampler.
        self.assertTrue(draft_step.eligible(binding, self._runner(), batch))

    def test_ineligible_shapes_fall_back(self):
        binding = Binding("nextn", "native", 7, Mock(), constraints=GLM52)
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
                    draft_step.eligible(binding, runner, self._batch(**overrides))
                )

    def test_step_and_round_use_the_fused_decode_window_limit(self):
        binding = Binding(
            "nextn",
            "native",
            7,
            Mock(),
            constraints=ModelConstraints(
                page_size=128, kv_cache_dtype="fp8_e4m3", tp_size=8, max_window=128
            ),
        )
        runner = self._runner()
        batch = self._batch(batch_size=2, seq_lens_cpu=[8, 122])
        self.assertTrue(draft_step.eligible(binding, runner, batch))
        batch.seq_lens_cpu[1] = 123
        self.assertFalse(draft_step.eligible(binding, runner, batch))

        batch.spec_info.topk_index = batch.input_ids.view(2, 1)
        batch.out_cache_loc = torch.arange(2 * binding.steps)
        self.assertFalse(draft_step.eligible(binding, runner, batch, whole_round=True))
        batch.seq_lens_cpu[1] = 122
        self.assertTrue(draft_step.eligible(binding, runner, batch, whole_round=True))

    def test_fused_binding_is_left_to_the_suffix_graph(self):
        binding = Binding("nextn", "decode_loop", 7, Mock(), constraints=GLM52)
        self.assertFalse(draft_step.eligible(binding, self._runner(), self._batch()))

    def test_never_taken_over_inside_a_device_graph_capture(self):
        binding = Binding("nextn", "native", 7, Mock(), constraints=GLM52)
        with patch.object(
            torch.npu, "is_current_stream_capturing", return_value=True
        ):
            self.assertFalse(
                draft_step.eligible(binding, self._runner(), self._batch())
            )
        with patch.object(
            torch.npu, "is_current_stream_capturing", return_value=False
        ):
            self.assertTrue(draft_step.eligible(binding, self._runner(), self._batch()))

    def test_target_runner_is_never_taken_over(self):
        binding = Binding("target", "native", 7, Mock(), constraints=GLM52)
        self.assertFalse(draft_step.eligible(binding, self._runner(), self._batch()))

    def test_recorded_step_needs_an_exact_captured_shape(self):
        runner = self._graph_runner()
        unit = object()
        backend = NS(get_draft_step_graph=Mock(return_value=unit))
        for size, expected in ((1, unit), (2, unit), (3, None), (4, unit), (5, None)):
            with self.subTest(batch_size=size):
                self.assertIs(
                    draft_step.recorded_step(runner, backend, self._batch(size)),
                    expected,
                )
        # The key is the one the host's execute() would replay.
        backend.get_draft_step_graph.assert_called_with(
            EAGLEDraftCudaGraphRunner._make_graph_key(
                runner, 4, variant_label=None, attention_variant="dense"
            )
        )
        # No plugin backend (host graph, or memory saver) means no step session.
        self.assertIsNone(
            draft_step.recorded_step(runner, NS(), self._batch(1))
        )
        self.assertIsNone(draft_step.recorded_step(None, backend, self._batch(1)))

    def test_round_slot_defers_to_the_host_without_a_session(self):
        binding = Binding("nextn", "native", 7, Mock(), constraints=GLM52)
        backend = NS(get_draft_step_graph=Mock(return_value=None))
        runtime, _, graph_runner = self._runtime(binding, backend=backend)
        batch = self._round_batch(binding)
        self.assertFalse(runtime.owns_draft_round(runner=graph_runner, forward_batch=batch))

        backend.get_draft_step_graph.return_value = object()
        self.assertTrue(runtime.owns_draft_round(runner=graph_runner, forward_batch=batch))

    def test_round_slot_votes_before_it_looks_a_session_up(self):
        # "always" exercises the vote path; the default replicated mode skips
        # the collective and never defers on all_admit.
        with patch.dict(os.environ, {"SGLANG_NPU_MK_TP_VOTE": "always"}):
            binding = Binding("nextn", "native", 7, Mock(), constraints=GLM52)
        backend = NS(get_draft_step_graph=Mock(return_value=object()))
        runtime, _, graph_runner = self._runtime(binding, backend=backend)
        batch = self._round_batch(binding)
        with patch(
            "sgl_npu_mega.integration.binding.all_admit", return_value=False
        ) as vote:
            self.assertFalse(
                runtime.owns_draft_round(runner=graph_runner, forward_batch=batch)
            )
            vote.assert_called_once_with(True)
        backend.get_draft_step_graph.assert_not_called()

    def test_fused_mode_never_owns_the_round_or_a_step(self):
        binding = Binding("nextn", "decode_loop", 7, Mock(), constraints=GLM52)
        backend = NS(get_draft_step_graph=Mock(return_value=object()))
        runtime, model_runner, graph_runner = self._runtime(binding, backend=backend)
        self.assertFalse(
            runtime.owns_draft_round(runner=graph_runner, forward_batch=self._batch())
        )
        stock = Mock(return_value="stock")
        self.assertEqual(
            runtime.run_draft_step(
                runner=model_runner, forward_batch=self._batch(), stock=stock
            ),
            "stock",
        )
        stock.assert_called_once()
        backend.get_draft_step_graph.assert_not_called()

    def test_step_slot_runs_one_recorded_step_or_defers(self):
        binding = Binding("nextn", "native", 7, Mock(), constraints=GLM52)
        backend = NS(get_draft_step_graph=Mock(return_value=None))
        runtime, model_runner, _ = self._runtime(binding, backend=backend)
        stock = Mock(return_value="stock")
        self.assertEqual(
            runtime.run_draft_step(
                runner=model_runner, forward_batch=self._batch(), stock=stock
            ),
            "stock",
        )
        stock.assert_called_once()

        backend.get_draft_step_graph.return_value = object()
        with patch.object(draft_step, "run_step", return_value="mk") as step:
            self.assertEqual(
                runtime.run_draft_step(
                    runner=model_runner, forward_batch=self._batch(), stock=stock
                ),
                "mk",
            )
            step.assert_called_once()
        stock.assert_called_once()

    def test_step_slot_declines_without_a_plugin_backend(self):
        binding = Binding("nextn", "native", 7, Mock(), constraints=GLM52)
        runtime, model_runner, _ = self._runtime(binding, backend=NS())
        stock = Mock(return_value="stock")
        self.assertEqual(
            runtime.run_draft_step(
                runner=model_runner, forward_batch=self._batch(), stock=stock
            ),
            "stock",
        )
        stock.assert_called_once()

    def test_run_step_hands_the_replayed_hidden_to_the_host_logits(self):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        runner, batch = self._runner(), self._batch(batch_size=2)
        hidden = torch.ones(2, 8)
        backend = NS(execute_draft_step=Mock(return_value=hidden))
        logits = LogitsProcessorOutput(
            next_token_logits=torch.ones(2, 3), hidden_states=hidden
        )
        runner.model.logits_processor.return_value = logits

        result = draft_step.run_step(runner, batch, backend, object())

        self.assertIs(result, logits)
        backend.execute_draft_step.assert_called_once()
        self.assertIs(backend.execute_draft_step.call_args.args[1], batch)
        runner.model.logits_processor.assert_called_once_with(
            batch.input_ids, hidden, runner.model.lm_head, batch, None
        )

    def test_draft_graph_replay_declines_in_stepwise_mode(self):
        runtime = NpuEagleDraftRuntime(Mock(), Binding("nextn", "native", 7, Mock(), constraints=GLM52))
        self.assertIsNone(
            runtime.replay_draft_graph(
                runner=Mock(), batch=Mock(), forward_batch=Mock(), can_run_graph=True
            )
        )


if __name__ == "__main__":
    unittest.main()
