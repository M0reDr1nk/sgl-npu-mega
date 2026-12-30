import os
import unittest
from dataclasses import replace
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import sglang  # noqa: F401
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires sglang, bladert, torch_npu: {exc}") from exc

from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)

from sgl_npu_mega.integration import draft
from sgl_npu_mega.integration.binding import Binding, open_role
from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime
from sgl_npu_mega.integration.policy import draft_mode, mk_draft_enabled
from sgl_npu_mega.integration.supported_models import GLM52
from sgl_npu_mega.models.glm52.sglang_bridge import NextNBridge

from tests.unit._fixtures import make_server_cfg


def _clear_caches():
    draft_mode.cache_clear()
    mk_draft_enabled.cache_clear()


def _cfg():
    """The speculative GLM-5.2 configuration ``open_role`` binds a draft for."""
    return make_server_cfg(
        cuda_graph_config=None,
        speculative_algorithm="NEXTN",
        speculative_eagle_topk=1,
        speculative_num_steps=7,
        speculative_num_draft_tokens=8,
    )


def _open_role(role, cfg):
    return open_role(
        NS(physical_slots=True, model=Mock(), token_to_kv_pool=Mock()),
        cfg,
        role,
        accept=lambda model, pool, *, draft: ([], Mock()),
        build_runtime=Mock(),
        constraints=GLM52,
    )


class DraftSwitchTests(unittest.TestCase):
    def setUp(self):
        _clear_caches()
        self.addCleanup(_clear_caches)

    def test_only_non_speculative_target_ignores_invalid_draft_settings(self):
        cfg = _cfg()
        cfg.speculative_algorithm = None
        cfg.speculative_eagle_topk = None
        cfg.speculative_num_steps = None
        cfg.speculative_num_draft_tokens = None
        for name in (
            "SGLANG_NPU_FUSE_DRAFT_DECODE",
            "MK_FUSED_DRAFT",
            "SGLANG_ASCEND_DRAFT_MODE",
        ):
            with self.subTest(name=name), patch.dict(os.environ, {name: "bad"}, clear=True):
                _clear_caches()
                binding = _open_role("target", cfg)
                self.assertEqual(binding.draft_mode, "none")
                for role in ("target", "nextn"):
                    with self.assertRaisesRegex(ValueError, name):
                        _open_role(role, _cfg())

    def test_switches_are_independent(self):
        for env, mk, mode in (
            ({}, True, "fused"),
            ({"SGLANG_NPU_FUSE_DRAFT_DECODE": "1"}, True, "fused"),
            ({"SGLANG_NPU_MK_DRAFT_DECODE": "1"}, True, "fused"),
            (
                {"SGLANG_NPU_MK_DRAFT_DECODE": "1", "SGLANG_NPU_FUSE_DRAFT_DECODE": "0"},
                True,
                "stepwise",
            ),
            (
                {"SGLANG_NPU_MK_DRAFT_DECODE": "1", "SGLANG_NPU_FUSE_DRAFT_DECODE": "1"},
                True,
                "fused",
            ),
            (
                {"SGLANG_NPU_MK_DRAFT_DECODE": "0", "SGLANG_NPU_FUSE_DRAFT_DECODE": "0"},
                False,
                "stepwise",
            ),
            ({"SGLANG_NPU_FUSE_DRAFT_DECODE": "false"}, True, "stepwise"),
            (
                {"SGLANG_NPU_MK_DRAFT_DECODE": "n", "SGLANG_NPU_FUSE_DRAFT_DECODE": "off"},
                False,
                "stepwise",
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

    def test_nextn_binds_fused_by_default_and_declines_when_mk_draft_is_off(self):
        with patch.dict(os.environ, {}, clear=True):
            _clear_caches()
            binding = _open_role("nextn", _cfg())
            self.assertIsInstance(binding, Binding)
            self.assertEqual(binding.role, "nextn")
            self.assertEqual(binding.draft_mode, "fused")
        with patch.dict(
            os.environ,
            {"SGLANG_NPU_MK_DRAFT_DECODE": "1", "SGLANG_NPU_FUSE_DRAFT_DECODE": "0"},
            clear=True,
        ):
            _clear_caches()
            stepwise = _open_role("nextn", _cfg())
            self.assertIsInstance(stepwise, Binding)
            self.assertEqual(stepwise.draft_mode, "stepwise")
        with patch.dict(
            os.environ,
            {"SGLANG_NPU_MK_DRAFT_DECODE": "0", "SGLANG_NPU_FUSE_DRAFT_DECODE": "0"},
            clear=True,
        ):
            _clear_caches()
            declined = _open_role("nextn", _cfg())
            self.assertTrue(declined.expected)
            self.assertIn("MK does not run the draft model", declined.reason)

    def test_both_draft_modes_get_the_plugin_graph_backend(self):
        draft_runner = object.__new__(EAGLEDraftCudaGraphRunner)
        draft_runner.eagle_worker = NS(
            draft_runner=NS(forward=Mock()), draft_forward=Mock(), draft_runtime=None
        )
        target_runner = object()
        with patch(
            "sgl_npu_mega.integration.graph_backend.MegaGraphBackend"
        ) as backend:
            for mode in ("stepwise", "fused"):
                with self.subTest(mode=mode):
                    binding = Binding("nextn", mode, 7, Mock(), constraints=GLM52)
                    self.assertIs(
                        binding.graph_backend(draft_runner, False), backend.return_value
                    )
                    self.assertIs(draft_runner.eagle_worker.draft_runtime.npu_binding, binding)
                    backend.assert_called_once_with(draft_runner, binding)
                    backend.reset_mock()
            binding = Binding("target", "stepwise", 7, Mock(), constraints=GLM52)
            # Only the runner class a role expects gets a backend.
            self.assertIsNone(binding.graph_backend(target_runner, False))
            self.assertIsNone(
                Binding("nextn", "stepwise", 7, Mock(), constraints=GLM52).graph_backend(target_runner, False)
            )
            self.assertIsNone(
                Binding("nextn", "stepwise", 7, Mock(), constraints=GLM52).graph_backend(
                    draft_runner, enable_memory_saver=True
                )
            )
            backend.assert_not_called()


class StepwiseDispatchTests(unittest.TestCase):
    def _binding(self, steps=7, *, constraints=GLM52, pd_decode=False):
        bridge = NextNBridge(NS(config=NS(hidden_size=8)))
        return Binding(
            "nextn", "stepwise", steps, bridge, pd_decode=pd_decode, constraints=constraints
        )

    def test_layout_and_short_context_checks_are_independent(self):
        bridge = self._binding().bridge
        bridge.short_verify = True
        bridge.index_topk = 128
        batch = self._round_batch(self._binding())
        batch.positions = batch.positions.reshape(1, 1)
        batch.out_cache_loc = batch.out_cache_loc.reshape(7, 1)
        self.assertTrue(bridge.supports_batch_layout(
            batch, "draft_decode_step", steps=7, capture=True
        ))
        self.assertFalse(bridge.supports_batch_layout(batch, "draft_decode_step", steps=7))
        self.assertTrue(bridge.supports_batch_layout(batch, "draft_decode", steps=7))
        self.assertTrue(bridge.can_use_short_context(
            batch, "draft_decode", steps=7, seq_lens=[122]
        ))
        self.assertFalse(bridge.can_use_short_context(
            batch, "draft_decode", steps=7, seq_lens=[123]
        ))
        self.assertTrue(bridge.can_use_short_context(
            batch, "draft_decode", steps=7, capture=True
        ))
        self.assertFalse(bridge.can_use_short_context(
            batch, "draft_decode_step", steps=7, capture=True
        ))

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
        model = NS(
            config=NS(hidden_size=8), logits_processor=Mock(), lm_head=Mock(),
            forward=Mock(return_value="stock"),
        )
        return NS(
            model=model, forward=Mock(return_value=NS(logits_output="stock")),
            canary_manager=None,
        )

    def _graph_runner(self, backend=None, capture_bs=(1, 2, 4)):
        runner = object.__new__(EAGLEDraftCudaGraphRunner)
        runner.capture_bs = list(capture_bs)
        runner._sampling_variant = lambda batch: None
        runner._resolve_attention_variant = lambda batch, bs: "dense"
        runner.backend = backend
        runner.can_run_graph = Mock(return_value=True)
        runner.draft_attn_backend = NS(init_forward_metadata=Mock())
        return runner

    def _runtime(self, binding, *, backend):
        model_runner = self._runner()
        graph_runner = self._graph_runner(backend)

        def stock_loop(forward_batch, *, greedy):
            return [
                model_runner.forward(forward_batch).logits_output
                for _ in range(binding.steps - 1)
            ]

        worker = NS(
            draft=lambda batch: graph_runner.can_run_graph(batch.forward_batch),
            draft_runner=model_runner,
            draft_forward=stock_loop,
        )
        NpuEagleDraftRuntime(worker, binding).bind_draft_graphs(graph_runner)
        return worker, model_runner, graph_runner

    def _round_batch(self, binding, size=1):
        # Round admission (can_run_graph inside prepare_for_draft) sees the
        # full-round (size * steps,) slot buffer; draft_forward later slices
        # out_cache_loc[i] to (size,) before each per-step replay.
        batch = self._batch(
            size, input_ids=None, out_cache_loc=torch.arange(size * binding.steps)
        )
        batch.spec_info.topk_index = torch.arange(size).view(size, 1)
        return batch

    def test_round_admission_uses_the_round_seed(self):
        binding = self._binding()
        for size in (1, 2, 3, 4):
            with self.subTest(batch_size=size):
                batch = self._round_batch(binding, size)
                self.assertTrue(draft._can_run_stepwise_draft(binding, batch))

        # A round with only one write slot per request stays on the native path.
        batch.out_cache_loc = torch.arange(batch.batch_size)
        self.assertFalse(draft._can_run_stepwise_draft(binding, batch))

    def test_eligible_round_does_not_require_greedy(self):
        binding = self._binding()
        batch = self._round_batch(binding)
        # No sampling_info at all: the unfused mode keeps SGLang's full sampler.
        self.assertTrue(draft._can_run_stepwise_draft(binding, batch))

    def test_ineligible_shapes_fall_back(self):
        binding = self._binding()
        for overrides in (
            {"batch_size": 0},
            {"out_cache_loc": None},
            {"positions": torch.zeros(2, dtype=torch.int64)},
        ):
            with self.subTest(overrides=list(overrides)):
                batch = self._round_batch(binding)
                vars(batch).update(overrides)
                self.assertFalse(draft._can_run_stepwise_draft(binding, batch))
        batch = self._round_batch(binding)
        batch.spec_info.topk_index = torch.zeros(1, 2, dtype=torch.int32)
        self.assertFalse(draft._can_run_stepwise_draft(binding, batch))
        batch = self._round_batch(binding)
        for hidden in (None, torch.zeros(1, 8, dtype=torch.float16)):
            batch.spec_info.hidden_states = hidden
            self.assertFalse(draft._can_run_stepwise_draft(binding, batch))

    def test_round_uses_the_fused_decode_window_limit(self):
        binding = self._binding(constraints=replace(GLM52, max_window=128))
        batch = self._round_batch(binding, size=2)
        batch.seq_lens_cpu = [8, 122]
        self.assertTrue(draft._can_run_stepwise_draft(binding, batch))
        batch.seq_lens_cpu[1] = 123
        self.assertFalse(draft._can_run_stepwise_draft(binding, batch))

    def test_never_taken_over_inside_a_device_graph_capture(self):
        binding = self._binding()
        batch = self._round_batch(binding)
        npu = NS(is_current_stream_capturing=Mock(return_value=True))
        with patch.object(torch, "npu", npu, create=True):
            self.assertFalse(draft._can_run_stepwise_draft(binding, batch))
            npu.is_current_stream_capturing.return_value = False
            self.assertTrue(draft._can_run_stepwise_draft(binding, batch))

    def test_forward_dispatch_rebinds_without_overwriting_a_new_owner(self):
        model_runner = self._runner()
        original = model_runner.forward
        loop = Mock()
        worker = NS(draft_runner=model_runner, draft_forward=loop)
        runtime = NpuEagleDraftRuntime(worker, self._binding())
        runtime.release_forward_dispatch()
        self.assertIs(worker.draft_forward, loop)
        self.assertIs(model_runner.forward, original)
        runtime.bind_draft_graphs(self._graph_runner())
        self.assertIsNot(worker.draft_forward, loop)
        self.assertIsNot(model_runner.forward, original)
        replacement = model_runner.forward = Mock()
        runtime.release_forward_dispatch()
        runtime.release_forward_dispatch()
        self.assertIs(worker.draft_forward, loop)
        self.assertIs(model_runner.forward, replacement)

    def test_recorded_step_pads_within_capture_buckets_and_rejects_oversize(self):
        binding = self._binding()
        backend = NS(get_draft_step_graph=Mock(return_value=object()))
        _, _, runner = self._runtime(binding, backend=backend)
        for size, native_graph in ((1, False), (2, False), (3, False), (4, False), (5, True)):
            with self.subTest(batch_size=size):
                self.assertEqual(
                    runner.can_run_graph(self._round_batch(binding, size)),
                    native_graph,
                )
        # The key is the one the host's execute() would replay (3 pads to 4).
        backend.get_draft_step_graph.assert_called_with(
            EAGLEDraftCudaGraphRunner._make_graph_key(
                runner, 4, variant_label=None, attention_variant="dense"
            )
        )
        self.assertEqual(backend.get_draft_step_graph.call_count, 4)

        # With padding disabled, uncaptured batch size 3 stays on the native path.
        runner.disable_padding = True
        backend.get_draft_step_graph.reset_mock()
        self.assertTrue(runner.can_run_graph(self._round_batch(binding, 3)))
        backend.get_draft_step_graph.assert_not_called()

    def test_native_metadata_runs_on_fallback_and_with_canary(self):
        binding = self._binding()
        backend = NS(get_draft_step_graph=Mock(return_value=object()))
        _, model_runner, runner = self._runtime(binding, backend=backend)
        init = runner.draft_attn_backend.init_forward_metadata
        native = init.__wrapped__

        batch = self._round_batch(binding)
        self.assertFalse(runner.can_run_graph(batch))
        init(batch)
        native.assert_not_called()

        model_runner.canary_manager = object()
        init(batch)
        native.assert_called_once_with(batch)

        native.reset_mock()
        backend.get_draft_step_graph.return_value = None
        self.assertTrue(runner.can_run_graph(batch))
        init(batch)
        native.assert_called_once_with(batch)

    def test_round_checks_and_selects_a_session_once_for_all_steps(self):
        binding = self._binding()
        binding.vote_mode = "always"
        unit = object()
        backend = NS(npu_binding=binding, get_draft_step_graph=Mock(return_value=unit))
        worker, model_runner, graph_runner = self._runtime(binding, backend=backend)
        batch = self._round_batch(binding, size=2)
        with (
            patch.object(draft, "_can_run_stepwise_draft", wraps=draft._can_run_stepwise_draft) as eligible,
            patch.object(draft, "all_admit", return_value=True) as vote,
            patch.object(draft, "_run_step", return_value="mk") as step,
        ):
            self.assertFalse(graph_runner.can_run_graph(batch))
            self.assertEqual(
                worker.draft_forward(batch, greedy=True), ["mk"] * (binding.steps - 1)
            )
            step.assert_called_with(model_runner, batch, backend=backend, unit=unit)
            self.assertEqual(step.call_count, binding.steps - 1)
            self.assertEqual(model_runner.forward(batch).logits_output, "stock")
            self.assertEqual(
                worker.draft_forward(batch, greedy=True), ["stock"] * (binding.steps - 1)
            )
            eligible.assert_called_once_with(binding, batch)
            vote.assert_called_once_with(True)
            backend.get_draft_step_graph.assert_called_once()

    def test_preparation_error_raises_or_declines_by_vote_mode(self):
        for mode in ("replicated", "always"):
            with self.subTest(mode=mode):
                binding = self._binding()
                binding.vote_mode = mode
                backend = NS(
                    npu_binding=binding,
                    get_draft_step_graph=Mock(side_effect=RuntimeError("lookup failed")),
                )
                _, _, graph_runner = self._runtime(binding, backend=backend)
                batch = self._round_batch(binding)
                with patch.object(draft, "all_admit", side_effect=bool) as vote:
                    if mode == "replicated":
                        with self.assertRaisesRegex(RuntimeError, "lookup failed"):
                            graph_runner.can_run_graph(batch)
                        vote.assert_not_called()
                    else:
                        with self.assertLogs(draft.logger, "WARNING"):
                            self.assertTrue(graph_runner.can_run_graph(batch))
                        vote.assert_called_once_with(False)
                self.assertFalse(hasattr(batch, "_npu_mk_draft_step"))

    def test_round_votes_on_session_readiness_and_honors_peer_decline(self):
        binding = self._binding()
        binding.vote_mode = "always"
        batch = self._round_batch(binding)
        for unit in (None, object()):
            with self.subTest(has_session=unit is not None):
                backend = NS(
                    npu_binding=binding, get_draft_step_graph=Mock(return_value=unit)
                )
                worker, _, graph_runner = self._runtime(binding, backend=backend)
                with patch.object(draft, "all_admit", return_value=False) as vote:
                    self.assertTrue(graph_runner.can_run_graph(batch))
                    self.assertEqual(
                        worker.draft_forward(batch, greedy=False),
                        ["stock"] * (binding.steps - 1),
                    )
                backend.get_draft_step_graph.assert_called_once()
                vote.assert_called_once_with(unit is not None)

    def test_pd_round_votes_on_draft_kv_generation(self):
        binding = self._binding(pd_decode=True)
        for generation, admitted, native_graph in (
            (None, False, True),
            (1, False, False),
            (2, False, True),  # A peer rejected the round.
            (2, True, True),
        ):
            with self.subTest(
                generation=generation, admitted=admitted, native_graph=native_graph
            ):
                backend = NS(get_draft_step_graph=Mock(return_value=object()))
                worker, _, runner = self._runtime(binding, backend=backend)
                stock_can_run = runner.can_run_graph.__wrapped__
                stock_can_run.return_value = native_graph
                forward_batch = self._round_batch(binding, size=2)
                reqs = [
                    NS(retraction_count=0, npu_draft_kv_generation=0),
                    NS(retraction_count=2),
                ]
                if generation is not None:
                    reqs[1].npu_draft_kv_generation = generation

                with patch.object(draft, "all_admit", return_value=admitted) as vote:
                    can_run = worker.draft(NS(reqs=reqs, forward_batch=forward_batch))
                vote.assert_called_once_with(generation == 2)
                self.assertEqual(backend.get_draft_step_graph.call_count, int(generation == 2))
                self.assertEqual(can_run, not admitted and native_graph)
                self.assertEqual(hasattr(forward_batch, "_npu_mk_draft_step"), admitted)
                self.assertEqual(stock_can_run.call_count, int(not admitted))

                if admitted:
                    with patch.object(draft, "all_admit", side_effect=bool) as vote:
                        self.assertTrue(runner.can_run_graph(forward_batch))
                    vote.assert_called_once_with(False)
                    self.assertFalse(hasattr(forward_batch, "_npu_mk_draft_step"))

    def test_pd_dispatch_clears_requests_after_an_exception(self):
        binding = self._binding(pd_decode=True)
        backend = NS(get_draft_step_graph=Mock(return_value=object()))
        worker, _, runner = self._runtime(binding, backend=backend)
        batch = self._round_batch(binding)
        request = NS(retraction_count=1, npu_draft_kv_generation=1)
        with patch.object(draft, "all_admit", side_effect=RuntimeError("vote failed")):
            with self.assertRaisesRegex(RuntimeError, "vote failed"):
                worker.draft(NS(reqs=[request], forward_batch=batch))
        with patch.object(draft, "all_admit", side_effect=bool) as vote:
            self.assertTrue(runner.can_run_graph(batch))
            vote.assert_called_once_with(False)
        self.assertFalse(hasattr(batch, "_npu_mk_draft_step"))

    def test_stock_worker_samples_each_step_from_mk_logits(self):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.speculative import eagle_worker_v2 as host

        binding = self._binding(steps=3)
        backend = NS(get_draft_step_graph=Mock(return_value=object()))
        runner = self._graph_runner(backend)
        batch = self._round_batch(binding, size=2)
        batch.draft_step_fold = None
        batch.mm_input_embeds = None
        batch.return_logprob = False
        batch.sampling_info = NS(facts=NS(all_greedy=True))
        batch.moe_num_token_non_padded = None
        batch.moe_dp_real_rows = None
        batch.mark_forward_metadata_ready = Mock()
        batch.spec_info.topk_p = torch.ones(2, 1)
        model_runner = self._runner()
        model_runner.model_config = NS(model_is_mrope=False)
        model_runner.canary_manager = None
        stock_forward = model_runner.forward
        worker = NS(
            cuda_graph_runner=runner, draft_runner=model_runner, hot_token_id=None,
            req_to_token_pool=None, target_worker=NS(model_runner=NS(runner_ids=None)),
            topk=1, speculative_num_steps=3, speculative_num_draft_tokens=4,
            tree_mask_mode=None, device="cpu", seed_dsa_topk_from_draft_extend=False,
            index_share_for_mtp_iteration=False,
            draft_attn_backend=NS(attn_backends=[Mock(), Mock()], init_forward_metadata=Mock()),
            _topk1_parents_prealloc=torch.zeros(2, 2),
            _topk1_score_indices_prealloc=torch.arange(3).repeat(2, 1),
        )
        worker.draft_forward = partial(host.EagleDraftWorker.draft_forward, worker)
        worker._build_verify_draft_probs = partial(
            host.EagleDraftWorker._build_verify_draft_probs, worker
        )
        worker.draft_runtime = NpuEagleDraftRuntime(worker, binding)
        runner.draft_attn_backend = worker.draft_attn_backend
        native_init = worker.draft_attn_backend.init_forward_metadata
        worker.draft_runtime.bind_draft_graphs(runner)

        def step(_, forward_batch, **kwargs):
            return LogitsProcessorOutput(
                next_token_logits=torch.nn.functional.one_hot(
                    forward_batch.input_ids + 1, 8
                ).float(),
                hidden_states=forward_batch.spec_info.hidden_states,
            )

        with (
            patch.object(
                host, "get_spec",
                return_value=NS(speculative_use_rejection_sampling=False),
            ),
            patch.object(
                host, "prepare_for_draft",
                side_effect=lambda *args, **kwargs: (batch, runner.can_run_graph(batch), None),
            ),
            patch.object(
                host, "build_eagle_verify_input", side_effect=lambda *args, **kwargs: args[4]
            ),
            patch.object(draft, "_run_step", side_effect=step) as replay,
        ):
            result = host.EagleDraftWorker.draft(worker, NS(spec_info=batch.spec_info))
        self.assertEqual(result.tolist(), [[0, 1, 2], [1, 2, 3]])
        backend.get_draft_step_graph.assert_called_once()
        self.assertEqual(replay.call_count, 2)
        native_init.assert_not_called()
        stock_forward.assert_not_called()

    def test_step_failure_propagates_and_clears_the_forward_dispatch(self):
        binding = self._binding()
        backend = NS(get_draft_step_graph=Mock(return_value=object()))
        worker, model_runner, runner = self._runtime(binding, backend=backend)
        batch = self._round_batch(binding)
        with patch.object(draft, "_run_step", side_effect=RuntimeError("MK failed")):
            self.assertFalse(runner.can_run_graph(batch))
            with self.assertRaisesRegex(RuntimeError, "MK failed"):
                worker.draft_forward(batch, greedy=True)
            self.assertEqual(model_runner.forward(batch).logits_output, "stock")

    def test_run_step_hands_the_replayed_hidden_to_the_host_logits(self):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        runner, batch = self._runner(), self._batch(batch_size=2)
        hidden = torch.ones(2, 8)
        backend = NS(execute_draft_step=Mock(return_value=hidden))
        logits = LogitsProcessorOutput(
            next_token_logits=torch.ones(2, 3), hidden_states=hidden
        )
        runner.model.logits_processor.return_value = logits

        result = draft._run_step(runner, batch, backend, object())

        self.assertIs(result, logits)
        backend.execute_draft_step.assert_called_once()
        self.assertIs(backend.execute_draft_step.call_args.args[1], batch)
        runner.model.logits_processor.assert_called_once_with(
            batch.input_ids, hidden, runner.model.lm_head, batch, None
        )

if __name__ == "__main__":
    unittest.main()
