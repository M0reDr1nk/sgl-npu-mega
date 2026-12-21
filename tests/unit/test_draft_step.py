"""Draft mode switches, stepwise round dispatch, PD voting, and step replay."""

import os
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import sglang  # noqa: F401
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires sglang, bladert, torch_npu: {exc}") from exc

from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner

from tests.unit._fixtures import make_server_cfg
from sgl_npu_mega.integration import draft
from sgl_npu_mega.integration.binding import Binding, open_role
from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime
from sgl_npu_mega.integration.policy import draft_mode, mk_draft_enabled
from sgl_npu_mega.integration.supported_models import GLM52
from sgl_npu_mega.models.glm52.sglang_bridge import NextNBridge


def _clear_caches():
    draft_mode.cache_clear()
    mk_draft_enabled.cache_clear()


def _cfg(**overrides):
    return make_server_cfg(
        cuda_graph_config=None, speculative_algorithm="NEXTN",
        speculative_eagle_topk=1, speculative_num_steps=7, speculative_num_draft_tokens=8,
        **overrides,
    )


def _open_role(role, cfg):
    return open_role(
        NS(physical_slots=True, model=Mock(), token_to_kv_pool=Mock()), cfg, role,
        accept=lambda model, pool, *, draft: ([], Mock()), build_runtime=Mock(), constraints=GLM52,
    )


class DraftSwitchTests(unittest.TestCase):
    def setUp(self):
        _clear_caches()
        self.addCleanup(_clear_caches)

    def test_switches_validation_and_nextn_role_binding(self):
        # Non-speculative target ignores bad draft env; speculative roles reject it.
        nospec = _cfg(speculative_algorithm=None, speculative_eagle_topk=None, speculative_num_steps=None, speculative_num_draft_tokens=None)
        with patch.dict(os.environ, {"SGLANG_NPU_FUSE_DRAFT_DECODE": "bad"}, clear=True):
            _clear_caches()
            self.assertEqual(_open_role("target", nospec).draft_mode, "none")
            for role in ("target", "nextn"):
                with self.assertRaisesRegex(ValueError, "SGLANG_NPU_FUSE_DRAFT_DECODE"):
                    _open_role(role, _cfg())

        for env, mk, mode in (
            ({}, True, "fused"),
            ({"SGLANG_NPU_FUSE_DRAFT_DECODE": "1"}, True, "fused"),
            ({"SGLANG_NPU_MK_DRAFT_DECODE": "1", "SGLANG_NPU_FUSE_DRAFT_DECODE": "0"}, True, "stepwise"),
            ({"SGLANG_NPU_MK_DRAFT_DECODE": "0", "SGLANG_NPU_FUSE_DRAFT_DECODE": "0"}, False, "stepwise"),
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                _clear_caches()
                self.assertEqual((mk_draft_enabled(), draft_mode()), (mk, mode))
                outcome = _open_role("nextn", _cfg())
                if mk:
                    self.assertIsInstance(outcome, Binding)
                    self.assertEqual(outcome.draft_mode, mode)
                else:
                    self.assertTrue(outcome.expected)
                    self.assertIn("MK does not run the draft model", outcome.reason)

        with patch.dict(os.environ, {"SGLANG_NPU_MK_DRAFT_DECODE": "0", "SGLANG_NPU_FUSE_DRAFT_DECODE": "1"}, clear=True):
            _clear_caches()
            with self.assertRaises(ValueError):
                mk_draft_enabled()

    def test_both_draft_modes_bind_plugin_graph_backend_only_for_matching_runner(self):
        draft_runner = object.__new__(EAGLEDraftCudaGraphRunner)
        draft_runner.eagle_worker = NS(draft_runner=NS(forward=Mock()), draft_forward=Mock(), draft_runtime=None)
        with patch("sgl_npu_mega.integration.graph_backend.MegaGraphBackend") as backend:
            for mode in ("stepwise", "fused"):
                b = Binding("nextn", mode, 7, Mock(), constraints=GLM52)
                self.assertIs(b.graph_backend(draft_runner, False), backend.return_value)
                self.assertIs(draft_runner.eagle_worker.draft_runtime.npu_binding, b)
                backend.assert_called_once_with(draft_runner, b)
                backend.reset_mock()
            for role, runner, mem_saver in (("target", object(), False), ("nextn", object(), False), ("nextn", draft_runner, True)):
                self.assertIsNone(Binding(role, "stepwise", 7, Mock(), constraints=GLM52).graph_backend(runner, mem_saver))
            backend.assert_not_called()


class StepwiseDispatchTests(unittest.TestCase):
    def _binding(self, steps=7, *, constraints=GLM52, pd_decode=False):
        return Binding("nextn", "stepwise", steps, NextNBridge(NS(config=NS(hidden_size=8))), pd_decode=pd_decode, constraints=constraints)

    def _batch(self, size=1, **overrides):
        b = NS(
            forward_mode=NS(is_decode=lambda: True, is_idle=lambda: False),
            batch_size=size, input_ids=torch.arange(size, dtype=torch.int32),
            out_cache_loc=torch.arange(32, 32 + size, dtype=torch.int64),
            positions=torch.arange(8, 8 + size, dtype=torch.int64),
            seq_lens_cpu=list(range(8, 8 + size)),
            spec_info=NS(hidden_states=torch.zeros(size, 8, dtype=torch.bfloat16)),
        )
        vars(b).update(overrides)
        return b

    def _round_batch(self, binding, size=1):
        b = self._batch(size, input_ids=None, out_cache_loc=torch.arange(size * binding.steps))
        b.spec_info.topk_index = torch.arange(size).view(size, 1)
        return b

    def _runtime(self, binding, *, backend, capture_bs=(1, 2, 4)):
        model = NS(config=NS(hidden_size=8), logits_processor=Mock(), lm_head=Mock(), forward=Mock(return_value="stock"))
        model_runner = NS(model=model, forward=Mock(return_value=NS(logits_output="stock")), canary_manager=None)
        runner = object.__new__(EAGLEDraftCudaGraphRunner)
        runner.capture_bs, runner.backend = list(capture_bs), backend
        runner._sampling_variant = lambda b: None
        runner._resolve_attention_variant = lambda b, bs: "dense"
        runner.can_run_graph = Mock(return_value=True)
        runner.draft_attn_backend = NS(init_forward_metadata=Mock())
        worker = NS(
            draft=lambda b: runner.can_run_graph(b.forward_batch),
            draft_runner=model_runner,
            draft_forward=lambda fb, *, greedy: [model_runner.forward(fb).logits_output for _ in range(binding.steps - 1)],
        )
        NpuEagleDraftRuntime(worker, binding).bind_draft_graphs(runner)
        return worker, model_runner, runner

    def test_layout_short_context_and_round_admission_guards(self):
        binding = self._binding()
        bridge = binding.bridge
        bridge.short_verify, bridge.index_topk = True, 128
        b = self._round_batch(binding)
        b.positions, b.out_cache_loc = b.positions.reshape(1, 1), b.out_cache_loc.reshape(7, 1)
        self.assertTrue(bridge.supports_batch_layout(b, "draft_decode_step", steps=7, capture=True))
        self.assertFalse(bridge.supports_batch_layout(b, "draft_decode_step", steps=7))
        self.assertTrue(bridge.can_use_short_context(b, "draft_decode", steps=7, seq_lens=[122]))
        self.assertFalse(bridge.can_use_short_context(b, "draft_decode", steps=7, seq_lens=[123]))
        self.assertFalse(bridge.can_use_short_context(b, "draft_decode_step", steps=7, capture=True))

        # Round admission: valid batch sizes, window limit, invalid shapes, and stream capture guard.
        for size in (1, 2, 4):
            self.assertTrue(draft._can_run_stepwise_draft(binding, self._round_batch(binding, size)))
        for bad in (
            {"batch_size": 0}, {"out_cache_loc": None}, {"out_cache_loc": torch.arange(1)},
            {"positions": torch.zeros(2, dtype=torch.int64)},
        ):
            rb = self._round_batch(binding)
            vars(rb).update(bad)
            self.assertFalse(draft._can_run_stepwise_draft(binding, rb))
        rb = self._round_batch(binding)
        rb.spec_info.topk_index = torch.zeros(1, 2, dtype=torch.int32)
        self.assertFalse(draft._can_run_stepwise_draft(binding, rb))
        for hidden in (None, torch.zeros(1, 8, dtype=torch.float16)):
            rb = self._round_batch(binding)
            rb.spec_info.hidden_states = hidden
            self.assertFalse(draft._can_run_stepwise_draft(binding, rb))

        capped = self._binding(constraints=replace(GLM52, max_window=128))
        rb = self._round_batch(capped, size=2)
        rb.seq_lens_cpu = [8, 122]
        self.assertTrue(draft._can_run_stepwise_draft(capped, rb))
        rb.seq_lens_cpu[1] = 123
        self.assertFalse(draft._can_run_stepwise_draft(capped, rb))

        npu = NS(is_current_stream_capturing=Mock(return_value=True))
        with patch.object(torch, "npu", npu, create=True):
            self.assertFalse(draft._can_run_stepwise_draft(binding, self._round_batch(binding)))
            npu.is_current_stream_capturing.return_value = False
            self.assertTrue(draft._can_run_stepwise_draft(binding, self._round_batch(binding)))

    def test_exact_shape_canary_metadata_and_single_round_session_selection(self):
        binding = self._binding()
        binding.vote_mode = "always"
        unit = object()
        backend = NS(npu_binding=binding, get_draft_step_graph=Mock(return_value=unit))
        worker, model_runner, runner = self._runtime(binding, backend=backend)

        # Uncaptured batch sizes (3, 5) stay on native graph; non-MK backend declines cleanly.
        self.assertFalse(NpuEagleDraftRuntime(worker, binding)._prepare_stepwise(NS(capture_bs=[1]), object(), NS(batch_size=1)))
        with patch.object(draft, "all_admit", side_effect=bool):
            for size, native_graph in ((1, False), (2, False), (3, True), (4, False), (5, True)):
                self.assertEqual(runner.can_run_graph(self._round_batch(binding, size)), native_graph)

        # Native metadata runs on canary or missing session, skipped on MK hit.
        init = runner.draft_attn_backend.init_forward_metadata
        native = init.__wrapped__
        batch = self._round_batch(binding)
        with patch.object(draft, "all_admit", return_value=True):
            self.assertFalse(runner.can_run_graph(batch))
            init(batch)
            native.assert_not_called()
            model_runner.canary_manager = object()
            init(batch)
            native.assert_called_once_with(batch)
            model_runner.canary_manager = None

        # Round checks once, runs all steps via MK, then restores stock forward; errors also restore.
        backend.get_draft_step_graph.reset_mock()
        with (
            patch.object(draft, "all_admit", return_value=True) as vote,
            patch.object(draft, "_run_step", return_value="mk") as step,
        ):
            self.assertFalse(runner.can_run_graph(batch))
            self.assertEqual(worker.draft_forward(batch, greedy=True), ["mk"] * (binding.steps - 1))
            self.assertEqual(step.call_count, binding.steps - 1)
            self.assertEqual(model_runner.forward(batch).logits_output, "stock")
            vote.assert_called_once_with(True)
            backend.get_draft_step_graph.assert_called_once()

        with patch.object(draft, "all_admit", return_value=False):
            self.assertTrue(runner.can_run_graph(batch))
            self.assertEqual(worker.draft_forward(batch, greedy=False), ["stock"] * (binding.steps - 1))

        with patch.object(draft, "all_admit", return_value=True), patch.object(draft, "_run_step", side_effect=RuntimeError("MK failed")):
            self.assertFalse(runner.can_run_graph(batch))
            with self.assertRaisesRegex(RuntimeError, "MK failed"):
                worker.draft_forward(batch, greedy=True)
            self.assertEqual(model_runner.forward(batch).logits_output, "stock")

    def test_pd_generation_voting_exception_cleanup_and_run_step_logits(self):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        binding = self._binding(pd_decode=True)
        for gen, admitted, native_graph in ((None, False, True), (1, False, False), (2, False, True), (2, True, True)):
            with self.subTest(gen=gen, admitted=admitted):
                backend = NS(get_draft_step_graph=Mock(return_value=object()))
                worker, _, runner = self._runtime(binding, backend=backend)
                runner.can_run_graph.__wrapped__.return_value = native_graph
                fb = self._round_batch(binding, size=2)
                reqs = [NS(retraction_count=0, npu_draft_kv_generation=0), NS(retraction_count=2)]
                if gen is not None:
                    reqs[1].npu_draft_kv_generation = gen
                with patch.object(draft, "all_admit", return_value=admitted) as vote:
                    can_run = worker.draft(NS(reqs=reqs, forward_batch=fb))
                vote.assert_called_once_with(gen == 2)
                self.assertEqual(can_run, not admitted and native_graph)
                self.assertEqual(hasattr(fb, "_npu_mk_draft_step"), admitted)

        # Exception during vote clears pending requests.
        worker, model_runner, runner = self._runtime(binding, backend=NS(get_draft_step_graph=Mock(return_value=object())))
        batch = self._round_batch(binding)
        with patch.object(draft, "all_admit", side_effect=RuntimeError("vote failed")):
            with self.assertRaisesRegex(RuntimeError, "vote failed"):
                worker.draft(NS(reqs=[NS(retraction_count=1, npu_draft_kv_generation=1)], forward_batch=batch))
        with patch.object(draft, "all_admit", side_effect=bool) as vote:
            self.assertTrue(runner.can_run_graph(batch))
            vote.assert_called_once_with(False)

        # _run_step forwards replayed hidden to host logits_processor.
        b2, hidden = self._batch(size=2), torch.ones(2, 8)
        logits = LogitsProcessorOutput(next_token_logits=torch.ones(2, 3), hidden_states=hidden)
        model_runner.model.logits_processor.return_value = logits
        backend = NS(execute_draft_step=Mock(return_value=hidden))
        self.assertIs(draft._run_step(model_runner, b2, backend, object()), logits)
        model_runner.model.logits_processor.assert_called_once_with(b2.input_ids, hidden, model_runner.model.lm_head, b2, None)


if __name__ == "__main__":
    unittest.main()
