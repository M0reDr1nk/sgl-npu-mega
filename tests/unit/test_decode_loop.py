"""Exercise the real recurrent proposer on CPU with a deterministic model and op fixtures."""

import sys
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from tests.unit.fixtures.npu import require

require("sglang", "bladert", "torch_npu")

from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
from sgl_npu_mega.integration.binding import Binding
from sgl_npu_mega.integration import draft, graph_backend
from sgl_npu_mega.integration.supported_models import GLM52
from sgl_npu_mega.models.glm52.sglang_bridge import NextNBridge

ModelStub = torch.nn.Module


class TestDecode(unittest.TestCase):
    def test_one_call_returns_seed_and_suffix(self):
        for size in (1, 2, 3, 4):
            with self.subTest(batch=size):
                self._check_seed_and_suffix(size)
                self._check_seed_and_suffix(size, short=True)

    def _check_seed_and_suffix(self, size, short=False):
        # The NPU attention layer is imported by the proposer. This test
        # substitutes that device module and supplies a deterministic MTP layer.
        no_npu = find_spec("torch_npu") is None
        with (
            patch.dict(
                sys.modules,
                {
                    "torch_npu": SimpleNamespace(),
                    "sgl_npu_mega.models.glm52.glm5_2_layer": SimpleNamespace(
                        Glm52DecoderLayer=ModelStub
                    ),
                },
            )
            if no_npu
            else nullcontext()
        ):
            from sgl_npu_mega.models.glm52 import glm5_2_mtp as mtp
        calls = []
        from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo

        infos = [
            ForwardBatchInfo(None, [], [], 1, None, None,
                            torch.full((size,), pos + 1), None, size, None, index_rope_positions=torch.full((size,), pos),
                            short_context_indices=torch.arange(2048).view(1, 1, 1, -1) if short else None)
            for pos in range(125, 131)
        ]
        starts = [1 + i * 8 for i in range(size)]
        seed = SimpleNamespace(
            topk_index=torch.tensor(starts).reshape(size, 1),
            hidden_states=torch.ones(size, 1, dtype=torch.bfloat16),
        )
        requests = [SimpleNamespace(retraction_count=0) for _ in range(size)]
        request = requests[-1]
        batch = SimpleNamespace(
            reqs=requests,
            sampling_info=SimpleNamespace(is_all_greedy=True),
            return_logprob=False,
            seq_lens_cpu=[125] * size,
        )
        forward = SimpleNamespace(
            batch_size=size,
            spec_info=seed,
            positions=torch.full((size,), 125),
            out_cache_loc=torch.arange(7 * size) + 256,
        )
        forward.forward_mode = SimpleNamespace(is_idle=lambda: False)
        worker = SimpleNamespace(
            speculative_num_steps=7,
            hot_token_id=None,
            draft_attn_backend=SimpleNamespace(attn_backends=[object()]),
            draft_runner=SimpleNamespace(model_config=SimpleNamespace(hidden_size=1)),
            _topk1_parents_prealloc=torch.zeros(size, 6),
            _topk1_score_indices_prealloc=torch.arange(7).repeat(size, 1),
        )

        class Model(torch.nn.Module):
            num_mtp_layers = 1
            index_share_for_mtp_iteration = True

            def forward(self, info, positions, tokens, hidden, **kwargs):
                step = kwargs["spec_step_idx"]
                self_test.assertTrue(torch.equal(info.kv_seq_len, infos[step if short else 0].kv_seq_len))
                self_test.assertEqual(kwargs["force_reuse_topk"], step > 0)
                self_test.assertEqual(kwargs["prev_topk_indices"] is None, step == 0)
                calls.append(tokens.tolist())
                out = tokens.view(size, 1)
                return out, out, out

            def compute_logits(self, raw, step, *, normalized=False):
                return torch.nn.functional.one_hot(raw.long().view(size) + 1, 32).float()

        self_test = self
        proposer = mtp.Glm52MTPProposer(Model(), lambda ids: ids)
        proposer.include_seed_in_output = proposer.identity_recurrent_sampling = True
        proposer.skip_position_zero_mask = True
        proposer._select_topk_rows = lambda value, indices: value

        def scatter(buffer, index, value):
            return buffer.index_copy_(0, index.reshape(-1), value)

        npu = SimpleNamespace(npu_scatter_nd_update_=scatter)
        graph_output = torch.empty((7, size), dtype=torch.int32)
        entries = []
        captured_key = ShapeKey(size=size, attention_variant="dense")

        def execute():
            entries.append(captured_key)
            session.outputs.token_ids = proposer(
                infos[0],
                seed.topk_index.reshape(-1).int(),
                forward.positions,
                seed.hidden_states,
                torch.arange(size),
                6,
                next_batch_infos=infos[1:],
                draft_token_ids_tensor=graph_output,
                later_sample_indices=torch.arange(size),
            ).token_ids

        bridge = NextNBridge(SimpleNamespace(config=SimpleNamespace(hidden_size=1)))
        bridge.short_verify = short
        bridge.draft_round_inputs = Mock(return_value={})
        npu_binding = Binding("nextn", "fused", 7, bridge, constraints=GLM52)
        npu_binding.hit = Mock()
        session = SimpleNamespace(update=Mock(), replay=execute, outputs=SimpleNamespace())
        larger_key = ShapeKey(size=4, attention_variant="dense")
        sessions = {larger_key: object()} if size == 3 else {}
        runner = object.__new__(EAGLEDraftCudaGraphRunner)
        runner.capture_bs = [1, 2, 4]
        runner.disable_padding = True
        runner._sampling_variant = lambda batch: None
        runner._resolve_attention_variant = lambda batch, bs: "dense"
        runner.can_run_graph = Mock(return_value=True)
        runner.draft_attn_backend = worker.draft_attn_backend
        runner.eagle_worker = worker
        backend = runner.backend = object.__new__(graph_backend.MegaGraphBackend)
        backend._decode_runner = runner
        backend.npu_binding = npu_binding
        backend._output_copies = {}
        backend._short_sessions = {captured_key: session} if short else {}
        backend.get_draft_graph = Mock(
            side_effect=lambda key, **kwargs: sessions.get(key)
        )
        runtime = npu_binding.draft_runtime(worker)
        runtime.bind_draft_graphs(runner)

        def replay(*, active=True, shape_key=None):
            runner.can_run_graph(forward)
            runtime.begin_draft_round(
                runner=runner, batch=batch, draft_input=seed, active=active
            )
            if active:
                runner.raw_bs = size
                return backend.replay(shape_key or captured_key, forward)

        with (
            patch.object(mtp, "torch_npu", npu),
            patch.object(graph_backend, "forward_context", return_value=nullcontext()),
            patch.object(graph_backend.NPUCudaGraphBackend, "replay", return_value=None),
            patch.object(draft, "all_admit", side_effect=bool) as vote,
        ):
            self.assertIsNone(replay())
            if size == 3:
                backend.get_draft_graph.assert_not_called()
            else:
                backend.get_draft_graph.assert_called_once_with(captured_key, short=short)
            vote.assert_not_called()
            if size == 3:
                with patch.object(npu_binding, "vote_mode", "always"):
                    for kwargs in ({}, {"shape_key": larger_key}):
                        self.assertIsNone(replay(**kwargs))
                        vote.assert_called_once_with(False)
                        vote.reset_mock()
            backend.get_draft_graph.reset_mock()
            self.assertIsNone(replay(active=False))
            backend.get_draft_graph.assert_not_called()
            vote.assert_not_called()
            runner.capture_bs = [1, 2, 3, 4]
            runner.disable_padding = False
            sessions[captured_key] = session
            with patch.object(npu_binding, "pd_decode", True), patch.object(draft, "all_admit", return_value=False) as peer_decline:
                self.assertIsNone(replay(active=False))
                peer_decline.assert_called_once_with(False)
            self.assertEqual(entries, [])
            if size < larger_key.size:
                self.assertIsNone(replay(shape_key=larger_key))
                self.assertEqual(entries, [])
            parents, scores, out, probs = replay()
            self.assertEqual(parents.tolist(), worker._topk1_parents_prealloc.tolist())
            self.assertEqual(scores.tolist(), worker._topk1_score_indices_prealloc.tolist())
            self.assertIsNone(probs)
            self.assertEqual(entries, [captured_key])
            self.assertEqual(bridge.draft_round_inputs.call_args.kwargs["short"], short)
            self.assertEqual(calls, [[start + step for start in starts] for step in range(6)])
            graph_output.zero_()
            self.assertEqual(out.tolist(), [list(range(start, start + 7)) for start in starts])
            npu_binding.pd_decode = True
            npu_binding.vote_mode = "always"
            self.assertIsNone(replay())
            self.assertEqual(entries, [captured_key])
            for req in requests:
                req.npu_draft_kv_generation = req.retraction_count
            _, _, remote_seed, _ = replay(shape_key=captured_key)
            self.assertEqual(remote_seed.tolist(), [list(range(start, start + 7)) for start in starts])
            request.retraction_count += 1
            self.assertIsNone(replay())
            request.npu_draft_kv_generation = request.retraction_count
            # Sampling runs on the host logits, so a non-greedy batch replays.
            batch.sampling_info.is_all_greedy = False
            replay()
            self.assertEqual(entries, [captured_key, captured_key, captured_key])
            # A logits-editing batch still declines.
            batch.sampling_info.logit_bias = torch.zeros(1)
            self.assertIsNone(replay())
            self.assertEqual(entries, [captured_key, captured_key, captured_key])

    def test_padded_draft_round_selects_and_replays_larger_bucket(self):
        raw_bs, padded_bs = 3, 4
        seed = SimpleNamespace(
            topk_index=torch.tensor([[1], [9], [17]]),
            hidden_states=torch.ones(raw_bs, 1, dtype=torch.bfloat16),
        )
        batch = SimpleNamespace(
            reqs=[SimpleNamespace(retraction_count=0) for _ in range(raw_bs)],
            sampling_info=SimpleNamespace(is_all_greedy=True),
            return_logprob=False,
            seq_lens_cpu=[125] * raw_bs,
        )
        forward = SimpleNamespace(
            batch_size=raw_bs,
            spec_info=seed,
            positions=torch.full((raw_bs,), 125),
            out_cache_loc=torch.arange(7 * raw_bs) + 256,
        )
        forward.forward_mode = SimpleNamespace(is_idle=lambda: False)
        worker = SimpleNamespace(
            speculative_num_steps=7,
            hot_token_id=None,
            draft_attn_backend=SimpleNamespace(attn_backends=[object()]),
            draft_runner=SimpleNamespace(model_config=SimpleNamespace(hidden_size=1)),
            _topk1_parents_prealloc=torch.zeros(padded_bs, 6),
            _topk1_score_indices_prealloc=torch.arange(7).repeat(padded_bs, 1),
        )
        bridge = NextNBridge(SimpleNamespace(config=SimpleNamespace(hidden_size=1)))
        bridge.short_verify = False
        bridge.draft_round_inputs = Mock(return_value={})
        npu_binding = Binding("nextn", "fused", 7, bridge, constraints=GLM52)
        npu_binding.hit = Mock()
        padded_key = ShapeKey(size=padded_bs, attention_variant="dense")
        tokens_out = torch.arange(padded_bs * 7, dtype=torch.int32).reshape(padded_bs, 7)
        session = SimpleNamespace(
            update=Mock(),
            replay=Mock(),
            outputs=SimpleNamespace(token_ids=tokens_out),
        )
        runner = object.__new__(EAGLEDraftCudaGraphRunner)
        runner.capture_bs = [1, 2, 4]
        runner.disable_padding = False
        runner._sampling_variant = lambda _batch: None
        runner._resolve_attention_variant = lambda _batch, _bs: "dense"
        runner.can_run_graph = Mock(return_value=True)
        runner.draft_attn_backend = worker.draft_attn_backend
        runner.eagle_worker = worker
        backend = runner.backend = object.__new__(graph_backend.MegaGraphBackend)
        backend._decode_runner = runner
        backend.npu_binding = npu_binding
        backend._output_copies = {}
        backend._short_sessions = {}
        backend.get_draft_graph = Mock(
            side_effect=lambda key, **_kwargs: session if key == padded_key else None
        )
        runtime = npu_binding.draft_runtime(worker)
        runtime.bind_draft_graphs(runner)

        with (
            patch.object(graph_backend, "forward_context", return_value=nullcontext()),
            patch.object(graph_backend.NPUCudaGraphBackend, "replay", return_value=None),
        ):
            runner.can_run_graph(forward)
            runtime.begin_draft_round(
                runner=runner, batch=batch, draft_input=seed, active=True
            )
            backend.get_draft_graph.assert_called_once_with(padded_key, short=False)
            # Simulate SGLang padding forward_batch.batch_size before backend.replay.
            runner.raw_bs = raw_bs
            forward.batch_size = padded_bs
            parents, scores, out, probs = backend.replay(padded_key, forward)

        self.assertEqual(parents.shape, (padded_bs, 6))
        self.assertEqual(scores.shape, (padded_bs, 7))
        self.assertEqual(out.shape, (padded_bs, 7))
        self.assertIsNone(probs)
        self.assertEqual(bridge.draft_round_inputs.call_args.args[1].shape[0], raw_bs)
        self.assertEqual(bridge.draft_round_inputs.call_args.kwargs["padded_batch_size"], padded_bs)
        session.replay.assert_called_once()


if __name__ == "__main__":
    unittest.main()
