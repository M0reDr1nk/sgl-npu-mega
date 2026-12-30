"""Fused draft round selection for padded and non-greedy batches."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import sglang  # noqa: F401
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires sglang, bladert, torch_npu: {exc}") from exc

from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
from sgl_npu_mega.integration.binding import Binding
from sgl_npu_mega.integration import graph_backend
from sgl_npu_mega.integration.supported_models import GLM52
from sgl_npu_mega.models.glm52.sglang_bridge import NextNBridge

class TestDecode(unittest.TestCase):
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
            def begin():
                runner.can_run_graph(forward)
                runtime.begin_draft_round(runner=runner, batch=batch, draft_input=seed, active=True)

            runner.disable_padding = True
            begin()
            backend.get_draft_graph.assert_not_called()
            runner.disable_padding = False
            batch.sampling_info.logit_bias = torch.zeros(1)
            begin()
            backend.get_draft_graph.assert_not_called()
            del batch.sampling_info.logit_bias
            # Sampling runs on the host logits, so a non-greedy batch replays.
            batch.sampling_info.is_all_greedy = False
            begin()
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
