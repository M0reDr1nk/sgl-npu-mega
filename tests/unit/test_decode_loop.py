"""Exercise the real recurrent proposer on CPU with a deterministic model and op fixtures."""

import sys
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sgl_npu_mega.integration.binding import Binding
from sgl_npu_mega.integration import draft

ModelStub = torch.nn.Module


class TestDecode(unittest.TestCase):
    def test_one_call_returns_seed_and_suffix(self):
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
        infos = [
            SimpleNamespace(index_rope_positions=torch.tensor([pos]))
            for pos in range(125, 131)
        ]
        seed = SimpleNamespace(
            topk_index=torch.tensor([[17]]),
            hidden_states=torch.ones(1, 1, dtype=torch.bfloat16),
        )
        request = SimpleNamespace(retraction_count=0)
        batch = SimpleNamespace(
            reqs=[request],
            sampling_info=SimpleNamespace(is_all_greedy=True),
            return_logprob=False,
            seq_lens_cpu=[125],
        )
        forward = SimpleNamespace(
            batch_size=1,
            spec_info=seed,
            positions=torch.tensor([125]),
            out_cache_loc=torch.arange(7) + 256,
        )
        forward.forward_mode = SimpleNamespace(is_idle=lambda: False)
        worker = SimpleNamespace(
            speculative_num_steps=7,
            hot_token_id=None,
            draft_attn_backend=SimpleNamespace(attn_backends=[object()]),
            draft_runner=SimpleNamespace(model_config=SimpleNamespace(hidden_size=1)),
        )

        class Model(torch.nn.Module):
            num_mtp_layers = 1
            index_share_for_mtp_iteration = True

            def forward(self, info, positions, tokens, hidden, **kwargs):
                step = kwargs["spec_step_idx"]
                self_test.assertIs(info, infos[step])
                self_test.assertEqual(kwargs["force_reuse_topk"], step > 0)
                self_test.assertEqual(kwargs["prev_topk_indices"] is None, step == 0)
                calls.append(int(tokens.item()))
                return tokens.view(1, 1), hidden, tokens.view(1, 1)

            def compute_logits(self, raw, step):
                return torch.nn.functional.one_hot(raw.long().view(1) + 1, 32).float()

        self_test = self
        proposer = mtp.Glm52MTPProposer(Model(), lambda ids: ids)
        proposer.include_seed_in_output = proposer.identity_recurrent_sampling = True
        proposer.skip_position_zero_mask = True
        proposer._select_topk_rows = lambda value, indices: value

        def scatter(buffer, index, value):
            buffer[index].copy_(value.view(-1))
            return buffer

        ops = SimpleNamespace(
            scatter_update_scalar=scatter,
            argmax_v2=lambda scores: scores.argmax(-1).int(),
        )
        graph_output = torch.empty((7, 1), dtype=torch.int32)
        entries = []

        def execute(unit, forward_batch, key):
            self.assertIs(unit, session)
            self.assertIs(forward_batch, forward)
            self.assertEqual(key, "captured")
            entries.append(key)
            return proposer(
                infos[0],
                seed.topk_index.reshape(-1).int(),
                forward.positions,
                seed.hidden_states,
                torch.tensor([0]),
                6,
                next_batch_infos=infos[1:],
                draft_token_ids_tensor=graph_output,
                later_sample_indices=torch.tensor([0]),
            ).token_ids

        bridge = SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(hidden_size=1))
        )
        npu_binding = Binding("nextn", "decode_loop", 7, bridge)
        session = object()
        runner = SimpleNamespace(
            backend=SimpleNamespace(
                npu_binding=npu_binding,
                get_draft_graph={"captured": session}.get,
                execute_draft_graph=execute,
            ),
            draft_attn_backend=worker.draft_attn_backend,
        )
        runtime = draft.NpuEagleDraftRuntime(worker, npu_binding)

        def replay(key="captured"):
            return runtime.replay_draft_graph(
                runner=runner, batch=batch, forward_batch=forward, shape_key=key
            )

        with (
            patch.object(torch.ops, "mk_ascendc", ops),
            patch.object(mtp, "ops", ops),
            patch.object(draft, "forward_context", return_value=nullcontext()),
            patch.object(draft, "all_admit", side_effect=bool) as vote,
        ):
            self.assertIsNone(replay("uncaptured"))
            vote.assert_called_with(False)
            self.assertIsNone(replay(None))
            vote.assert_called_with(False)
            with patch.object(draft, "all_admit", return_value=False) as peer_decline:
                self.assertIsNone(replay())
                peer_decline.assert_called_once_with(True)
            self.assertEqual(entries, [])
            out = replay()
            self.assertEqual(entries, ["captured"])
            self.assertEqual(calls, list(range(17, 23)))
            graph_output.zero_()
            self.assertEqual(out.tolist(), [list(range(17, 24))])
            npu_binding.pd_decode = True
            npu_binding.vote_mode = "always"
            self.assertIsNone(replay())
            self.assertEqual(entries, ["captured"])
            request.npu_draft_kv_generation = request.retraction_count
            remote_seed = replay()
            self.assertEqual(remote_seed.tolist(), [list(range(17, 24))])
            request.retraction_count += 1
            self.assertIsNone(replay())
            request.npu_draft_kv_generation = request.retraction_count
            batch.sampling_info.is_all_greedy = False
            self.assertIsNone(replay())
            self.assertEqual(entries, ["captured", "captured"])


if __name__ == "__main__":
    unittest.main()
