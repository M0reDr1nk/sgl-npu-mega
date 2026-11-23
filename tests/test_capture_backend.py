import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sgl_npu_mega.integration import graph_backend as graph
from sgl_npu_mega.integration.policy import draft_mode


class CaptureBackendTests(unittest.TestCase):
    def test_switch_is_independent_and_legacy_values_fail(self):
        self.addCleanup(draft_mode.cache_clear)
        for env, expected in (
            ({}, "native"),
            ({"SGLANG_NPU_FUSE_DRAFT_DECODE": "1"}, "decode_loop"),
            ({"MK_FUSED_DRAFT": "0"}, None),
        ):
            with patch.dict(os.environ, env, clear=True):
                draft_mode.cache_clear()
                if expected:
                    self.assertEqual(draft_mode(), expected)
                else:
                    with self.assertRaises(ValueError):
                        draft_mode()

    def test_draft_captures_once_and_replays_with_fresh_inputs(self):
        backend = object.__new__(graph.MegaGraphBackend)
        backend._decode_runner = NS(draft_attn_backend=NS(attn_backends=[object()]))
        backend.units = {}
        backend._graphs = {}
        backend._outputs = {}
        backend._tp_group = Mock()
        backend._device_module = Mock()
        binding = backend.binding = Mock(role="nextn", steps=7)
        seed = NS(topk_index=torch.tensor([[19]]), hidden_states=torch.ones(1, 4))
        batch = NS(
            batch_size=1,
            req_pool_indices=torch.tensor([0]),
            spec_info=seed,
            positions=torch.tensor([128]),
            out_cache_loc=torch.arange(7),
        )
        infos = [NS(block_tables=torch.zeros(1, 128)) for _ in range(6)]

        def suffix(batch, ids, positions, hidden, slots):
            return (None, infos[0], ids, positions, hidden), tuple(infos[1:])

        binding.bridge.suffix.side_effect = suffix
        unit = Mock(outputs=NS(token_ids=torch.arange(7).reshape(1, 7)))
        binding.runtime.capture_suffix_graph.return_value = unit
        with (
            patch.object(graph.NPUCudaGraphBackend, "capture_one"),
            patch.object(graph, "forward_context", return_value=nullcontext()),
        ):
            backend.capture_one(object(), Mock(), batch)
            backend.capture_one(object(), Mock(), batch)
        unit.replay.assert_not_called()
        self.assertTrue(backend.has_draft_graph())
        io = graph.DraftLoopIO(
            batch,
            seed.topk_index.flatten(),
            batch.positions,
            seed.hidden_states,
            batch.out_cache_loc[:6, None],
        )
        self.assertIs(backend.execute_draft_graph(io), unit.outputs.token_ids)
        binding.runtime.capture_suffix_graph.assert_called_once()
        self.assertEqual(unit.update.call_args.kwargs["input_ids"].item(), 19)
        unit.replay.assert_called_once()
        with patch.object(graph.NPUCudaGraphBackend, "cleanup", create=True):
            backend.cleanup()
        self.assertFalse(backend.has_draft_graph())

    def test_bind_captured_update_copies_into_capture_buffers(self):
        from types import SimpleNamespace as NS

        from sgl_npu_mega.models.glm52.prewarm import bind_captured_update

        pool = torch.zeros(2, 4)
        bound = NS(
            kv_seq_len=torch.zeros(1, dtype=torch.int32),
            block_tables=torch.zeros(1, 4, dtype=torch.int32),
            k_cache=[pool],
        )
        ids = torch.zeros(2, dtype=torch.int64)
        positions = torch.zeros(2, dtype=torch.int64)
        update = bind_captured_update(bound, ids, positions)
        update(
            NS(
                kv_seq_len=torch.tensor([3], dtype=torch.int32),
                block_tables=torch.tensor([[1, 2, 3, 4]], dtype=torch.int32),
                k_cache=[pool],
            ),
            torch.tensor([7, 8]),
            torch.tensor([9, 10]),
        )
        self.assertEqual(ids.tolist(), [7, 8])
        self.assertEqual(positions.tolist(), [9, 10])
        self.assertEqual(bound.kv_seq_len.tolist(), [3])
        self.assertEqual(bound.block_tables.tolist(), [[1, 2, 3, 4]])
        with self.assertRaises(RuntimeError):
            update(
                NS(
                    kv_seq_len=bound.kv_seq_len,
                    block_tables=bound.block_tables,
                    k_cache=[torch.zeros(2, 4)],
                ),
                ids,
                positions,
            )

    def test_capture_never_replays_and_replay_never_builds(self):
        backend = object.__new__(graph.MegaGraphBackend)
        backend._device_module = Mock()
        backend._tp_group = Mock()
        backend.units = {}
        backend._graphs = {}
        backend._outputs = {}
        binding = backend.binding = Mock(role="target", steps=7)
        mode = NS(is_target_verify=lambda: True, is_decode=lambda: False)
        batch = NS(
            batch_size=1,
            forward_mode=mode,
            input_ids=torch.arange(8),
            positions=torch.arange(8),
            out_cache_loc=torch.arange(8),
            req_pool_indices=torch.tensor([0]),
            input_embeds=None,
        )
        info = NS(block_tables=torch.ones(1, 128))
        binding.bridge.build_target_verify.return_value = (
            info,
            batch.input_ids,
            batch.positions,
        )
        unit = Mock(outputs=(torch.ones(8, 2), torch.ones(8, 3)))
        binding.runtime.capture_target_graph.return_value = [unit]
        forward = Mock()
        with (
            patch.object(graph.NPUCudaGraphBackend, "capture_one") as native,
            patch.object(graph, "get_forward_context"),
            patch.object(graph, "forward_context", return_value=nullcontext()),
        ):
            backend.capture_one(object(), forward, batch)
            native.assert_called_once()
            unit.replay.assert_not_called()
            binding.target_supported.return_value = False
            self.assertIsNone(backend.try_target_graph(batch, None))
            unit.replay.assert_not_called()
            binding.target_supported.return_value = True
            first = backend.try_target_graph(batch, None)
            second = backend.try_target_graph(batch, None)
            unit.outputs[0].zero_()
            self.assertEqual(first.next_token_logits.sum().item(), 16)
            self.assertNotEqual(
                first.hidden_states.data_ptr(), second.hidden_states.data_ptr()
            )
            unit.replay.side_effect = RuntimeError("replay failed")
            with self.assertRaisesRegex(RuntimeError, "replay failed"):
                backend.try_target_graph(batch, None)
            binding.runtime.capture_target_graph.assert_called_once()


if __name__ == "__main__":
    unittest.main()
