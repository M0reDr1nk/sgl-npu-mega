import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sgl_npu_mega.integration import graph_backend as graph
from sgl_npu_mega.integration.binding import Binding, TargetRoute
from sgl_npu_mega.integration.policy import draft_mode, linear_config, linear_config_failures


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
        backend._sessions = {}
        backend._short_verify_sessions = {}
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
            return NS(info=infos[0], ids=ids, positions=positions, hidden=hidden), tuple(
                infos[1:]
            )

        binding.bridge.suffix.side_effect = suffix
        first_key, second_key = object(), object()
        first = Mock(outputs=NS(token_ids=torch.tensor([[1]])))
        second = Mock(outputs=NS(token_ids=torch.arange(7).reshape(1, 7)))
        binding.runtime.capture_suffix_graph.side_effect = [first, second]
        with (
            patch.object(graph.NPUCudaGraphBackend, "capture_one") as native,
            patch.object(graph, "forward_context", return_value=nullcontext()),
        ):
            backend.capture_one(first_key, Mock(), batch)
            backend.capture_one(second_key, Mock(), batch)
        self.assertEqual(native.call_count, 2)
        second.replay.assert_not_called()
        self.assertTrue(backend.has_draft_graph())
        io = graph.DraftLoopIO(
            batch,
            seed.topk_index.flatten(),
            batch.positions,
            seed.hidden_states,
            batch.out_cache_loc[:6, None],
        )
        self.assertIsNone(backend.execute_draft_graph(io))
        self.assertIs(
            backend.execute_draft_graph(io, first_key), first.outputs.token_ids
        )
        self.assertIs(
            backend.execute_draft_graph(io, second_key), second.outputs.token_ids
        )
        binding.runtime.capture_suffix_graph.assert_called()
        self.assertEqual(binding.runtime.capture_suffix_graph.call_count, 2)
        self.assertEqual(second.update.call_args.kwargs["input_ids"].item(), 19)
        first.replay.assert_called_once()
        second.replay.assert_called_once()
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
        backend._sessions = {}
        backend._short_verify_sessions = {}
        backend._graphs = {}
        backend._outputs = {}
        binding = backend.binding = Mock(role="target", steps=7)
        binding.target_route.return_value = TargetRoute.GENERIC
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
        binding.bridge.build_target_verify.return_value = NS(
            info=info,
            ids=batch.input_ids,
            positions=batch.positions,
        )
        unit = Mock(outputs=(torch.ones(8, 2), torch.ones(8, 3)))
        binding.runtime.capture_target_graph.return_value = [unit]
        forward = Mock()
        shape_key = object()

        def keep_npu_graph(key, *args, **kwargs):
            backend._graphs[key] = Mock(name="npu")

        with (
            patch.object(
                graph.NPUCudaGraphBackend, "capture_one", side_effect=keep_npu_graph
            ) as native,
            patch.object(graph, "get_forward_context"),
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="npu") as npu,
        ):
            backend.capture_one(shape_key, forward, batch)
            native.assert_called_once()
            self.assertIn(shape_key, backend._graphs)
            unit.replay.assert_not_called()
            binding.target_route.return_value = TargetRoute.HOST
            self.assertEqual(backend.replay(shape_key, batch), "npu")
            unit.replay.assert_not_called()
            binding.target_route.return_value = TargetRoute.GENERIC
            first = backend.replay(shape_key, batch)
            second = backend.replay(shape_key, batch)
            unit.outputs[0].zero_()
            self.assertEqual(first.next_token_logits.sum().item(), 16)
            self.assertNotEqual(
                first.hidden_states.data_ptr(), second.hidden_states.data_ptr()
            )
            self.assertEqual(npu.call_count, 1)
            unit.replay.side_effect = RuntimeError("replay failed")
            with self.assertRaisesRegex(RuntimeError, "replay failed"):
                backend.replay(shape_key, batch)
            unit.replay.side_effect = None
            unit.update.side_effect = RuntimeError("address changed")
            with self.assertLogs(
                "sgl_npu_mega.integration.graph_backend", level="WARNING"
            ) as logs:
                self.assertEqual(backend.replay(shape_key, batch), "npu")
            self.assertIn("native graph", logs.output[0])
            with patch.dict(os.environ, {"SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE": "1"}):
                with self.assertRaisesRegex(RuntimeError, "address changed"):
                    backend.replay(shape_key, batch)
            binding.runtime.capture_target_graph.assert_called_once()

    def test_verify_switches_between_megakernel_variants_before_replay(self):
        backend = object.__new__(graph.MegaGraphBackend)
        backend._device_module = Mock()
        backend.units = {}
        backend._sessions = {}
        backend._short_verify_sessions = {}
        bridge = Mock(short_verify=True)
        binding = backend.binding = Binding(
            "target", "native", 7, bridge, shape_ok=lambda batch, steps: True
        )
        binding.hit = Mock()
        binding.runtime = Mock()
        batch = NS(
            batch_size=1,
            forward_mode=NS(is_target_verify=lambda: True, is_decode=lambda: False),
            seq_lens_cpu=[2039],
            input_ids=torch.arange(8),
            positions=torch.arange(8),
            out_cache_loc=torch.arange(8),
            req_pool_indices=torch.tensor([0]),
            sampling_info=NS(is_all_greedy=True),
            return_logprob=False,
        )
        generic_info = NS(block_tables=torch.ones(1, 128))
        short_info = NS(block_tables=torch.ones(1, 128))

        def prepare(batch, ids, positions, *, short=False):
            return NS(
                info=short_info if short else generic_info, ids=ids, positions=positions
            )

        bridge.build_target_verify.side_effect = prepare
        generic = Mock(outputs=(torch.ones(8, 2), torch.ones(8, 3)))
        short = Mock(outputs=(torch.zeros(8, 2), torch.zeros(8, 3)))
        binding.runtime.capture_target_graph.side_effect = [[generic], [short]]
        key = object()
        identity_vote = Mock(side_effect=lambda route: route)

        with (
            patch("sgl_npu_mega.integration.binding.agree_target_route", identity_vote),
            patch.object(graph.NPUCudaGraphBackend, "capture_one") as capture,
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="host") as host,
            patch.object(graph, "get_forward_context"),
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch.object(
                backend, "_capture_target_session", side_effect=lambda build, role: build()
            ),
        ):
            backend.capture_one(key, Mock(), batch)
            capture.assert_called_once()
            generic.replay.assert_not_called()
            short.replay.assert_not_called()

            self.assertEqual(backend.replay(key, batch).next_token_logits.sum().item(), 0)
            short.update.assert_called_once_with(
                short_info, batch.input_ids, batch.positions
            )
            short.replay.assert_called_once()
            generic.replay.assert_not_called()

            batch.seq_lens_cpu = [2040]
            self.assertEqual(backend.replay(key, batch).next_token_logits.sum().item(), 16)
            generic.update.assert_called_once_with(
                generic_info, batch.input_ids, batch.positions
            )
            generic.replay.assert_called_once()
            host.assert_not_called()

            batch.seq_lens_cpu = [2039]
            identity_vote.side_effect = lambda route: TargetRoute.GENERIC
            backend.replay(key, batch)
            self.assertEqual(generic.replay.call_count, 2)
            short.replay.assert_called_once()

            generic.update.side_effect = RuntimeError("address changed")
            with self.assertRaisesRegex(RuntimeError, "address changed"):
                backend.replay(key, batch)
            host.assert_not_called()

    def test_linear_config_names_every_failed_gate(self):
        cfg = _accepted_cfg()
        self.assertEqual(linear_config_failures(cfg), [])
        self.assertTrue(linear_config(cfg))
        cfg.device = "cuda"
        cfg.max_running_requests = 4
        cfg.tp_size = 2
        cfg.enable_lora = True
        cfg.speculative_algorithm = "EAGLE"
        cfg.speculative_eagle_topk = 2
        cfg.speculative_num_steps = 1
        cfg.speculative_num_draft_tokens = 1
        text = "; ".join(linear_config_failures(cfg))
        for piece in (
            "device='cuda'",
            "max_running_requests=4",
            "tp_size=2",
            "enable_lora is enabled",
            "algorithm='EAGLE'",
        ):
            self.assertIn(piece, text)
        self.assertFalse(linear_config(cfg))

    def test_prepare_records_why_it_declined(self):
        from sgl_npu_mega.models.glm52.spec import prepare_target

        self.addCleanup(draft_mode.cache_clear)
        runner = NS(physical_slots=False)
        cfg = _accepted_cfg()
        cfg.cuda_graph_config.decode.backend = "disabled"
        with patch.dict(os.environ, {}, clear=True):
            draft_mode.cache_clear()
            with self.assertLogs(
                "sgl_npu_mega.integration.binding", level="WARNING"
            ) as logs:
                declined = prepare_target(runner, cfg)
        self.assertFalse(declined.expected)
        self.assertIn("decode.backend='disabled'", declined.reason)
        self.assertIn("request ids are virtual", declined.reason)
        self.assertIn("decode.backend='disabled'", logs.output[0])
        self.assertFalse(hasattr(prepare_target, "decline_reason"))

    def test_missing_graph_config_uses_the_host_full_default(self):
        from sgl_npu_mega.models.glm52.spec import prepare_target

        self.addCleanup(draft_mode.cache_clear)
        runner = NS(physical_slots=False)
        cfg = _accepted_cfg()
        cfg.cuda_graph_config = None
        with patch.dict(os.environ, {}, clear=True):
            draft_mode.cache_clear()
            declined = prepare_target(runner, cfg)
        self.assertFalse(declined.expected)
        self.assertNotIn("decode.backend", declined.reason)
        self.assertIn("request ids are virtual", declined.reason)

    def test_native_draft_decline_is_expected(self):
        from sgl_npu_mega.models.glm52.spec import prepare_nextn

        self.addCleanup(draft_mode.cache_clear)
        runner = NS(physical_slots=True)
        cfg = _accepted_cfg()
        with patch.dict(os.environ, {}, clear=True):
            draft_mode.cache_clear()
            with self.assertLogs(
                "sgl_npu_mega.integration.binding", level="INFO"
            ) as logs:
                declined = prepare_nextn(runner, cfg)
        self.assertTrue(declined.expected)
        self.assertIn("draft mode is native", declined.reason)
        self.assertEqual(logs.records[0].levelname, "INFO")

    def test_missing_draft_shape_warns_once(self):
        backend = object.__new__(graph.MegaGraphBackend)
        backend._sessions = {}
        io = NS()
        with self.assertLogs(
            "sgl_npu_mega.integration.graph_backend", level="WARNING"
        ) as logs:
            self.assertIsNone(backend.execute_draft_graph(io, "missing"))
            self.assertIsNone(backend.execute_draft_graph(io, "missing"))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("missing", logs.output[0])
        self.assertIsNone(backend.execute_draft_graph(io))


def _accepted_cfg():
    return NS(
        device="npu",
        max_running_requests=1,
        page_size=128,
        kv_cache_dtype="fp8_e4m3",
        disaggregation_mode="null",
        disable_overlap_schedule=False,
        attn_dp_size=1,
        tp_size=8,
        dwdp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        attn_cp_size=1,
        moe_dp_size=1,
        dcp_size=1,
        enable_return_hidden_states=False,
        enable_return_routed_experts=False,
        enable_return_indexer_topk=False,
        return_hidden_states_mode=None,
        enable_hisparse=False,
        enable_hierarchical_cache=False,
        enable_watermark=False,
        enable_lora=False,
        enable_two_batch_overlap=False,
        speculative_adaptive=False,
        enable_multi_layer_eagle=False,
        speculative_use_rejection_sampling=False,
        speculative_algorithm=None,
        cuda_graph_config=NS(decode=NS(backend="full")),
    )


if __name__ == "__main__":
    unittest.main()
