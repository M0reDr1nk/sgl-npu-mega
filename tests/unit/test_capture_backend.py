import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import torch

from sgl_npu_mega.integration import graph_backend as graph
from sgl_npu_mega.integration.binding import Binding, TargetRoute
from sgl_npu_mega.integration.policy import draft_mode, linear_config, linear_config_failures


def _new_backend():
    backend = object.__new__(graph.MegaGraphBackend)
    backend._output_copies = {}
    backend._graphs = {}
    return backend


class CaptureBackendTests(unittest.TestCase):
    def setUp(self):
        for name in ("agree_target_route", "all_admit"):
            vote = patch.object(graph, name, side_effect=lambda value: value)
            vote.start()
            self.addCleanup(vote.stop)

    def test_switch_is_independent_and_legacy_values_fail(self):
        self.addCleanup(draft_mode.cache_clear)
        for env, expected in (
            ({}, "native"),
            ({"SGLANG_NPU_FUSE_DRAFT_DECODE": "0"}, "native"),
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
        backend = _new_backend()
        existing_hook = Mock()
        hooks = [existing_hook]
        runner = backend._decode_runner = NS(
            model_runner=NS(capture_tail_hooks=hooks),
            draft_attn_backend=NS(attn_backends=[object()]),
        )
        backend._sessions = {}
        backend._short_verify_sessions = {}
        backend._selected_rows = {}
        backend._output_copies = {}
        backend._graphs = {}
        backend._outputs = {}
        backend._tp_group = Mock()
        backend._device_module = Mock()
        npu_binding = backend.npu_binding = Mock(role="nextn", steps=7)
        npu_binding.bridge.short_verify = False
        seed = NS(topk_index=torch.tensor([[19]]), hidden_states=torch.ones(1, 4))
        batch = NS(
            batch_size=1,
            req_pool_indices=torch.tensor([0]),
            spec_info=seed,
            positions=torch.tensor([128]),
            out_cache_loc=torch.arange(7),
        )
        infos = [NS(block_tables=torch.zeros(1, 128)) for _ in range(6)]

        draft_tokens = torch.zeros(7, 1, dtype=torch.int32)

        def suffix(batch, ids, positions, hidden, slots):
            return NS(info=infos[0], ids=ids, positions=positions, hidden=hidden,
                      draft_tokens=draft_tokens), tuple(infos[1:])

        npu_binding.bridge.suffix.side_effect = suffix
        first_key, second_key = object(), object()
        first = Mock(outputs=NS(token_ids=torch.tensor([[1]])))
        second = Mock(outputs=NS(token_ids=torch.arange(7).reshape(1, 7)))
        npu_binding.runtime.capture_suffix_graph.side_effect = [first, second]

        def capture_native(key, forward_fn, capture_inputs, post_warmup_hook):
            calls_before = npu_binding.runtime.capture_suffix_graph.call_count
            for _ in range(3):  # Two warmups and one recording.
                forward_fn()
            self.assertEqual(
                npu_binding.runtime.capture_suffix_graph.call_count, calls_before
            )
            backend._graphs[key] = object()

        def draft_forward():
            for hook in hooks:
                hook(runner, None, batch, batch.batch_size)

        with (
            patch.object(
                graph.NPUCudaGraphBackend, "capture_one", side_effect=capture_native
            ) as native,
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch(
                "sgl_npu_mega.integration.policy.open_native_capture",
                side_effect=lambda: nullcontext(NS(rejected=False, segments=tuple)),
            ),
        ):
            backend.capture_one(first_key, Mock(), batch)
            backend.capture_one(second_key, draft_forward)
            self.assertEqual(hooks, [existing_hook])
            backend.capture_one("native-only", Mock())
            self.assertIn("native-only", backend._graphs)
            self.assertIsNone(backend.get_draft_graph("native-only"))
            with self.assertRaisesRegex(RuntimeError, "native capture failed"):
                backend.capture_one(
                    "failed", Mock(side_effect=RuntimeError("native capture failed"))
                )
            self.assertEqual(hooks, [existing_hook])
        self.assertEqual(native.call_count, 4)
        second.replay.assert_not_called()
        self.assertIsNone(backend.get_draft_graph("uncaptured"))
        self.assertIs(backend.get_draft_graph(first_key), first)
        self.assertIs(backend.get_draft_graph(second_key), second)
        self.assertIs(
            backend.execute_draft_graph(first, batch, first_key), first.outputs.token_ids
        )
        self.assertIs(
            backend.execute_draft_graph(second, batch, second_key),
            second.outputs.token_ids,
        )
        npu_binding.runtime.capture_suffix_graph.assert_called()
        self.assertEqual(npu_binding.runtime.capture_suffix_graph.call_count, 2)
        self.assertIs(npu_binding.runtime.capture_suffix_graph.call_args.kwargs["draft_output_buffer"],
                      draft_tokens)
        self.assertNotIn("draft_output_buffer", second.update.call_args.kwargs)
        self.assertEqual(second.update.call_args.kwargs["input_ids"].item(), 19)
        first.replay.assert_called_once()
        second.replay.assert_called_once()
        with patch.object(graph.NPUCudaGraphBackend, "cleanup", create=True):
            backend.cleanup()
        self.assertIsNone(backend.get_draft_graph(first_key))

    def test_output_copies_reuse_two_generations_without_aliasing_session(self):
        backend = _new_backend()
        backend._output_copies = {}
        source = torch.tensor([1, 2])
        first = backend._copy_output("logits", source)
        source.add_(2)
        second = backend._copy_output("logits", source)
        self.assertEqual(first.tolist(), [1, 2])
        self.assertEqual(second.tolist(), [3, 4])
        source.add_(2)
        third = backend._copy_output("logits", source)
        self.assertEqual(third.data_ptr(), first.data_ptr())
        self.assertNotEqual(second.data_ptr(), third.data_ptr())
        self.assertNotEqual(source.data_ptr(), third.data_ptr())
        self.assertEqual(second.tolist(), [3, 4])
        self.assertEqual(third.tolist(), [5, 6])

    def test_bind_captured_update_copies_into_capture_buffers(self):
        from types import SimpleNamespace as NS

        from sgl_npu_mega.models.glm52.model_args import bind_captured_update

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

    def test_stock_target_capture_uses_the_batch_for_each_shape(self):
        backend = _new_backend()
        existing_hook = Mock()
        hooks = [existing_hook]
        runner = backend._decode_runner = NS(model_runner=NS(capture_head_hooks=hooks))
        backend.npu_binding = Mock(role="target")
        backend._device_module = Mock()
        backend._sessions = {}
        backend._short_verify_sessions = {}
        def capture_mk(key, batch, *, short=False):
            self.assertIn(key, backend._graphs)
            self.assertEqual(hooks, [existing_hook])

        backend._capture_session = Mock(side_effect=capture_mk)

        def capture_native(key, forward_fn, capture_inputs, post_warmup_hook):
            self.assertIsNone(capture_inputs)
            for _ in range(3):  # Two warmups followed by native capture.
                forward_fn()
            backend._graphs[key] = object()

        def deliver_batch(batch):
            for hook in hooks:
                hook(runner, batch)

        with patch.object(
            graph.NPUCudaGraphBackend, "capture_one", side_effect=capture_native
        ) as native:
            for key, route in (
                (1, TargetRoute.GENERIC),
                (2, TargetRoute.HOST),
                (4, TargetRoute.SHORT),
            ):
                batch = NS(batch_size=key)
                backend.npu_binding.target_route.return_value = route
                backend.capture_one(key, lambda: deliver_batch(batch))
                self.assertEqual(hooks, [existing_hook])
                self.assertIn(key, backend._graphs)
                self.assertIs(backend.npu_binding.target_route.call_args.args[0], batch)
                expected = [] if route == TargetRoute.HOST else [call(key, batch)]
                if route == TargetRoute.SHORT:
                    expected.append(call(key, batch, short=True))
                self.assertEqual(backend._capture_session.call_args_list, expected)
                backend._capture_session.reset_mock()

            with self.assertRaisesRegex(RuntimeError, "native capture failed"):
                backend.capture_one(
                    8, Mock(side_effect=RuntimeError("native capture failed"))
                )
            self.assertEqual(hooks, [existing_hook])
            backend._capture_session.assert_not_called()
            self.assertNotIn(8, backend._graphs)
            self.assertEqual(native.call_count, 4)

    def test_capture_never_replays_and_replay_never_builds(self):
        backend = _new_backend()
        backend._device_module = Mock()
        backend._tp_group = Mock()
        backend._sessions = {}
        backend._short_verify_sessions = {}
        backend._graphs = {}
        backend._outputs = {}
        npu_binding = backend.npu_binding = Mock(role="target", steps=7)
        npu_binding.target_route.return_value = TargetRoute.GENERIC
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
        npu_binding.bridge.build_target_verify.return_value = NS(
            info=info,
            ids=batch.input_ids,
            positions=batch.positions,
        )
        unit = Mock(outputs=(torch.ones(8, 2), torch.ones(8, 3)))
        npu_binding.runtime.capture_target_graph.return_value = [unit]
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
            patch(
                "sgl_npu_mega.integration.policy.open_native_capture",
                side_effect=lambda: nullcontext(NS(rejected=False, segments=tuple)),
            ),
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="npu") as npu,
        ):
            backend.capture_one(shape_key, forward, batch)
            native.assert_called_once()
            self.assertIn(shape_key, backend._graphs)
            unit.replay.assert_not_called()
            npu_binding.target_route.return_value = TargetRoute.HOST
            self.assertEqual(backend.replay(shape_key, batch), "npu")
            unit.replay.assert_not_called()
            npu_binding.target_route.return_value = TargetRoute.GENERIC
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
            with self.assertRaisesRegex(RuntimeError, "address changed"):
                backend.replay(shape_key, batch)
            self.assertEqual(npu.call_count, 1)
            npu_binding.runtime.capture_target_graph.assert_called_once()

    def test_verify_switches_between_megakernel_variants_before_replay(self):
        backend = _new_backend()
        backend._device_module = Mock()
        backend._sessions = {}
        backend._short_verify_sessions = {}
        bridge = Mock(short_verify=True, index_topk=2048)
        npu_binding = backend.npu_binding = Binding(
            "target", "native", 7, bridge, shape_ok=lambda batch, steps: True
        )
        npu_binding.hit = Mock()
        npu_binding.runtime = Mock()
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
        npu_binding.runtime.capture_target_graph.side_effect = [[generic], [short]]
        key = object()
        identity_vote = Mock(side_effect=lambda route: route)

        with (
            patch.object(graph, "agree_target_route", identity_vote),
            patch.object(graph.NPUCudaGraphBackend, "capture_one") as capture,
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="host") as host,
            patch.object(graph, "get_forward_context"),
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch.object(
                backend, "_capture_unit", side_effect=lambda build, role: build()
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

            batch.seq_lens_cpu = [2041]
            self.assertEqual(backend.replay(key, batch).next_token_logits.sum().item(), 16)
            generic.update.assert_called_once_with(
                generic_info, batch.input_ids, batch.positions
            )
            generic.replay.assert_called_once()
            host.assert_not_called()

            batch.seq_lens_cpu = [2039]
            # A peer declining the short graph removes it from every rank.
            # The generic graph stays available and needs no per-step vote.
            with patch.object(graph, "all_admit", return_value=False), patch.object(
                backend, "_capture_unit", return_value=None,
            ):
                backend._capture_session(key, batch, short=True)
            self.assertNotIn(key, backend._short_verify_sessions)
            backend.replay(key, batch)
            identity_vote.assert_called_once()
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
        for size in (1, 2, 3, 4):
            cfg.max_running_requests = size
            self.assertEqual(linear_config_failures(cfg), [])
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
            declined = prepare_target(runner, cfg)
        self.assertFalse(declined.expected)
        self.assertIn("decode.backend='disabled'", declined.reason)
        self.assertIn("request ids are virtual", declined.reason)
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
        from sgl_npu_mega.integration.policy import mk_draft_enabled
        from sgl_npu_mega.models.glm52.spec import prepare_nextn

        self.addCleanup(draft_mode.cache_clear)
        self.addCleanup(mk_draft_enabled.cache_clear)
        runner = NS(physical_slots=True)
        cfg = _accepted_cfg()
        with patch.dict(os.environ, {}, clear=True):
            draft_mode.cache_clear()
            mk_draft_enabled.cache_clear()
            declined = prepare_nextn(runner, cfg)
        self.assertTrue(declined.expected)
        self.assertIn("MK does not run the draft model", declined.reason)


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
