"""MegaGraphBackend: capture admission, replay routing, output copies, and prepare gates."""

import inspect
import os
import pathlib
import unittest
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import sglang  # noqa: F401
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires sglang, bladert, torch_npu: {exc}") from exc

import torch
from sglang.srt.model_executor.runner.shape_key import ShapeKey

from tests.unit._fixtures import make_server_cfg as _accepted_cfg
from sgl_npu_mega.integration import graph_backend as graph
from sgl_npu_mega.integration.binding import Binding, ModelBridge, TargetRoute
from sgl_npu_mega.integration.policy import draft_mode
from sgl_npu_mega.integration.supported_models import GLM52
from sgl_npu_mega.models.glm52.sglang_bridge import Glm52PackedDecodeBridge, NextNBridge


def _new_backend():
    backend = object.__new__(graph.MegaGraphBackend)
    backend._sessions, backend._short_sessions, backend._step_sessions = {}, {}, {}
    backend._output_copies, backend._graphs, backend._outputs = {}, {}, {}
    backend._tp_group, backend._device_module = Mock(), Mock()
    return backend


def _capture_bridge(bridge_type=Glm52PackedDecodeBridge):
    bridge = bridge_type(NS(config=NS()))
    bridge.stage_capture_batch = Mock(side_effect=lambda batch, **_: nullcontext(batch))
    return bridge


def _draft_seed_batch():
    seed = NS(topk_index=torch.tensor([[19]]), hidden_states=torch.ones(1, 4))
    return seed, NS(
        batch_size=1, req_pool_indices=torch.tensor([0]), spec_info=seed,
        positions=torch.tensor([128]), out_cache_loc=torch.arange(7), input_ids=torch.tensor([19]),
    )


class CaptureBackendTests(unittest.TestCase):
    def setUp(self):
        # Capture-time replay warmup is covered in test_graph_warmup.py.
        os.environ["SGLANG_NPU_MK_SESSION_WARMUP"] = "0"
        self.addCleanup(os.environ.pop, "SGLANG_NPU_MK_SESSION_WARMUP", None)
        for name in ("agree_target_route", "agree_capture_kv", "all_admit"):
            p = patch.object(graph, name, side_effect=lambda v: v)
            p.start()
            self.addCleanup(p.stop)

    def _set_target_runner(self, backend):
        stock = Mock(return_value="native forward")
        backend._decode_runner = NS(model_runner=NS(model=NS(forward=stock)), bs=1)
        return stock

    def test_plugin_capture_hooks_match_host_arity_and_cleanup(self):
        shape_key, batch = object(), NS(batch_size=1)
        for role, attr, host_call in (
            ("target", "capture_head_hooks", lambda r: (r, batch)),
            ("nextn", "capture_tail_hooks", lambda r: (r, "out", batch, 8)),
        ):
            with self.subTest(role=role):
                backend = _new_backend()
                backend._capture_session = Mock()
                backend.npu_binding = Mock(role=role, draft_mode="fused")
                backend.npu_binding.target_route.return_value = TargetRoute.GENERIC
                backend.npu_binding.bridge.supports_batch_layout.return_value = True
                backend.npu_binding.bridge.can_use_short_context.return_value = False
                hooks, installed = [], []
                runner = backend._decode_runner = NS(model_runner=NS(**{attr: hooks}))

                def capture_native(key, fn, _in, _post):
                    installed.append(hooks[-1])
                    params = inspect.signature(hooks[-1]).parameters
                    self.assertEqual(len(params), len(host_call(None)))
                    self.assertTrue(all(p.default is inspect.Parameter.empty for p in params.values()))
                    fn()

                with patch.object(graph.NPUCudaGraphBackend, "capture_one", side_effect=capture_native):
                    backend.capture_one(shape_key, lambda: [h(*host_call(runner)) for h in hooks])
                self.assertEqual(hooks, [])
                self.assertEqual(backend._capture_session.call_args.args, (shape_key, batch))
                with self.assertRaises(TypeError):
                    installed[0](*host_call(runner), "extra")

    def test_no_blade_workspace_arena_configured(self):
        source = pathlib.Path(graph.__file__).read_text(encoding="utf-8")
        self.assertNotIn("workspace_arena", source)
        self.assertFalse(hasattr(_new_backend(), "_workspace_arena"))

    def test_draft_fused_captures_once_and_replays_fresh_inputs(self):
        backend = _new_backend()
        existing = Mock()
        hooks = [existing]
        runner = backend._decode_runner = NS(
            model_runner=NS(capture_tail_hooks=hooks),
            draft_attn_backend=NS(attn_backends=[object()]),
            eagle_worker=NS(
                _topk1_parents_prealloc=torch.zeros(1, 6),
                _topk1_score_indices_prealloc=torch.arange(7).view(1, 7),
            ),
            raw_bs=1,
        )
        npu_binding = backend.npu_binding = Mock(role="nextn", steps=7, draft_mode="fused", bridge=_capture_bridge(NextNBridge))
        npu_binding.bridge.short_verify = False
        _, batch = _draft_seed_batch()
        infos = [NS(block_tables=torch.zeros(1, 128)) for _ in range(6)]
        draft_tokens = torch.zeros(7, 1, dtype=torch.int32)
        npu_binding.bridge.suffix = Mock(
            side_effect=lambda b, ids, pos, h, slots, *, short=False: (
                NS(info=infos[0], ids=ids, positions=pos, hidden=h, draft_tokens=draft_tokens), tuple(infos[1:])
            )
        )
        k1, k2 = ShapeKey(1), ShapeKey(1, attention_variant="other")
        first, second, short = (
            Mock(outputs=NS(token_ids=torch.arange(o, o + 7).reshape(1, 7))) for o in (1, 0, 2)
        )
        npu_binding.runtime.capture_suffix_graph.side_effect = [first, second, short]

        def capture_native(key, fn, _in, _post):
            before = npu_binding.runtime.capture_suffix_graph.call_count
            for _ in range(3):
                fn()
            self.assertEqual(npu_binding.runtime.capture_suffix_graph.call_count, before)
            backend._graphs[key] = object()

        with (
            patch.object(graph.NPUCudaGraphBackend, "capture_one", side_effect=capture_native) as native,
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch("sgl_npu_mega.integration.policy.open_native_capture", side_effect=lambda: nullcontext(NS(rejected=False, segments=tuple))),
        ):
            backend.capture_one(k1, Mock(), batch)
            npu_binding.bridge.short_verify = True
            backend.capture_one(k2, lambda: [h(runner, None, batch, 1) for h in hooks])
            backend.capture_one("native-only", Mock())
            self.assertEqual(hooks, [existing])
            self.assertIsNone(backend.get_draft_graph("native-only"))
            with self.assertRaisesRegex(RuntimeError, "native capture failed"):
                backend.capture_one("failed", Mock(side_effect=RuntimeError("native capture failed")))
            for key, unit in ((k1, first), (k2, second), (k2, short)):
                batch._npu_mk_draft_graph = (backend, key, unit)
                parents, scores, tokens, probs = backend.replay(key, batch)
                self.assertIsNone(probs)
                self.assertEqual(parents.data_ptr(), runner.eagle_worker._topk1_parents_prealloc.data_ptr())
                self.assertEqual(scores.data_ptr(), runner.eagle_worker._topk1_score_indices_prealloc.data_ptr())
                torch.testing.assert_close(tokens, unit.outputs.token_ids)
                self.assertNotEqual(tokens.data_ptr(), unit.outputs.token_ids.data_ptr())
        self.assertEqual(native.call_count, 4)
        self.assertIs(backend.get_draft_graph(k2, short=True), short)
        self.assertIs(npu_binding.runtime.capture_suffix_graph.call_args.kwargs["draft_output_buffer"], draft_tokens)
        self.assertNotIn("draft_output_buffer", second.update.call_args.kwargs)
        with patch.object(graph.NPUCudaGraphBackend, "cleanup", create=True):
            backend.cleanup()
        self.assertIsNone(backend.get_draft_graph(k1))

    def test_stepwise_draft_records_one_step_and_replays_it(self):
        backend = _new_backend()
        hooks = []
        runner = backend._decode_runner = NS(model_runner=NS(capture_tail_hooks=hooks), draft_attn_backend=NS(attn_backends=[object()]))
        npu_binding = backend.npu_binding = Mock(role="nextn", steps=7, draft_mode="stepwise", bridge=_capture_bridge(NextNBridge))
        npu_binding.bridge.short_verify = True
        seed, batch = _draft_seed_batch()
        step = NS(info=NS(block_tables=torch.ones(1, 128)), ids=batch.input_ids, positions=batch.positions, hidden=seed.hidden_states)
        npu_binding.bridge.suffix = Mock(return_value=(step, ()))
        unit = Mock(outputs=torch.ones(1, 4))
        npu_binding.runtime.capture_step_graph.return_value = unit
        step_batch = NS(**{**vars(batch), "out_cache_loc": batch.out_cache_loc[:1]})
        npu_binding.bridge.stage_capture_batch.side_effect = None
        npu_binding.bridge.stage_capture_batch.return_value = nullcontext(step_batch)
        shape_key = object()

        with (
            patch.object(graph.NPUCudaGraphBackend, "capture_one", side_effect=lambda k, fn, *_: (fn(), backend._graphs.__setitem__(k, object()))),
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch("sgl_npu_mega.integration.policy.open_native_capture", side_effect=lambda: nullcontext(NS(rejected=False, segments=tuple))),
        ):
            backend.capture_one(shape_key, lambda: [h(runner, None, batch, 1) for h in hooks])

        self.assertEqual((backend._sessions, backend._short_sessions), ({}, {}))
        self.assertIs(backend.get_draft_step_graph(shape_key), unit)
        self.assertEqual(tuple(npu_binding.bridge.suffix.call_args.args[-1].shape), (1, 1))
        self.assertEqual(set(npu_binding.runtime.capture_step_graph.call_args.kwargs), {"batch_info", "input_ids", "positions", "previous_hidden_states"})
        self.assertEqual(npu_binding.bridge.suffix.call_args.kwargs["phase"], "draft_step")
        unit.runtime.warmup_static.assert_called_once()
        unit.replay.assert_not_called()

        self.assertIs(backend.execute_draft_step(unit, step_batch), unit.outputs)
        self.assertEqual(npu_binding.bridge.suffix.call_args.args[-1].data_ptr(), step_batch.out_cache_loc.data_ptr())
        unit.replay.assert_called_once()
        with patch.object(graph.NPUCudaGraphBackend, "cleanup", create=True):
            backend.cleanup()
        self.assertIsNone(backend.get_draft_step_graph(shape_key))

    def test_stepwise_record_and_draft_output_buffer_zeroing(self):
        from sgl_npu_mega.integration.tensor_bind import AddressChangedError
        from sgl_npu_mega.models.glm52.glm5_2_mtp import Glm52MTPProposer
        from sgl_npu_mega.models.glm52.glm5_2_mtp_graph import Glm52MTPGraphRunner
        from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo

        ids, positions = torch.tensor([1, 2], dtype=torch.int32), torch.tensor([127, 255])
        hidden = torch.randn(2, 4, dtype=torch.bfloat16)
        recurrent = torch.ones_like(hidden)
        info = ForwardBatchInfo(
            None, [], [], 3, torch.tensor([[0, -1], [1, 2]], dtype=torch.int32),
            torch.tensor([[127], [255]]), torch.tensor([128, 256], dtype=torch.int32),
            torch.ones(2, dtype=torch.int32), 2, None, index_rope_positions=positions,
        )
        mtp = Mock(return_value=(hidden, recurrent, None))
        proposer = Glm52MTPProposer(mtp, Mock(return_value=hidden, global_vocab_size=8))
        runner = Glm52MTPGraphRunner(proposer, device_id=0)
        capture = Mock()
        with patch("bladert.graph.capture.current_capture", return_value=capture), patch.object(runner, "_build_recorded", return_value=Mock()):
            unit = runner.record_step(info, ids, positions, hidden)
        capture.retain_output.assert_called_once_with(recurrent)
        self.assertIs(unit.outputs, recurrent)
        self.assertFalse(mtp.call_args.kwargs["mask_position_zero"])
        with patch("sgl_npu_mega.integration.tensor_bind.copy_into") as copy:
            unit.update(batch_info=replace(info), input_ids=ids.view_as(ids), positions=positions, previous_hidden_states=hidden)
            copy.assert_not_called()
        with self.assertRaises(AddressChangedError):
            unit.update(batch_info=replace(info, slot_mapping=info.slot_mapping.clone()), input_ids=ids, positions=positions, previous_hidden_states=hidden)

        packed = torch.tensor([[3, 5], [-1153131333, 2147483647], [9999999, -42]], dtype=torch.int32)
        proposer.include_seed_in_output = True
        with patch.object(runner, "_capture", return_value=(Mock(), Mock())):
            runner._capture_graph_unit(
                first_batch_info=info, input_ids=packed[0].detach(), positions=positions,
                target_hidden_states=hidden, token_indices_to_sample=torch.arange(2),
                num_spec_steps=2, next_batch_infos=(info,), return_step_logits=False,
                bind_direct=True, tune_serving_capture=False, draft_output_buffer=packed,
            )
        self.assertEqual((packed[0].tolist(), packed[1:].tolist()), ([3, 5], [[0, 0], [0, 0]]))

    def test_padded_draft_replay_uses_megakernel_session_and_rejects_invalid_shapes(self):
        backend = _new_backend()
        backend.npu_binding = NS(role="nextn")
        backend._decode_runner = NS(raw_bs=1)
        key = ShapeKey(size=2)
        unit = Mock()
        batch = NS(batch_size=2, _npu_mk_draft_graph=(backend, key, unit))
        with (
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="native") as native,
            patch.object(backend, "_replay_fused_draft", return_value="mk") as fused,
        ):
            self.assertEqual(backend.replay(key, batch), "mk")
        native.assert_not_called()
        fused.assert_called_once_with(
            key, batch, unit, raw_batch_size=1, padded_batch_size=2
        )
        self.assertFalse(hasattr(batch, "_npu_mk_draft_graph"))

        # Mismatched padded batch_size or out-of-range raw_bs falls back to native.
        for raw_bs, batch_size in ((3, 2), (0, 2), (1, 1)):
            backend._decode_runner = NS(raw_bs=raw_bs)
            bad = NS(batch_size=batch_size, _npu_mk_draft_graph=(backend, key, unit))
            with (
                patch.object(graph.NPUCudaGraphBackend, "replay", return_value="native") as native,
                patch.object(backend, "_replay_fused_draft") as fused,
            ):
                self.assertEqual(backend.replay(key, bad), "native")
            native.assert_called_once_with(key, bad)
            fused.assert_not_called()
            self.assertFalse(hasattr(bad, "_npu_mk_draft_graph"))

    def test_padded_target_replay_forwards_padded_batch_size_and_rejects_ragged(self):
        backend = _new_backend()
        unit = Mock()
        key = ShapeKey(size=4)
        backend._sessions = {key: unit}
        backend.npu_binding = NS(
            role="target",
            target_route=Mock(return_value=TargetRoute.GENERIC),
        )
        backend._decode_runner = NS(bs=4, ragged_verify_mode=False)
        batch = NS(batch_size=3)
        with (
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="native") as native,
            patch.object(backend, "_replay_target", return_value="mk") as replay_target,
        ):
            self.assertEqual(backend.replay(key, batch), "mk")
        native.assert_not_called()
        replay_target.assert_called_once_with(
            key, batch, unit, variant=TargetRoute.GENERIC, padded_batch_size=4
        )

        # Ragged verify mode or live batch > padded bucket falls back to native.
        for runner_ns, live_bs in (
            (NS(bs=4, ragged_verify_mode=True), 3),
            (NS(bs=4, ragged_verify_mode=False), 5),
        ):
            backend._decode_runner = runner_ns
            backend.npu_binding.target_route = Mock(
                side_effect=lambda _b, *, generic_ready, short_ready: (
                    TargetRoute.GENERIC if generic_ready else TargetRoute.HOST
                )
            )
            bad = NS(batch_size=live_bs)
            with (
                patch.object(graph.NPUCudaGraphBackend, "replay", return_value="native") as native,
                patch.object(backend, "_replay_target") as replay_target,
            ):
                self.assertEqual(backend.replay(key, bad), "native")
            native.assert_called_once_with(key, bad)
            replay_target.assert_not_called()

    def test_serving_capture_shares_logits_staging(self):
        from sgl_npu_mega.models.glm52 import glm5_2_kernel as kernel

        runtime = object.__new__(kernel.Glm52MegaKernel)
        runtime.compute_lm_head, runtime._serving_outputs = True, True
        runtime.model = NS(model=Mock(return_value=torch.ones(1)), lm_head=Mock())
        cap = NS(retain_output=Mock(), try_bind_terminal_output=Mock(return_value=True))
        large, small = torch.ones(8, 4), torch.zeros(2, 4)
        with patch.object(kernel, "layer_scope", return_value=nullcontext()):
            runtime.model.lm_head.return_value = large
            runtime._record_target(cap, None, None, None, None, None)
            self.assertIs(runtime.outs, large)
            cap.retain_output.assert_called_with(large)
            runtime.model.lm_head.return_value = small
            runtime._record_target(cap, None, None, None, None, None)
            self.assertEqual((runtime.outs.data_ptr(), runtime.outs.shape), (large.data_ptr(), small.shape))
            cap.try_bind_terminal_output.return_value = False
            runtime._record_target(cap, None, None, None, None, None)
            self.assertIs(runtime.outs, small)
            cap.retain_output.assert_called_with(small)

    def test_cleanup_releases_draft_dispatch_even_when_closing_fails(self):
        backend = _new_backend()
        backend._decode_runner = object()
        runtime = backend._draft_runtime = Mock()
        backend._sessions[ShapeKey(size=1)] = Mock()
        backend._output_copies["logits"] = []
        with (patch.object(backend, "_close_unit", side_effect=RuntimeError("close")),
              patch.object(graph.NPUCudaGraphBackend, "cleanup") as host,
              self.assertRaisesRegex(RuntimeError, "close")):
            backend.cleanup()
        runtime.release_forward_dispatch.assert_called_once_with(backend._decode_runner, backend=backend)
        self.assertFalse(hasattr(backend, "_draft_runtime"))
        self.assertEqual(backend._output_copies, {})
        host.assert_called_once_with()

    def test_output_copies_and_captured_update(self):
        from sgl_npu_mega.models.glm52.model_args import bind_captured_update

        backend = _new_backend()
        src = torch.tensor([1, 2])
        c1 = backend._copy_output("logits", src)
        src.add_(2)
        c2 = backend._copy_output("logits", src)
        src.add_(2)
        c3 = backend._copy_output("logits", src)
        self.assertEqual((c1.tolist(), c2.tolist(), c3.tolist()), ([5, 6], [3, 4], [5, 6]))
        self.assertEqual(c3.data_ptr(), c1.data_ptr())
        self.assertNotEqual(c2.data_ptr(), c3.data_ptr())

        pool = torch.zeros(2, 4)
        bound = NS(kv_seq_len=torch.zeros(1, dtype=torch.int32), block_tables=torch.zeros(1, 4, dtype=torch.int32), k_cache=[pool])
        ids, pos = torch.zeros(2, dtype=torch.int64), torch.zeros(2, dtype=torch.int64)
        update = bind_captured_update(bound, ids, pos)
        update(NS(kv_seq_len=torch.tensor([3], dtype=torch.int32), block_tables=torch.tensor([[1, 2, 3, 4]], dtype=torch.int32), k_cache=[pool]), torch.tensor([7, 8]), torch.tensor([9, 10]))
        self.assertEqual((ids.tolist(), pos.tolist(), bound.kv_seq_len.tolist()), ([7, 8], [9, 10], [3]))
        with self.assertRaises(RuntimeError):
            update(NS(kv_seq_len=bound.kv_seq_len, block_tables=bound.block_tables, k_cache=[torch.zeros(2, 4)]), ids, pos)

    def test_stock_target_capture_and_model_bridge_interface(self):
        backend = _new_backend()
        existing = Mock()
        hooks = [existing]
        runner = backend._decode_runner = NS(model_runner=NS(capture_head_hooks=hooks))
        backend.npu_binding = Mock(role="target")
        backend._capture_session = Mock(side_effect=lambda k, b, *, short=False: (self.assertIn(k, backend._graphs), self.assertEqual(hooks, [existing])))
        with patch.object(graph.NPUCudaGraphBackend, "capture_one", side_effect=lambda k, fn, *_: ([fn() for _ in range(3)], backend._graphs.__setitem__(k, object()))):
            for key, route, expected in (
                (1, TargetRoute.GENERIC, [call(1, NS(batch_size=1))]),
                (2, TargetRoute.HOST, []),
                (4, TargetRoute.SHORT, [call(4, NS(batch_size=4), short=True), call(4, NS(batch_size=4))]),
            ):
                batch = NS(batch_size=key)
                backend.npu_binding.target_route.return_value = route
                backend.capture_one(key, lambda: [h(runner, batch) for h in hooks])
                self.assertEqual(backend._capture_session.call_args_list, expected)
                backend._capture_session.reset_mock()

        # Verify backend only calls ModelBridge protocol and enforces warmup -> sync -> free order.
        backend = _new_backend()
        self._set_target_runner(backend)
        scratch = torch.arange(128, 256)
        allocator = Mock(page_size=128)
        allocator.alloc.return_value = scratch
        backend._decode_runner.model_runner.token_to_kv_pool_allocator = allocator
        bridge = Mock(spec=ModelBridge)
        bridge.supports_batch_layout.return_value, bridge.can_use_short_context.return_value = True, False
        backend.npu_binding = Binding("target", "stepwise", 7, bridge, constraints=GLM52)
        backend.npu_binding.runtime, backend.npu_binding.hit = object(), Mock()
        unit = Mock()
        order = Mock()
        for obj, name in ((unit.runtime.warmup_static, "warmup"), (backend._device_module.synchronize, "sync"), (allocator.free, "free")):
            order.attach_mock(obj, name)

        @contextmanager
        def prepare_batch(b, *, mode, steps, borrow_kv):
            with borrow_kv(b.batch_size, 1):
                yield b

        bridge.stage_capture_batch.side_effect = prepare_batch
        bridge.make_capture_recorder.return_value = Mock(return_value=unit)
        bridge.replay.return_value = "model output"
        batch = NS(batch_size=1, forward_mode=NS(is_decode=lambda: True, is_target_verify=lambda: False),
                   input_ids=torch.tensor([1]), positions=torch.tensor([0]), out_cache_loc=torch.tensor([129]),
                   seq_lens_cpu=[1], sampling_info=NS(is_all_greedy=True), return_logprob=False)
        with (
            patch.object(graph.NPUCudaGraphBackend, "capture_one"),
            patch.object(graph, "get_forward_context"),
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch.object(backend, "_capture_unit", side_effect=lambda build, role: build()),
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="native") as native,
        ):
            backend.capture_one(ShapeKey(1), Mock(), batch)
            self.assertEqual(order.mock_calls, [call.warmup(), call.sync(), call.free(scratch)])
            self.assertEqual(backend.replay(ShapeKey(1), batch), "model output")
            self.assertEqual(backend.replay(ShapeKey(2), batch), "native")
            native.assert_called_once()

    def test_target_warmup_before_publish_and_short_generic_switching(self):
        for verify in (False, True):
            with self.subTest(verify=verify):
                backend = _new_backend()
                stock = self._set_target_runner(backend)
                npu_binding = backend.npu_binding = Mock(role="target", steps=7, bridge=_capture_bridge())
                npu_binding.target_route.return_value = TargetRoute.GENERIC
                width = 8 if verify else 1
                batch = NS(batch_size=1, forward_mode=NS(is_target_verify=lambda: verify, is_decode=lambda: not verify),
                           input_ids=torch.arange(width), positions=torch.arange(width),
                           out_cache_loc=torch.arange(width), req_pool_indices=torch.tensor([0]), input_embeds=None)
                build_fn = Mock(return_value=NS(info=NS(block_tables=torch.ones(1, 128)), ids=batch.input_ids, positions=batch.positions))
                setattr(npu_binding.bridge, "build_target_verify" if verify else "build", build_fn)
                unit = Mock(outputs=(torch.ones(width, 2), torch.ones(width, 3)))
                unit.runtime.warmup_static.side_effect = lambda: self.assertEqual(backend._sessions, {})
                npu_binding.runtime.capture_target_graph.return_value = [unit]
                key = object()
                with (
                    patch.object(graph.NPUCudaGraphBackend, "capture_one", side_effect=lambda k, *a, **kw: backend._graphs.__setitem__(k, Mock())),
                    patch.object(graph, "get_forward_context"),
                    patch.object(graph, "forward_context", return_value=nullcontext()),
                    patch("sgl_npu_mega.integration.policy.open_native_capture", side_effect=lambda: nullcontext(NS(rejected=False, segments=tuple))),
                    patch.object(graph.NPUCudaGraphBackend, "replay", return_value="npu"),
                ):
                    backend.capture_one(key, Mock(), batch)
                    npu_binding.target_route.return_value = TargetRoute.HOST
                    self.assertEqual(backend.replay(key, batch), "npu")
                    npu_binding.target_route.return_value = TargetRoute.GENERIC
                    first, second = backend.replay(key, batch), backend.replay(key, batch)
                    stock.assert_not_called()
                    unit.outputs[0].zero_()
                    self.assertEqual(first.next_token_logits.sum().item(), width * 2)
                    self.assertIsNone(first.hidden_states) if not verify else self.assertNotEqual(first.hidden_states.data_ptr(), second.hidden_states.data_ptr())
                    unit.replay.side_effect = RuntimeError("replay failed")
                    with self.assertRaisesRegex(RuntimeError, "replay failed"):
                        backend.replay(key, batch)

        # Verify short <-> generic switching, padded fallback, and peer decline dropping short session.
        backend = _new_backend()
        self._set_target_runner(backend)
        bridge = _capture_bridge()
        bridge.short_verify = True
        bridge.supports_batch_layout = Mock(return_value=True)
        npu_binding = backend.npu_binding = Binding("target", "stepwise", 7, bridge, constraints=GLM52)
        npu_binding.hit, npu_binding.runtime = Mock(), Mock()
        batch = NS(batch_size=1, forward_mode=NS(is_target_verify=lambda: True, is_decode=lambda: False),
                   seq_lens_cpu=[2039], input_ids=torch.arange(8), positions=torch.arange(8),
                   out_cache_loc=torch.arange(8), req_pool_indices=torch.tensor([0]),
                   sampling_info=NS(is_all_greedy=True), return_logprob=False)
        short_info, generic_info = NS(block_tables=torch.ones(1, 128)), NS(block_tables=torch.ones(1, 128))
        bridge.build_target_verify = Mock(side_effect=lambda b, ids, pos, *, short=False: NS(info=short_info if short else generic_info, ids=ids, positions=pos))
        generic, short = Mock(outputs=(torch.ones(8, 2), torch.ones(8, 3))), Mock(outputs=(torch.zeros(8, 2), torch.zeros(8, 3)))
        npu_binding.runtime.capture_target_graph.side_effect = [[short], [generic]]
        key = ShapeKey(size=1)
        with (
            patch.object(graph.NPUCudaGraphBackend, "capture_one"),
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="host") as host,
            patch.object(graph, "get_forward_context"),
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch.object(backend, "_capture_unit", side_effect=lambda build, role: build()),
        ):
            backend.capture_one(key, Mock(), batch)
            backend._decode_runner.bs = 2
            self.assertEqual(backend.replay(key, batch), "host")
            backend._decode_runner.bs = 1
            self.assertEqual(backend.replay(key, batch).next_token_logits.sum().item(), 0)
            batch.seq_lens_cpu = [2041]
            self.assertEqual(backend.replay(key, batch).next_token_logits.sum().item(), 16)
            batch.seq_lens_cpu = [2039]
            with patch.object(graph, "all_admit", return_value=False), patch.object(backend, "_capture_unit", return_value=None):
                backend._capture_session(key, batch, short=True)
            self.assertNotIn(key, backend._short_sessions)
            backend.replay(key, batch)
            self.assertEqual(generic.replay.call_count, 2)
            self.assertEqual(host.call_count, 1)

    def test_prepare_error_logging_declines_and_memory_saver(self):
        from sglang.kernels.plugin_kernels.npu.spec import Decline
        from sgl_npu_mega.integration import binding
        from sgl_npu_mega.models.glm52 import spec

        self.addCleanup(draft_mode.cache_clear)
        for role, fn in (("target", spec.prepare_target), ("nextn", spec.prepare_nextn)):
            err = RuntimeError("binding failed")
            with patch.object(spec, "open_role", side_effect=err), self.assertLogs(spec.__name__, level="ERROR") as logged, self.assertRaises(RuntimeError) as raised:
                fn(object(), object())
            self.assertIs(raised.exception, err)
            self.assertEqual(logged.records[0].getMessage(), f"[sgl_npu_mega] prepare_{role} failed")

        for backend_cfg, expect_backend_msg in ((NS(decode=NS(backend="disabled")), True), (None, False)):
            cfg = _accepted_cfg(cuda_graph_config=backend_cfg)
            with patch.dict(os.environ, {}, clear=True):
                draft_mode.cache_clear()
                declined = spec.prepare_target(NS(physical_slots=False), cfg)
            self.assertFalse(declined.expected)
            self.assertIn("request ids are virtual", declined.reason)
            self.assertEqual("decode.backend='disabled'" in declined.reason, expect_backend_msg)

        runner, bridge = NS(physical_slots=True, model=object(), token_to_kv_pool=object()), object()
        for prepare, mode, mem_saver in (
            (spec.prepare_target, "stepwise", True), (spec.prepare_nextn, "fused", True),
            (spec.prepare_nextn, "stepwise", True), (spec.prepare_target, "stepwise", False),
            (spec.prepare_nextn, "stepwise", False), (spec.prepare_nextn, "fused", False),
        ):
            cfg = _accepted_cfg(speculative_num_steps=7, enable_memory_saver=mem_saver)
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(binding, "draft_mode", return_value=mode),
                patch.object(binding, "mk_draft_enabled", return_value=True),
                patch.object(spec, "accept", return_value=([], bridge)) as accept,
            ):
                out = prepare(runner, cfg)
                if mem_saver:
                    self.assertIsInstance(out, Decline)
                    self.assertTrue(out.expected)
                    self.assertIn("--enable-memory-saver", out.reason)
                    accept.assert_not_called()
                else:
                    self.assertIsInstance(out, Binding)
                    accept.assert_called_once()


if __name__ == "__main__":
    unittest.main()
