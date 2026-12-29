"""Session replay warmup, scratch-KV staging, serving prewarm, and graph ownership tests."""

import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

try:  # host / NPU-only dependencies: the CPU unit gate must skip, not fail
    import sglang  # noqa: F401
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires sglang, bladert, torch_npu: {exc}") from exc

from sgl_npu_mega.integration import graph_backend as graph
from sgl_npu_mega.integration.routing import TargetRoute
from sgl_npu_mega.models.glm52 import sglang_bridge
from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo


def _warmup_backend(slots=None):
    backend = graph.MegaGraphBackend.__new__(graph.MegaGraphBackend)
    backend.npu_binding = NS(role="target", draft_mode="fused", steps=5, bridge=Mock(), hit=Mock())
    backend._device_module = Mock()
    if slots is None:
        backend._decode_runner = NS(eagle_worker=Mock())
        return backend
    allocator = Mock(page_size=128)
    allocator.alloc.return_value = slots
    backend._decode_runner = NS(model_runner=NS(token_to_kv_pool_allocator=allocator))
    return backend, allocator


class SessionWarmupTests(unittest.TestCase):
    def setUp(self):
        for name in ("SGLANG_NPU_MK_SESSION_WARMUP", "SGLANG_NPU_MK_SESSION_WARMUP_COUNT"):
            self.addCleanup(lambda n=name: os.environ.pop(n, None))
        os.environ["SGLANG_NPU_MK_SESSION_WARMUP"] = "1"

    def test_warm_session_env_count_sync_and_failure_propagation(self):
        backend, unit, batch = _warmup_backend(), Mock(), Mock()
        backend._warm_session(unit, batch, mode="target_verify", variant=TargetRoute.GENERIC, shape_key="k")
        replay = backend.npu_binding.bridge.replay
        replay.assert_called_once()
        self.assertIs(replay.call_args.args[0], unit)
        self.assertIs(replay.call_args.args[1], batch)
        self.assertEqual(replay.call_args.kwargs["mode"], "target_verify")
        self.assertNotIn("worker", replay.call_args.kwargs)
        backend._device_module.synchronize.assert_called_once()

        os.environ["SGLANG_NPU_MK_SESSION_WARMUP"] = "0"
        replay.reset_mock()
        backend._warm_session(unit, batch, mode="target_verify", variant=TargetRoute.GENERIC, shape_key="k")
        replay.assert_not_called()

        os.environ["SGLANG_NPU_MK_SESSION_WARMUP"] = "1"
        os.environ["SGLANG_NPU_MK_SESSION_WARMUP_COUNT"] = "3"
        backend._warm_session(unit, batch, mode="draft_decode", variant=TargetRoute.SHORT, shape_key="k")
        self.assertEqual(replay.call_count, 3)

        replay.reset_mock()
        replay.side_effect = RuntimeError("boom")
        with self.assertRaisesRegex(RuntimeError, "boom"):
            backend._warm_session(unit, batch, mode="target_verify", variant=TargetRoute.GENERIC, shape_key="k")
        self.assertEqual(replay.call_count, 1)

    def test_forward_context_used_only_for_draft_with_attn_backends(self):
        for role, attn, expected in (
            ("nextn", [Mock()], ["enter", "replay", "exit"]),
            ("nextn", [], ["replay"]),
            ("target", [], ["replay"]),
        ):
            with self.subTest(role=role, has_attn=bool(attn)):
                backend = _warmup_backend()
                backend.npu_binding.role = role
                if role == "nextn":
                    backend._decode_runner.draft_attn_backend = NS(attn_backends=attn)
                events = []
                backend.npu_binding.bridge.replay.side_effect = lambda *a, **k: events.append("replay")

                @contextmanager
                def fake_ctx(_ctx, forward_batch=None):
                    events.append("enter")
                    yield
                    events.append("exit")

                with patch.object(graph, "forward_context", fake_ctx):
                    backend._warm_session(
                        Mock(), Mock(),
                        mode="draft_decode" if role == "nextn" else "target_verify",
                        variant=TargetRoute.GENERIC, shape_key="k",
                    )
                self.assertEqual(events, expected)

    def test_capture_session_replays_before_scratch_kv_release_and_closes_on_error(self):
        backend = _warmup_backend()
        backend._borrow_capture_kv = False
        backend._sessions, backend._short_sessions, backend._step_sessions = {}, {}, {}
        unit = Mock()
        backend._make_session_recorder = Mock(return_value="build")
        backend._capture_unit = Mock(return_value=unit)
        events = []

        @contextmanager
        def stage(batch, **_):
            events.append("open")
            try:
                yield batch
            finally:
                events.append("close")

        backend.npu_binding.bridge.stage_capture_batch = stage
        backend.npu_binding.bridge.replay.side_effect = lambda *a, **k: events.append("replay")
        with patch.object(graph, "all_admit", return_value=True):
            backend._capture_session("k", Mock())
            self.assertEqual(events, ["open", "replay", "close"])
            self.assertIs(backend._sessions["k"], unit)

            failed = Mock()
            backend._capture_unit.return_value = failed
            backend.npu_binding.bridge.replay.side_effect = RuntimeError("boom")
            with self.assertRaisesRegex(RuntimeError, "boom"):
                backend._capture_session("failed", Mock())
            failed.runtime.close.assert_called_once()
            self.assertNotIn("failed", backend._sessions)
            self.assertEqual(events[-2:], ["open", "close"])


class ScratchStagingAndPrewarmTests(unittest.TestCase):
    def test_draft_and_target_warmup_borrow_distinct_pages_and_restore_table(self):
        for mode, width in (("draft_decode_step", 1), ("draft_decode", 3)):
            with self.subTest(mode=mode):
                slots = torch.arange(128, 384)
                backend, allocator = _warmup_backend(slots)
                bridge = sglang_bridge.NextNBridge(NS(config=NS()))
                bridge.clear_warmup_prefix = Mock()
                batch = NS(
                    batch_size=2, positions=torch.tensor([200, 300]),
                    req_pool_indices=torch.tensor([41, 73]), out_cache_loc=torch.arange(6),
                )
                order = Mock()
                order.attach_mock(backend._device_module.synchronize, "sync")
                order.attach_mock(allocator.free, "free")
                with (
                    patch.object(graph, "all_admit", side_effect=bool),
                    patch.object(sglang_bridge, "get_req_to_token_pool", return_value=NS(req_to_token="live")),
                ):
                    with bridge.stage_capture_batch(batch, mode=mode, steps=3, borrow_kv=backend._borrow_capture_kv) as p:
                        self.assertEqual(p.positions.tolist(), [1, 1])
                        self.assertEqual(p.req_pool_indices.tolist(), [0, 1])
                        self.assertEqual(p.out_cache_loc.tolist(), [*range(129, 129 + width), *range(257, 257 + width)])
                        self.assertEqual(bridge.clear_warmup_prefix.call_args.args[0].tolist(), [128, 256])
                        allocator.free.assert_not_called()
                    self.assertEqual(sglang_bridge._request_table(), "live")
                self.assertEqual([c[0] for c in order.mock_calls], ["sync", "free"])
                self.assertIs(allocator.free.call_args.args[0], slots)

        for size, width in ((1, 1), (2, 8), (4, 8)):
            with self.subTest(size=size, width=width):
                slots = torch.arange(128, (size + 1) * 128)
                backend, allocator = _warmup_backend(slots)
                bridge = sglang_bridge.Glm52PackedDecodeBridge(NS(config=NS()))
                batch = NS(
                    batch_size=size, input_ids=torch.zeros(size * width, dtype=torch.long),
                    positions=torch.zeros(size * width, dtype=torch.long),
                    req_pool_indices=torch.zeros(size, dtype=torch.int32),
                    out_cache_loc=torch.zeros(size * width, dtype=torch.long),
                )
                with patch.object(graph, "all_admit", side_effect=bool):
                    with bridge.stage_capture_batch(
                        batch, mode="target_verify" if width > 1 else "target_decode",
                        steps=7, borrow_kv=backend._borrow_capture_kv,
                    ) as p:
                        self.assertEqual(p.positions.tolist(), list(range(width)) * size)
                        self.assertTrue(torch.equal(p.out_cache_loc, sglang_bridge._request_table()[:, :width].flatten()))
                        self.assertFalse(batch.out_cache_loc.any())
                allocator.alloc.assert_called_once_with(size * 128)

        # Peer decline returns scratch immediately; clear_warmup_prefix only touches allocated rows.
        # Develop votes twice: first that every rank allocated without error,
        # then that every rank actually received slots.
        slots = torch.arange(128, 256)
        backend, allocator = _warmup_backend(slots)
        with patch.object(graph, "all_admit", side_effect=[True, False]):
            with backend._borrow_capture_kv(1, 2) as table:
                self.assertIsNone(table)
        self.assertIs(allocator.free.call_args.args[0], slots)

        keys, index, scale = torch.ones(4, 2, 1, 4, dtype=torch.uint8), torch.ones(8, 4, dtype=torch.uint8), torch.full((8, 1), 3.0)
        sglang_bridge.NextNBridge.clear_warmup_prefix(
            NS(_shared_cache=NS(k_cache=[keys], index_k_buffer=[index], index_k_scale_buffer=[scale])),
            torch.tensor([2, 6]),
        )
        for row in range(8):
            init = row in (2, 6)
            self.assertEqual(keys.flatten(0, 1)[row].sum().item(), 0 if init else 4)
            self.assertEqual(index[row].sum().item(), 0 if init else 4)
            self.assertEqual(scale[row].item(), 1 if init else 3)

    def test_serving_staging_prewarm_slot_dtypes(self):
        calls = []
        fake_target = NS(_target_inputs=lambda b, ids, mode, var: calls.append((mode, var, ids.dtype, b.out_cache_loc.dtype)))
        for mode, var, dtype in (
            ("target_verify", TargetRoute.GENERIC, torch.int64),
            ("target_verify", TargetRoute.SHORT, torch.int64),
            ("target_decode", TargetRoute.GENERIC, torch.int32),
        ):
            slots = torch.zeros(5 if mode == "target_verify" else 1, dtype=torch.int32)
            batch = NS(input_ids=slots.long(), out_cache_loc=slots)
            sglang_bridge.Glm52PackedDecodeBridge.prewarm_serving_staging(fake_target, batch, mode=mode, variant=var, steps=4)
            self.assertEqual(calls.pop(), (mode, var, torch.int64, dtype))
            self.assertIs(batch.out_cache_loc, slots)

        spec = NS(topk_index=torch.zeros(4, 1, dtype=torch.int64), hidden_states=torch.zeros(4, 8, dtype=torch.bfloat16))
        slots = torch.zeros(20, dtype=torch.int32)
        batch = NS(spec_info=spec, batch_size=4, out_cache_loc=slots)
        fake_nextn = NS(
            draft_round_inputs=lambda b, ids, h, *, steps, short, bind_output: calls.append((steps, short, bind_output, b.out_cache_loc.dtype)),
            _draft_step_inputs=lambda b, ids, h, s: calls.append((tuple(s.shape), s.dtype)),
        )
        sglang_bridge.NextNBridge.prewarm_serving_staging(fake_nextn, batch, mode="draft_decode", variant=TargetRoute.SHORT, steps=5)
        sglang_bridge.NextNBridge.prewarm_serving_staging(fake_nextn, batch, mode="draft_decode_step", variant=TargetRoute.GENERIC, steps=5)
        self.assertEqual(calls, [(5, True, True, torch.int64), ((4,), torch.int64)])
        self.assertIs(batch.out_cache_loc, slots)


class GraphOwnershipTests(unittest.TestCase):
    def test_target_capture_group_and_mtp_staging_invariants(self):
        from sgl_npu_mega.integration.tensor_bind import AddressChangedError
        from sgl_npu_mega.models.glm52.glm5_2 import Glm52MegaKernel
        from sgl_npu_mega.models.glm52.glm5_2_mtp_graph import _MTPGraphStaging

        model = NS(_prepare_runtime_weights=Mock(), _record_target=Mock())
        cap = NS(nodes=[], has_nodes=Mock(side_effect=(False, True)))
        with patch("bladert.graph.compile.graph_unit.capture_units", side_effect=lambda rec, *a, **k: (rec(cap), rec(cap))):
            Glm52MegaKernel.capture_target_graph(model, Mock(), Mock(), Mock(), None)
        model._record_target.assert_called_once()

        x, kv = torch.tensor([4]), torch.zeros(2, 128, 1)
        info = ForwardBatchInfo(None, [kv], [], 2, torch.zeros(1, 128), x.clone(), x.clone(), x.clone(), 1, None)
        args = (info, x, x, x, x)
        staged = _MTPGraphStaging(*args, 1, [])
        self.assertEqual(staged.first_info().k_cache[0].data_ptr(), kv.data_ptr())
        slot_ptr = staged.first_info().slot_mapping.data_ptr()
        info.slot_mapping = torch.tensor([129])
        staged.sync_inputs(*args, [])
        self.assertEqual((staged.first_info().slot_mapping.item(), staged.first_info().slot_mapping.data_ptr()), (129, slot_ptr))
        direct = _MTPGraphStaging(*args, 1, [], bind_direct=True)
        with self.assertRaises(AddressChangedError):
            direct.sync_inputs(info, x.clone(), x, x, x, [])


if __name__ == "__main__":
    unittest.main()
