import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert, torch_npu: {exc}") from exc

from sgl_npu_mega.integration.binding import (
    TargetRoute,
    agree_target_route,
    all_admit,
)


def _check_pd_stepwise_admission(rank):
    """A stale handoff on one peer declines the whole round, not the next one."""
    from unittest.mock import Mock
    from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime

    request = SimpleNamespace(retraction_count=1, npu_draft_kv_generation=rank)
    batch = SimpleNamespace(
        batch_size=1, seq_lens_cpu=[3], forward_mode=SimpleNamespace(is_decode=lambda: True)
    )
    binding = SimpleNamespace(
        draft_mode="stepwise", pd_decode=True, vote_mode="always", steps=3,
        constraints=SimpleNamespace(max_window=128),
        bridge=SimpleNamespace(supports_batch_layout=lambda *a, **kw: True),
    )
    runner = SimpleNamespace(
        backend=SimpleNamespace(get_draft_step_graph=Mock(return_value=object())),
        can_run_graph=lambda _: True,
        draft_attn_backend=Mock(),
        capture_bs=[1],
        _make_graph_key=lambda size, **kwargs: size,
        _sampling_variant=lambda _: None,
        _resolve_attention_variant=lambda *_: None,
    )
    worker = SimpleNamespace(
        draft=lambda _: runner.can_run_graph(batch),
        draft_runner=Mock(), draft_forward=Mock(),
    )
    NpuEagleDraftRuntime(worker, binding).bind_draft_graphs(runner)
    scheduled = SimpleNamespace(reqs=[request])
    assert worker.draft(scheduled)
    assert not hasattr(batch, "_npu_mk_draft_step")
    request.npu_draft_kv_generation = 1
    assert not worker.draft(scheduled)
    assert callable(batch._npu_mk_draft_step)


def vote(rank, path):
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=2
    )
    try:
        parallel = SimpleNamespace(tp_group=SimpleNamespace(cpu_group=dist.group.WORLD))
        with patch(
            "sgl_npu_mega.integration.routing.get_parallel", return_value=parallel
        ):
            assert all_admit(True)
            assert not all_admit(rank == 0)
            _check_pd_stepwise_admission(rank)
            with torch.device("meta"):
                assert all_admit(True)
                assert agree_target_route(TargetRoute.SHORT) == TargetRoute.SHORT
                local = TargetRoute.SHORT if rank == 0 else TargetRoute.GENERIC
                assert agree_target_route(local) == TargetRoute.GENERIC
                local = TargetRoute.GENERIC if rank == 0 else TargetRoute.HOST
                assert agree_target_route(local) == TargetRoute.HOST

            # A locally valid capture must still be discarded when a peer
            # rejects it. Both the new and old cached Session are released.
            from unittest.mock import Mock
            from sgl_npu_mega.integration.graph_backend import MegaGraphBackend
            from sgl_npu_mega.models.glm52.sglang_bridge import Glm52PackedDecodeBridge

            backend = object.__new__(MegaGraphBackend)
            backend._device_module = Mock()
            scratch = torch.arange(128, 256)
            allocator = Mock(page_size=128)
            allocator.alloc.return_value = scratch
            backend._decode_runner = SimpleNamespace(
                model_runner=SimpleNamespace(token_to_kv_pool_allocator=allocator)
            )
            previous = Mock()
            backend._sessions = {"shape": previous}
            backend._short_sessions = {}
            bridge = Glm52PackedDecodeBridge(SimpleNamespace(config=SimpleNamespace()))
            bridge.replay = Mock()
            backend.npu_binding = SimpleNamespace(
                role="target", steps=7, runtime=Mock(), hit=Mock(), bridge=bridge
            )
            candidate = Mock() if rank == 0 else None
            backend._capture_unit = lambda build, role: candidate
            bridge.build_target_verify = lambda *args, **kwargs: SimpleNamespace(
                info=SimpleNamespace(block_tables=torch.zeros(1, 4)),
                ids=torch.zeros(8, dtype=torch.int64),
                positions=torch.arange(8),
            )
            batch = SimpleNamespace(
                batch_size=1,
                req_pool_indices=torch.zeros(1, dtype=torch.int64),
                positions=torch.arange(8), input_ids=torch.zeros(8, dtype=torch.int64),
                out_cache_loc=torch.arange(8),
                forward_mode=SimpleNamespace(is_target_verify=lambda: True),
            )
            backend._capture_session("shape", batch)
            assert backend._sessions == {}
            previous.runtime.close.assert_called_once()
            if candidate is not None:
                candidate.runtime.close.assert_called_once()
                candidate.runtime.warmup_static.assert_not_called()
            assert allocator.free.call_args.args[0] is scratch

            # Warmup itself runs only after every rank has a Session.
            warmed = Mock()
            backend._capture_unit = Mock(return_value=warmed)
            backend._capture_session("shape", batch)
            warmed.runtime.warmup_static.assert_called_once()
            assert backend._sessions["shape"] is warmed

            # One rank unable to obtain scratch pages leaves every rank on
            # the native path without attempting to capture or warm up.
            allocator.alloc.return_value = scratch if rank == 0 else None
            backend._capture_unit.reset_mock()
            backend._capture_session("shape", batch)
            backend._capture_unit.assert_not_called()
            assert backend._sessions == {}
            warmed.runtime.close.assert_called_once()

            # An allocation error on one rank fails every rank in one vote.
            allocator.free.reset_mock()
            if rank == 1:
                allocator.alloc.side_effect = ValueError("alloc failed")
            expected = "alloc failed" if rank == 1 else "failed on a TP rank"
            try:
                with MegaGraphBackend._borrow_capture_kv(backend, 1, 2):
                    raise AssertionError("borrow should not yield")
            except (ValueError, RuntimeError) as exc:
                assert expected in str(exc), exc
            if rank == 0:
                assert allocator.free.call_args.args[0] is scratch
    finally:
        dist.destroy_process_group()


class RankAdmission(unittest.TestCase):
    def test_tp_vote(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(vote, args=(str(Path(tmp) / "rendezvous"),), nprocs=2, join=True)
