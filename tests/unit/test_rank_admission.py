import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sgl_npu_mega.integration.binding import (
    TargetRoute,
    agree_target_route,
    all_admit,
)


def vote(rank, path):
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=2
    )
    try:
        parallel = SimpleNamespace(tp_group=SimpleNamespace(cpu_group=dist.group.WORLD))
        with patch(
            "sgl_npu_mega.integration.binding.get_parallel", return_value=parallel
        ):
            assert all_admit(True)
            assert not all_admit(rank == 0)
            with torch.device("meta"):
                assert all_admit(True)
                assert agree_target_route(TargetRoute.SHORT) == TargetRoute.SHORT
                local = TargetRoute.SHORT if rank == 0 else TargetRoute.GENERIC
                assert agree_target_route(local) == TargetRoute.GENERIC
                local = TargetRoute.GENERIC if rank == 0 else TargetRoute.HOST
                assert agree_target_route(local) == TargetRoute.HOST

            # A locally valid capture must still be discarded when a peer
            # rejects it. Both the new and old cached Session are released.
            # 本地录图成功但对端拒绝时，全体必须释放新旧 Session。
            from unittest.mock import Mock
            from sgl_npu_mega.integration.graph_backend import MegaGraphBackend

            backend = object.__new__(MegaGraphBackend)
            backend._device_module = Mock()
            previous = Mock()
            backend._sessions = {"shape": previous}
            backend._short_verify_sessions = {}
            backend.npu_binding = SimpleNamespace(role="target", runtime=Mock())
            candidate = Mock() if rank == 0 else None
            backend._capture_unit = lambda build, role: candidate
            backend._build_target_step = lambda *args, **kwargs: SimpleNamespace(
                info=SimpleNamespace(block_tables=torch.zeros(1, 4)),
                ids=torch.zeros(8, dtype=torch.int64),
                positions=torch.arange(8),
            )
            batch = SimpleNamespace(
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
    finally:
        dist.destroy_process_group()


class RankAdmission(unittest.TestCase):
    def test_tp_vote(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(vote, args=(str(Path(tmp) / "rendezvous"),), nprocs=2, join=True)
