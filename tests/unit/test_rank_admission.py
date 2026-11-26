import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sglang.srt.kernel_plugins.npu.admission import all_admit


def vote(rank, path):
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=2
    )
    try:
        parallel = SimpleNamespace(tp_group=SimpleNamespace(cpu_group=dist.group.WORLD))
        with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
            assert all_admit(True)
            assert not all_admit(rank == 0)
            with torch.device("meta"):
                assert all_admit(True)
    finally:
        dist.destroy_process_group()


class RankAdmission(unittest.TestCase):
    def test_tp_vote(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(vote, args=(str(Path(tmp) / "rendezvous"),), nprocs=2, join=True)
