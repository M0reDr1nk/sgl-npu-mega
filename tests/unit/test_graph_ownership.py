import sys
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from blade.graph.cache.model import ModelCache, compute_graph_cache_key
from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo


class GraphOwnership(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch_npu") is not None, "requires GLM NPU imports")
    def test_target_graph_records_into_an_empty_group(self):
        from sgl_npu_mega.models.glm52.glm5_2 import Glm52MegaKernel

        model = NS(_prepare_runtime_weights=Mock(), _record_target=Mock())
        cap = NS(nodes=[], node_groups=Mock(side_effect=([[]], [[object()]])))

        def capture(record, *args, **kwargs):
            record(cap)
            record(cap)

        with patch("blade.graph.compile.graph_unit.capture_units", side_effect=capture):
            Glm52MegaKernel.capture_target_graph(model, Mock(), Mock(), Mock(), None)

        model._record_target.assert_called_once()

    def test_cache_eviction_releases_side_state(self):
        cache = ModelCache(capacity=2)
        evicted = []
        cache.set_evict_callback(evicted.append)
        a, b, c = [
            compute_graph_cache_key(None, batch_size=1, seq_len=n) for n in (1, 7, 8)
        ]
        cache.pin(a.hash())
        for key in (a, b, c):
            cache.insert_graph(key, [key.seq_len])
        self.assertEqual(cache.get_graph(a), [1])
        self.assertIsNone(cache.get_graph(b))
        self.assertEqual(evicted, [b.hash()])
        cache.clear()
        self.assertCountEqual(evicted, [a.hash(), b.hash(), c.hash()])

    def test_graph_staging_preserves_kv_and_refreshes_slots(self):
        with (
            patch.dict(
                sys.modules,
                {
                    "torch_npu": NS(),
                    "sgl_npu_mega.models.glm52.glm5_2_layer": NS(
                        Glm52DecoderLayer=torch.nn.Module
                    ),
                },
            )
            if find_spec("torch_npu") is None
            else nullcontext()
        ):
            from sgl_npu_mega.models.glm52.glm5_2_mtp_graph import (
                _MTPGraphStaging,
                _StagingAddressChanged,
            )
        x = torch.tensor([4])
        kv = torch.zeros(2, 128, 1)
        info = ForwardBatchInfo(
            None,
            [kv],
            [],
            2,
            torch.zeros(1, 128),
            x.clone(),
            x.clone(),
            x.clone(),
            1,
            None,
        )
        args = (info, x, x, x, x)
        staged = _MTPGraphStaging(*args, 1, [])
        self.assertEqual(staged.first_info().k_cache[0].data_ptr(), kv.data_ptr())
        slot_address = staged.first_info().slot_mapping.data_ptr()
        info.slot_mapping = torch.tensor([129])
        staged.sync_inputs(*args, [])
        self.assertEqual(staged.first_info().slot_mapping.item(), 129)
        self.assertEqual(staged.first_info().slot_mapping.data_ptr(), slot_address)
        direct = _MTPGraphStaging(*args, 1, [], bind_direct=True)
        with self.assertRaises(_StagingAddressChanged):
            direct.sync_inputs(info, x.clone(), x, x, x, [])

    def test_prewarm_update_copies_inputs_and_rejects_pool_move(self):
        from sgl_npu_mega.models.glm52.prewarm import _make_prewarm_update

        bound_ids = torch.zeros(1, dtype=torch.int32)
        bound_positions = torch.zeros(1, dtype=torch.int64)
        pool = torch.zeros(2)
        update = _make_prewarm_update(
            {"input_ids": bound_ids, "positions": bound_positions},
            {"k_cache": pool.data_ptr()},
            [pool],
        )
        info = NS(k_cache=pool)
        update(info, torch.tensor([9], dtype=torch.int32), bound_positions)
        self.assertEqual(bound_ids.item(), 9)
        info.k_cache = torch.zeros(2)
        with self.assertRaises(RuntimeError):
            update(info, bound_ids, bound_positions)
