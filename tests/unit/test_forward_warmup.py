from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from sgl_npu_mega.integration import forward, warmup
from sgl_npu_mega.models.glm52 import sglang_bridge


def test_model_forward_uses_only_the_selected_batch_and_restores_fallback():
    batch = NS(input_ids=object(), positions=object())
    other = NS(input_ids=object(), positions=object())
    stock = Mock(return_value="native")
    model = NS(forward=stock)
    forward.install_model_forward(model)

    def execute():
        assert model.forward(other.input_ids, other.positions, other) == "native"
        raise RuntimeError("BlockRT failed")

    with pytest.raises(RuntimeError, match="BlockRT failed"):
        forward.run_model_forward(model, batch, execute)
    assert model.forward(batch.input_ids, batch.positions, batch) == "native"
    assert stock.call_count == 2


def _backend(slots):
    allocator = Mock(page_size=128)
    allocator.alloc.return_value = slots
    runner = NS(model_runner=NS(token_to_kv_pool_allocator=allocator))
    binding = NS(steps=7, bridge=Mock())
    backend = NS(_decode_runner=runner, _device_module=Mock(), npu_binding=binding)
    return backend, allocator


def test_draft_warmup_has_distinct_pages_and_releases_them_after_device_work():
    slots = torch.arange(128, 384)
    backend, allocator = _backend(slots)
    batch = NS(
        batch_size=2,
        positions=torch.tensor([200, 300]),
        req_pool_indices=torch.tensor([41, 73]),
        out_cache_loc=torch.arange(14),
    )
    order = Mock()
    order.attach_mock(backend._device_module.synchronize, "synchronize")
    order.attach_mock(allocator.free, "free")
    with (
        patch.object(warmup, "all_admit", side_effect=lambda ready: ready),
        patch.object(
            sglang_bridge, "get_req_to_token_pool", return_value=NS(req_to_token="live")
        ),
    ):
        with warmup.warmup_batch(backend, batch, draft=True) as prepared:
            assert prepared.positions.tolist() == [1, 1]
            assert prepared.req_pool_indices.tolist() == [0, 1]
            assert prepared.out_cache_loc.tolist() == [
                *range(129, 136),
                *range(257, 264),
            ]
            assert sglang_bridge._request_table()[:, 0].tolist() == [128, 256]
            assert backend.npu_binding.bridge.clear_warmup_prefix.call_args.args[
                0
            ].tolist() == [128, 256]
            assert batch.req_pool_indices.tolist() == [41, 73]
            allocator.free.assert_not_called()
        assert sglang_bridge._request_table() == "live"
    assert [call[0] for call in order.mock_calls] == ["synchronize", "free"]
    assert allocator.free.call_args.args[0] is slots


def test_scratch_declined_by_peer_is_returned_without_preparing_a_batch():
    slots = torch.arange(128, 256)
    backend, allocator = _backend(slots)
    batch = NS(batch_size=1, input_ids=torch.arange(2))
    with patch.object(warmup, "all_admit", return_value=False):
        with warmup.warmup_batch(backend, batch, draft=False) as prepared:
            assert prepared is None
    assert allocator.free.call_args.args[0] is slots
    backend.npu_binding.bridge.clear_warmup_prefix.assert_not_called()


def test_nextn_prefix_initialization_only_touches_allocated_slots():
    keys = torch.ones(4, 2, 1, 4, dtype=torch.uint8)
    index = torch.ones(8, 4, dtype=torch.uint8)
    scale = torch.full((8, 1), 3.0)
    bridge = NS(
        _shared_cache=NS(
            k_cache=[keys], index_k_buffer=[index], index_k_scale_buffer=[scale]
        )
    )

    sglang_bridge.NextNBridge.clear_warmup_prefix(bridge, torch.tensor([2, 6]))

    for row in range(8):
        initialized = row in (2, 6)
        assert keys.flatten(0, 1)[row].sum().item() == (0 if initialized else 4)
        assert index[row].sum().item() == (0 if initialized else 4)
        assert scale[row].item() == (1 if initialized else 3)
