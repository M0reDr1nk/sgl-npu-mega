import unittest
from types import SimpleNamespace

import torch

from sgl_npu_mega.integration.weights import _rank_local_weights


class TestWeights(unittest.TestCase):
    def test_live_and_released_kv_b(self):
        model = torch.nn.Module()
        model.config = SimpleNamespace(kv_lora_rank=3, qk_nope_head_dim=2, v_head_dim=1)
        model.layer = torch.nn.Module()
        attn = model.layer.self_attn = torch.nn.Module()
        attn.kv_b_proj = torch.nn.Linear(3, 6, bias=False, dtype=torch.bfloat16)
        weight = attn.kv_b_proj.weight
        name = "layer.self_attn.kv_b_proj.weight"
        self.assertEqual(_rank_local_weights(model)[name].data_ptr(), weight.data_ptr())
        expected = weight.detach().clone()
        k, v = expected.view(2, 3, 3).split((2, 1), 1)
        attn.w_kc, attn.w_vc = k, v.transpose(1, 2)
        weight.untyped_storage().resize_(0)
        torch.testing.assert_close(_rank_local_weights(model)[name], expected)
        attn.w_kc = k.clone()
        attn.w_kc.untyped_storage().resize_(0)
        with self.assertRaisesRegex(ValueError, "Unsupported postprocessed KV-B"):
            _rank_local_weights(model)
