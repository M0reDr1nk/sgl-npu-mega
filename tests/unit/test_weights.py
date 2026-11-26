import unittest
from types import SimpleNamespace

import torch

from sgl_npu_mega.models.glm52.build import _rank_local_weights


class TestWeights(unittest.TestCase):
    def test_live_and_released_kv_b(self):
        model = torch.nn.Module()
        model.config = SimpleNamespace(kv_lora_rank=3, qk_nope_head_dim=2, v_head_dim=1)
        model.layer = torch.nn.Module()
        attn = model.layer.self_attn = torch.nn.Module()
        attn.kv_b_proj = torch.nn.Linear(3, 6, bias=False, dtype=torch.bfloat16)
        weight = attn.kv_b_proj.weight
        name = "layer.self_attn.kv_b_proj.weight"
        live, host_owned = _rank_local_weights(model)
        self.assertEqual(live[name].data_ptr(), weight.data_ptr())
        # A live host weight must be reported as host-owned so the runtime
        # never releases the storage SGLang still serves prefill from.
        self.assertIn(weight.untyped_storage().data_ptr(), host_owned)
        expected = weight.detach().clone()
        k, v = expected.view(2, 3, 3).split((2, 1), 1)
        attn.w_kc, attn.w_vc = k, v.transpose(1, 2)
        weight.untyped_storage().resize_(0)
        rebuilt, host_owned = _rank_local_weights(model)
        torch.testing.assert_close(rebuilt[name], expected)
        # Rebuilt here, so this storage belongs to the runtime.
        self.assertNotIn(rebuilt[name].untyped_storage().data_ptr(), host_owned)
        attn.w_kc = k.clone()
        attn.w_kc.untyped_storage().resize_(0)
        with self.assertRaisesRegex(ValueError, "Unsupported postprocessed KV-B"):
            _rank_local_weights(model)
