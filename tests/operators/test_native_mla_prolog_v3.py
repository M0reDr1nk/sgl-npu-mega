"""A5 parity checks for GLM-5.2 packed MLAPO and interleaved MLA preparation.

Run with the A5 environment loaded:
    python tests/operators/test_native_mla_prolog_v3.py
"""

from __future__ import annotations

import importlib.util
import os
import unittest
from types import SimpleNamespace as NS

import torch
from torch import nn


@unittest.skipUnless(importlib.util.find_spec("torch_npu"), "requires torch_npu and an A5")
class NativeMlaPrologV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch_npu
        from bladert.graph.capture import MegaCapture
        from bladert.graph.native import load_native
        from sgl_npu_mega.operators.native import TORCH_CAPTURE

        if not torch.npu.is_available():
            raise unittest.SkipTest("NPU unavailable")
        cls.device_id = int(os.environ.get("DEVICE_ID", "0"))
        torch.npu.set_device(cls.device_id)
        load_native()
        cls.npu = torch_npu
        cls.capture = MegaCapture
        cls.native_ops = TORCH_CAPTURE

    def _attention(self):
        from sgl_npu_mega.layers.layernorm import RMSNorm, RMSNormDynamicMxFp8
        from sgl_npu_mega.layers.linear import Linear
        from sgl_npu_mega.layers.quant_linear import NZMXFP8Linear
        from sgl_npu_mega.models.glm52.glm5_2_attention import Glm52Attention

        device = f"npu:{self.device_id}"
        attn = object.__new__(Glm52Attention)
        nn.Module.__init__(attn)
        attn.layer_id = 0
        attn.hidden_size = 6144
        attn.tp_size = 1
        attn.tp_rank = 0
        attn.world_size = 1
        attn.num_heads = 8
        attn.q_lora_rank = 2048
        attn.kv_lora_rank = 512
        attn.qk_head_dim = 256
        attn.qk_nope_head_dim = 192
        attn.qk_rope_head_dim = 64
        attn.v_head_dim = 256
        attn.kv_a_dim = 576
        attn.variance_epsilon = 1e-5
        attn.indexer = None
        attn._host_owned_storages = frozenset()

        attn.q_a_proj = NZMXFP8Linear(6144, 2048)
        attn.q_b_proj = NZMXFP8Linear(2048, 2048)
        attn.kv_a_proj_with_mqa = NZMXFP8Linear(6144, 576)
        attn.q_a_layernorm = RMSNormDynamicMxFp8(2048, dtype=torch.float32)
        attn.kv_a_layernorm = RMSNorm(512, 1e-5, dtype=torch.bfloat16)
        attn.kv_b_proj = Linear(512, 8 * (192 + 256))
        attn.to(device)

        with torch.no_grad():
            for projection in (attn.q_a_proj, attn.q_b_proj, attn.kv_a_proj_with_mqa):
                source = torch.randn(projection.weight.shape, dtype=torch.bfloat16, device=device) * 0.02
                weight, scale = self.npu.npu_dynamic_mx_quant(source, dst_type=torch.float8_e4m3fn)
                projection.weight.copy_(weight)
                projection.weight_scale.copy_(scale.reshape(projection.weight_scale.shape))
            attn.q_a_layernorm.weight.fill_(1.0)
            attn.kv_a_layernorm.weight.fill_(1.0)
            attn.kv_b_proj.weight.copy_(
                torch.randn(attn.kv_b_proj.weight.shape, dtype=torch.bfloat16, device=device) * 0.02
            )
            attn.preprocess_weights()
        return attn

    @staticmethod
    def _pool(cache):
        class Pool:
            dsa_kv_cache_store_c8 = True
            dtype = torch.float8_e4m3fn
            quant_block_size = 128
            kv_lora_rank = 512
            qk_rope_head_dim = 64
            kv_cache_dim = 656
            k_buffer = [cache]

            @staticmethod
            def _kv_local_offset(layer_id):
                del layer_id
                return 0

            @staticmethod
            def get_kv_buffer(layer_id):
                del layer_id
                return cache, None

            @staticmethod
            def set_kv_buffer(*args, **kwargs):
                del args, kwargs

        return Pool()

    def _infos(self, rows, requests, width):
        device = f"npu:{self.device_id}"
        raw = torch.randn(rows, 64, dtype=torch.bfloat16, device=device)
        cos, sin = raw.chunk(2, dim=-1)
        slot_mapping = torch.arange(rows, dtype=torch.int64, device=device).reshape(-1, 1)
        q_seq_len = torch.full((requests,), width, dtype=torch.int32, device=device)
        packed_cache = torch.zeros((2, 128, 1, 656), dtype=torch.float8_e4m3fn, device=device)
        interleaved_cache = torch.zeros_like(packed_cache)
        packed = NS(
            k_cache=[packed_cache],
            mla_cos_cache=cos.repeat(1, 2),
            mla_sin_cache=sin.repeat(1, 2),
            slot_mapping=slot_mapping,
            q_seq_len=q_seq_len,
        )
        interleaved = NS(
            kv_pool=self._pool(interleaved_cache),
            mla_cos_cache=cos.repeat_interleave(2, dim=-1),
            mla_sin_cache=sin.repeat_interleave(2, dim=-1),
            slot_mapping=slot_mapping,
            q_seq_len=q_seq_len,
        )
        return packed, interleaved, packed_cache, interleaved_cache, slot_mapping

    def test_packed_and_interleaved_preparation_semantics(self):
        torch.manual_seed(20261224)
        attn = self._attention()
        device = f"npu:{self.device_id}"
        with torch.inference_mode():
            for rows, requests, width in ((1, 1, 1), (6, 1, 6), (8, 8, 1), (48, 8, 6)):
                with self.subTest(rows=rows, requests=requests):
                    hidden = torch.randn(rows, 6144, dtype=torch.bfloat16, device=device) * 0.1
                    quant, scale = self.npu.npu_dynamic_mx_quant(
                        hidden, dst_type=torch.float8_e4m3fn
                    )
                    packed_info, interleaved_info, packed_cache, interleaved_cache, slots = (
                        self._infos(rows, requests, width)
                    )
                    flat_slots = slots.reshape(-1)

                    with self.capture(native_ops=self.native_ops) as capture:
                        packed = attn._prepare_packed_mla(
                            hidden, packed_info, query_norm=True,
                            hidden_quant=quant, hidden_scale=scale,
                        )
                        for value in (packed[0], packed[2], packed[3]):
                            capture.retain_output(value)
                    packed_graph = capture.build(device_id=self.device_id)
                    try:
                        self.assertTrue(
                            any(name.startswith("MlaPrologV3") for name in packed_graph.op_names),
                            packed_graph.op_names,
                        )
                        for _ in range(4):
                            packed_graph.run()
                        torch.npu.synchronize()
                        packed_query = packed[0].detach().reshape(rows, attn.num_heads, -1).cpu().clone()
                        packed_norm = packed[2].detach().cpu().clone()
                        packed_norm_scale = packed[3].detach().cpu().clone()
                        packed_rows = (
                            packed_cache.view(torch.uint8)
                            .reshape(-1, 656)[flat_slots].cpu().clone()
                        )
                    finally:
                        packed_graph.close()

                    with self.capture(native_ops=self.native_ops) as capture:
                        interleaved = attn._prepare_interleaved_mla(
                            hidden, interleaved_info,
                            hidden_quant=quant, hidden_scale=scale,
                        )
                        capture.retain_output(interleaved[0])
                    interleaved_graph = capture.build(device_id=self.device_id)
                    try:
                        self.assertTrue(
                            any(name.startswith("pack_scatter_dsa_c8_kv")
                                for name in interleaved_graph.op_names),
                            interleaved_graph.op_names,
                        )
                        for _ in range(4):
                            interleaved_graph.run()
                        torch.npu.synchronize()
                        interleaved_query = (
                            interleaved[0].detach().reshape(rows, attn.num_heads, -1).cpu().clone()
                        )
                        interleaved_rows = (
                            interleaved_cache.view(torch.uint8)
                            .reshape(-1, 656)[flat_slots].cpu().clone()
                        )
                    finally:
                        interleaved_graph.close()

                    _, eager_info, _, _, _ = self._infos(rows, requests, width)
                    eager = attn._prepare_interleaved_mla(
                        hidden, eager_info,
                        hidden_quant=quant, hidden_scale=scale,
                    )
                    interleaved_norm = eager[2].detach().cpu().clone()
                    interleaved_norm_scale = eager[3].detach().cpu().clone()

                    self.assertEqual(tuple(packed_query.shape), tuple(interleaved_query.shape))
                    self.assertEqual(tuple(packed_norm.shape), tuple(interleaved_norm.shape))
                    self.assertEqual(tuple(packed_norm_scale.shape), tuple(interleaved_norm_scale.shape))

                    def half_from_interleaved(tensor):
                        return torch.cat((tensor[..., 0::2], tensor[..., 1::2]), dim=-1)

                    def cosine(a, b):
                        return torch.nn.functional.cosine_similarity(
                            a.float().reshape(-1), b.float().reshape(-1), dim=0
                        ).item()

                    # MlaPrologV3 emits half-layout RoPE (matching SGLang's MLAPO-on
                    # prefill _apply_interleaved_rope_with_half_output) and fuses
                    # MXFP8/RMSNorm intermediates in FP32, so compare against the
                    # aligned half-layout reference with fused-quant tolerances.
                    packed_q_nope, packed_q_rope = packed_query[..., :512], packed_query[..., 512:]
                    inter_q_nope, inter_q_rope = (
                        interleaved_query[..., :512], interleaved_query[..., 512:]
                    )
                    self.assertGreaterEqual(cosine(packed_q_nope, inter_q_nope), 0.9998)
                    self.assertLessEqual(
                        (packed_q_nope.float() - inter_q_nope.float()).abs().max().item(), 0.05
                    )
                    expected_q_rope = half_from_interleaved(inter_q_rope)
                    self.assertGreaterEqual(cosine(packed_q_rope, expected_q_rope), 0.9998)
                    self.assertLessEqual(
                        (packed_q_rope.float() - expected_q_rope.float()).abs().max().item(), 0.2
                    )

                    packed_latent, inter_latent = packed_rows[:, :512], interleaved_rows[:, :512]
                    self.assertGreaterEqual(cosine(packed_latent, inter_latent), 0.9999)
                    self.assertLessEqual(
                        (packed_latent.to(torch.int16) - inter_latent.to(torch.int16))
                        .abs().max().item(),
                        2,
                    )
                    packed_k_rope = packed_rows[:, 512:640].view(torch.bfloat16)
                    inter_k_rope = interleaved_rows[:, 512:640].view(torch.bfloat16)
                    expected_k_rope = half_from_interleaved(inter_k_rope)
                    self.assertGreaterEqual(cosine(packed_k_rope, expected_k_rope), 0.9999)
                    self.assertLessEqual(
                        (packed_k_rope.float() - expected_k_rope.float()).abs().max().item(), 0.02
                    )
                    packed_scale = packed_rows[:, 640:656].view(torch.float32)
                    inter_scale = interleaved_rows[:, 640:656].view(torch.float32)
                    self.assertGreaterEqual(cosine(packed_scale, inter_scale), 0.9999)
                    max_scale_rel = (
                        (packed_scale - inter_scale).abs()
                        / inter_scale.abs().clamp_min(1e-6)
                    ).max().item()
                    self.assertLessEqual(max_scale_rel, 0.01)

                    self.assertGreaterEqual(
                        cosine(packed_norm.view(torch.uint8), interleaved_norm.view(torch.uint8)),
                        0.9999,
                    )
                    self.assertLessEqual(
                        (
                            packed_norm_scale.view(torch.uint8).to(torch.int16)
                            - interleaved_norm_scale.view(torch.uint8).to(torch.int16)
                        ).abs().max().item(),
                        1,
                    )


    def test_identity_rotation_matches_exact_half_permutation(self):
        torch.manual_seed(20261224)
        attn = self._attention()
        device = f"npu:{self.device_id}"
        rows, requests, width = 6, 1, 6
        with torch.inference_mode():
            hidden = torch.randn(rows, 6144, dtype=torch.bfloat16, device=device) * 0.1
            quant, scale = self.npu.npu_dynamic_mx_quant(hidden, dst_type=torch.float8_e4m3fn)
            packed_info, interleaved_info, packed_cache, interleaved_cache, slots = (
                self._infos(rows, requests, width)
            )
            packed_info.mla_cos_cache = torch.ones_like(packed_info.mla_cos_cache)
            packed_info.mla_sin_cache = torch.zeros_like(packed_info.mla_sin_cache)
            interleaved_info.mla_cos_cache = torch.ones_like(interleaved_info.mla_cos_cache)
            interleaved_info.mla_sin_cache = torch.zeros_like(interleaved_info.mla_sin_cache)
            flat_slots = slots.reshape(-1)

            with self.capture(native_ops=self.native_ops) as capture:
                packed = attn._prepare_packed_mla(
                    hidden, packed_info, query_norm=False,
                    hidden_quant=quant, hidden_scale=scale,
                )
                capture.retain_output(packed[0])
            packed_graph = capture.build(device_id=self.device_id)
            try:
                packed_graph.run()
                torch.npu.synchronize()
                packed_k_rope = (
                    packed_cache.view(torch.uint8).reshape(-1, 656)[flat_slots, 512:640]
                    .view(torch.bfloat16).cpu().clone()
                )
            finally:
                packed_graph.close()

            with self.capture(native_ops=self.native_ops) as capture:
                interleaved = attn._prepare_interleaved_mla(
                    hidden, interleaved_info,
                    hidden_quant=quant, hidden_scale=scale,
                )
                capture.retain_output(interleaved[0])
            interleaved_graph = capture.build(device_id=self.device_id)
            try:
                interleaved_graph.run()
                torch.npu.synchronize()
                inter_k_rope = (
                    interleaved_cache.view(torch.uint8).reshape(-1, 656)[flat_slots, 512:640]
                    .view(torch.bfloat16).cpu().clone()
                )
            finally:
                interleaved_graph.close()

            expected = torch.cat((inter_k_rope[:, 0::2], inter_k_rope[:, 1::2]), dim=-1)
            self.assertTrue(torch.equal(packed_k_rope, expected))


if __name__ == "__main__":
    unittest.main(verbosity=2)
