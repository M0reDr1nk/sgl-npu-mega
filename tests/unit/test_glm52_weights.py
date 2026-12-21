"""Unit tests for the extracted GLM-5.2 weight adaptation helpers."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert, torch_npu: {exc}") from exc

from sgl_npu_mega.models.glm52 import glm5_2_state_dict, glm5_2_weights as weights
from sgl_npu_mega.models.glm52.glm5_2_attention import Glm52Attention
from sgl_npu_mega.models.glm52.glm5_2_mtp_runtime import map_sglang_mtp_weight_name
from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5


class Glm52WeightsTests(unittest.TestCase):
    def test_share_host_q_a_borrows_only_compatible_prefix(self):
        args = ModelArgsGLM5(hidden_size=256, q_lora_rank=128, num_attention_heads=1, kv_lora_rank=32, qk_rope_head_dim=32)
        model = nn.Module()
        model.layer = nn.Module()
        attn = model.layer.self_attn = Glm52Attention(args, 0, tp_size=1, tp_rank=0)
        prefix = "layer.self_attn.fused_qkv_a_proj_with_mqa"
        host_w = torch.empty(192, 256, dtype=torch.float8_e4m3fn).t()
        host_s = torch.arange(192 * 8, dtype=torch.uint8).reshape(192, 4, 2).transpose(0, 1)
        base_src = {k: v for k, v in model.state_dict().items() if ".q_a_proj." not in k and ".kv_a_proj_with_mqa." not in k}
        base_src.update({f"{prefix}.weight": host_w, f"{prefix}.weight_scale_inv": host_s})

        # Compatible ND transposed pair borrows Q prefix zero-copy and splits KV.
        src = dict(base_src)
        with patch.object(weights, "_is_full_transposed_nd", return_value=True):
            target = weights.prepare_qkv_a_weights(model, src, share_host=True)
        glm5_2_state_dict.install_state_dict(model, src, target)
        q, kv = attn.q_a_proj, attn.kv_a_proj_with_mqa
        self.assertEqual((q.trans_b, kv.trans_b), (True, False))
        self.assertEqual((q.weight.data_ptr(), q.weight_scale.data_ptr()), (host_w.data_ptr(), host_s.data_ptr()))
        self.assertNotEqual(kv.weight.untyped_storage().data_ptr(), host_w.data_ptr())
        self.assertTrue(torch.equal(kv.weight_scale, host_s.transpose(0, 1)[128:].reshape(64, 8)))
        with patch("sgl_npu_mega.layers.quant_linear.mxfp8_projection") as project:
            q(object(), object())
        _, operand, _, scale, dtype = project.call_args.args
        self.assertEqual((operand.shape, operand.data_ptr(), scale.shape, scale.data_ptr(), dtype),
                         ((256, 128), host_w.data_ptr(), (4, 128, 2), host_s.data_ptr(), torch.bfloat16))

        # Disabled or non-ND pair falls back to split weights.
        for share_host in (False, True):
            src = dict(base_src)
            target = weights.prepare_qkv_a_weights(model, src, share_host=share_host)
            glm5_2_state_dict.install_state_dict(model, src, target)
            self.assertEqual((attn.q_a_proj.trans_b, attn.q_a_proj.weight.shape, attn.kv_a_proj_with_mqa.weight.shape),
                             (False, (128, 256), (64, 256)))

    def test_linear_dense_scale_dtype_and_expert_adapters(self):
        # prepare_mxfp8_linear_weight: same shape, transposed, mismatch.
        w23 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        r_same = weights.prepare_mxfp8_linear_weight(w23, torch.empty(2, 3), "k")
        r_trans = weights.prepare_mxfp8_linear_weight(w23, torch.empty(3, 2), "k")
        self.assertTrue(r_same.is_contiguous() and torch.equal(r_same, w23))
        self.assertTrue(r_trans.is_contiguous() and torch.equal(r_trans, w23.t()))
        with self.assertRaises(RuntimeError):
            weights.prepare_mxfp8_linear_weight(torch.zeros(2, 2), torch.empty(3, 4), "k")

        # to_dense_target_layout: identity, permute, transposed retile, errors.
        self.assertIs(weights.to_dense_target_layout(w23, w23), w23)
        w16 = torch.arange(16 * 64, dtype=torch.float32).reshape(16, 64)
        meta4 = torch.empty(2, 1, 16, 32)
        self.assertTrue(torch.equal(weights.to_dense_target_layout(w16, meta4), w16.reshape(1, 16, 2, 32).permute(2, 0, 1, 3).contiguous()))
        w32 = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32)
        self.assertTrue(torch.equal(weights.to_dense_target_layout(w32, meta4), w32.t().reshape(meta4.shape)))
        for bad in (torch.zeros(4, 4), torch.zeros(3)):
            with self.assertRaises(RuntimeError):
                weights.to_dense_target_layout(bad, meta4 if bad.ndim == 2 else torch.empty(2, 3))

        # adapt_scale_layout: identity, numel mismatch, transpose, transpose+reshape.
        s = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
        self.assertIs(weights.adapt_scale_layout(s, s), s)
        self.assertIs(weights.adapt_scale_layout(w23, torch.empty(4, 5)), w23)
        self.assertTrue(torch.equal(weights.adapt_scale_layout(s, torch.empty(3, 2, 2)), s.transpose(0, 1)))
        self.assertTrue(torch.equal(weights.adapt_scale_layout(s, torch.empty(3, 4)), s.transpose(0, 1).reshape(3, 4)))

        # adapt_dtype: same, float conversion, byte view, incompatible unchanged.
        f16, i8 = torch.ones(2, dtype=torch.float16), torch.ones(4, dtype=torch.int8)
        self.assertIs(weights.adapt_dtype(f16, f16), f16)
        self.assertEqual(weights.adapt_dtype(f16, torch.empty(2, dtype=torch.float32)).dtype, torch.float32)
        self.assertTrue(torch.equal(weights.adapt_dtype(i8, torch.empty(4, dtype=torch.uint8)), i8.view(torch.uint8)))
        self.assertIs(weights.adapt_dtype(f16, torch.empty(2, dtype=torch.int8)), f16)

        # adapt_weight + view_mxfp8_expert CPU rejection.
        self.assertEqual(weights.adapt_weight("model.norm.weight", f16, torch.empty(2, dtype=torch.float32)).dtype, torch.float32)
        self.assertEqual(tuple(weights.adapt_weight("model.layers.0.mlp.shared_experts.gate_proj.weight", w16, meta4).shape), tuple(meta4.shape))
        with self.assertRaisesRegex(ValueError, "resident ND NPU"):
            weights.adapt_weight("model.layers.0.mlp.experts.w13_weight", torch.zeros(2, 3), torch.zeros(2, 3, dtype=torch.float8_e4m3fn))

    def test_expand_fused_qkv_a_weights_and_mtp_name_mapping(self):
        p = "model.layers.0.self_attn"
        w = torch.arange(30, dtype=torch.float32).reshape(6, 5)
        wd = {f"{p}.fused_qkv_a_proj_with_mqa.weight": w}
        weights.expand_sglang_fused_qkv_a_weights(wd, {f"{p}.q_a_proj.weight": torch.empty(2, 6), f"{p}.kv_a_proj_with_mqa.weight": torch.empty(3, 6)})
        self.assertTrue(torch.equal(wd[f"{p}.q_a_proj.weight"], w[:, :2].t()))
        self.assertTrue(torch.equal(wd[f"{p}.kv_a_proj_with_mqa.weight"], w[:, 2:].t()))

        for suffix in ("weight_scale", "weight_scale_inv"):
            sc = torch.arange(35, dtype=torch.float32).reshape(5, 7)
            sd = {f"{p}.fused_qkv_a_proj_with_mqa.{suffix}": sc}
            weights.expand_sglang_fused_qkv_a_weights(sd, {f"{p}.q_a_proj.weight_scale": torch.empty(2, 4), f"{p}.kv_a_proj_with_mqa.weight_scale": torch.empty(3, 4)})
            self.assertTrue(torch.equal(sd[f"{p}.q_a_proj.{suffix}"], sc[:2]))
            self.assertTrue(torch.equal(sd[f"{p}.kv_a_proj_with_mqa.{suffix}"], sc[2:]))
            if suffix == "weight_scale_inv":
                norm = glm5_2_state_dict.normalize_scale_inv_names(sd)
                self.assertIn(f"{p}.q_a_proj.weight_scale", norm)

        with self.assertRaisesRegex(RuntimeError, "Incomplete q_a/kv_a"):
            weights.expand_sglang_fused_qkv_a_weights({f"{p}.fused_qkv_a_proj_with_mqa.weight": torch.zeros(6, 5)}, {f"{p}.q_a_proj.weight": torch.empty(2, 6)})

        unrelated = {"model.norm.weight": torch.zeros(4)}
        weights.expand_sglang_fused_qkv_a_weights(unrelated, {})
        self.assertEqual(list(unrelated), ["model.norm.weight"])

        cases = {
            "mtp_model.layers.0.enorm.weight": "mtp_model.layers.0.enorm.weight",
            "embed_tokens.weight": "embed_tokens.weight",
            "model.embed_tokens.weight": "embed_tokens.weight",
            "lm_head.weight": "mtp_model.layers.0.shared_head.head.weight",
            "model.shared_head.norm.weight": "mtp_model.layers.0.shared_head.norm.weight",
            "model.enorm.weight": "mtp_model.layers.0.enorm.weight",
            "model.hnorm.weight": "mtp_model.layers.0.hnorm.weight",
            "model.eh_proj.weight": "mtp_model.layers.0.eh_proj.weight",
            "model.decoder.self_attn.q_proj.weight": "mtp_model.layers.0.mtp_block.self_attn.q_proj.weight",
            "model.layers.78.self_attn.q_a_proj.weight": "mtp_model.layers.0.mtp_block.self_attn.q_a_proj.weight",
            "model.layers.78.shared_head.norm.weight": "mtp_model.layers.0.shared_head.norm.weight",
            "model.layers.78.enorm.weight": "mtp_model.layers.0.enorm.weight",
            "model.layers.79.self_attn.q_a_proj.weight": None,
            "model.layers.77.self_attn.q_a_proj.weight": None,
            "model.layers.78.embed_tokens.weight": None,
            "model.other.weight": None,
        }
        for src_name, expected in cases.items():
            with self.subTest(src=src_name):
                self.assertEqual(map_sglang_mtp_weight_name(src_name, 78, 1), expected)


if __name__ == "__main__":
    unittest.main()
