"""Unit tests for the extracted GLM-5.2 weight adaptation helpers."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

from tests.unit.fixtures.npu import require

require("bladert", "torch_npu")

import torch_npu  # noqa: E402  # ShareHostQA patches its format helpers

from sgl_npu_mega.models.glm52 import glm5_2_weights as weights
from sgl_npu_mega.models.glm52 import glm5_2_state_dict
from sgl_npu_mega.models.glm52.glm5_2_attention import Glm52Attention
from sgl_npu_mega.models.glm52.glm5_2_mtp_runtime import map_sglang_mtp_weight_name
from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5


class ShareHostQA(unittest.TestCase):
    def setUp(self):
        args = ModelArgsGLM5()
        args.hidden_size = 256
        args.q_lora_rank = 128
        args.num_attention_heads = 1
        args.kv_lora_rank = args.qk_rope_head_dim = 32
        self.model = nn.Module()
        self.model.layer = nn.Module()
        self.attention = Glm52Attention(args, 0, tp_size=1, tp_rank=0)
        self.model.layer.self_attn = self.attention
        self.fused_prefix = "layer.self_attn.fused_qkv_a_proj_with_mqa"
        self.host_weight = torch.empty(192, 256, dtype=torch.float8_e4m3fn).t()
        self.host_scale = torch.arange(192 * 8, dtype=torch.uint8).reshape(192, 4, 2).transpose(0, 1)
        self.source = {k: v for k, v in self.model.state_dict().items()
                       if ".q_a_proj." not in k and ".kv_a_proj_with_mqa." not in k}
        self.source.update({
            f"{self.fused_prefix}.weight": self.host_weight,
            f"{self.fused_prefix}.weight_scale_inv": self.host_scale,
        })

    def test_compatible_pair_borrows_q_weight_and_both_scales(self):
        # CPU tensors mimic the layouts. Stub the Ascend format/device query.
        with patch.object(weights, "_is_full_transposed_nd", return_value=True):
            target = weights.prepare_qkv_a_weights(self.model, self.source, share_host=True)
        glm5_2_state_dict.install_state_dict(self.model, self.source, target)
        q, kv = self.attention.q_a_proj, self.attention.kv_a_proj_with_mqa
        self.assertTrue(q.trans_b)
        self.assertFalse(kv.trans_b)
        self.assertEqual(q.weight.data_ptr(), self.host_weight.data_ptr())
        self.assertEqual(q.weight_scale.data_ptr(), self.host_scale.data_ptr())
        self.assertNotEqual(kv.weight.untyped_storage().data_ptr(), self.host_weight.data_ptr())
        tail = self.host_scale.transpose(0, 1)[128:].reshape(64, 8)
        self.assertEqual(kv.weight_scale.untyped_storage().data_ptr(), self.host_scale.data_ptr())
        self.assertEqual(kv.weight_scale.data_ptr(), tail.data_ptr())
        self.assertTrue(torch.equal(kv.weight_scale, tail))
        with patch("sgl_npu_mega.layers.quant_linear.mxfp8_projection") as project:
            q(object(), object())
        project.assert_called_once()
        _, operand, _, scale, dtype = project.call_args.args
        self.assertEqual(operand.shape, (256, 128))
        self.assertEqual(operand.data_ptr(), self.host_weight.data_ptr())
        self.assertEqual(scale.shape, (4, 128, 2))
        self.assertEqual(scale.data_ptr(), self.host_scale.data_ptr())
        self.assertEqual(dtype, torch.bfloat16)

    def test_kv_preprocessing_preserves_host_storage_and_scale_values(self):
        before = self.host_scale.clone()
        host_ptrs = (self.host_weight.data_ptr(), self.host_scale.data_ptr())
        with patch.object(weights, "_is_full_transposed_nd", return_value=True):
            target = weights.prepare_qkv_a_weights(self.model, self.source, share_host=True)
        glm5_2_state_dict.install_state_dict(self.model, self.source, target)
        kv = self.attention.kv_a_proj_with_mqa

        def cast(tensor, _fmt):
            self.assertEqual(tensor.dtype, self.host_weight.dtype)
            self.assertNotIn(tensor.untyped_storage().data_ptr(), host_ptrs)
            return tensor.clone()

        with (
            patch.object(torch_npu, "get_npu_format", return_value=2),
            patch.object(torch_npu, "_npu_format_cast", side_effect=cast) as convert,
        ):
            kv.preprocess_weights()
        self.assertEqual(convert.call_args.args[1], 29)
        self.assertEqual((self.host_weight.data_ptr(), self.host_scale.data_ptr()), host_ptrs)
        self.assertTrue(torch.equal(self.host_scale, before))
        self.assertEqual(kv.weight_scale.data_ptr(), self.host_scale[:, 128:].data_ptr())
        self.assertTrue(torch.equal(kv._native_weight_scale, before[:, 128:]))
        self.assertNotEqual(
            kv._native_weight_scale.untyped_storage().data_ptr(), self.host_scale.data_ptr()
        )

    def test_disabled_or_unsupported_pair_keeps_split_weights(self):
        for share_host in (False, True):
            with self.subTest(share_host=share_host):
                source = dict(self.source)
                target = weights.prepare_qkv_a_weights(self.model, source, share_host=share_host)
                glm5_2_state_dict.install_state_dict(self.model, source, target)
                self.assertFalse(self.attention.q_a_proj.trans_b)
                self.assertEqual(self.attention.q_a_proj.weight.shape, (128, 256))
                kv = self.attention.kv_a_proj_with_mqa
                self.assertEqual(kv.weight.shape, (64, 256))
                self.assertNotEqual(kv.weight.untyped_storage().data_ptr(), self.host_weight.data_ptr())
                self.assertNotEqual(
                    kv.weight_scale.untyped_storage().data_ptr(), self.host_scale.data_ptr()
                )


class PrepareMxfp8LinearWeight(unittest.TestCase):
    def test_same_shape_returns_contiguous(self):
        weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        meta = torch.empty(2, 3)
        result = weights.prepare_mxfp8_linear_weight(weight, meta, "k")
        self.assertEqual(tuple(result.shape), (2, 3))
        self.assertTrue(result.is_contiguous())
        self.assertTrue(torch.equal(result, weight))

    def test_transposed_view_is_normalized(self):
        weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        meta = torch.empty(3, 2)
        result = weights.prepare_mxfp8_linear_weight(weight, meta, "k")
        self.assertEqual(tuple(result.shape), (3, 2))
        self.assertTrue(result.is_contiguous())
        self.assertTrue(torch.equal(result, weight.t()))

    def test_shape_mismatch_raises(self):
        with self.assertRaises(RuntimeError):
            weights.prepare_mxfp8_linear_weight(
                torch.zeros(2, 2), torch.empty(3, 4), "k"
            )


class ToDenseTargetLayout(unittest.TestCase):
    def test_same_shape_is_returned(self):
        weight = torch.zeros(2, 3)
        self.assertIs(weights.to_dense_target_layout(weight, weight), weight)

    def test_permute_branch_matches_reference(self):
        # outer_0=2, outer_1=1: meta is [2, 1, 16, 32].
        weight = torch.arange(16 * 64, dtype=torch.float32).reshape(16, 64)
        meta = torch.empty(2, 1, 16, 32)
        result = weights.to_dense_target_layout(weight, meta)
        expected = weight.reshape(1, 16, 2, 32).permute(2, 0, 1, 3).contiguous()
        self.assertEqual(tuple(result.shape), tuple(meta.shape))
        self.assertTrue(torch.equal(result, expected))

    def test_transposed_retiled_storage_is_restored(self):
        weight = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32)
        meta = torch.empty(2, 1, 16, 32)
        result = weights.to_dense_target_layout(weight, meta)
        self.assertTrue(torch.equal(result, weight.t().reshape(meta.shape)))

    def test_numel_mismatch_raises(self):
        with self.assertRaises(RuntimeError):
            weights.to_dense_target_layout(
                torch.zeros(4, 4), torch.empty(2, 1, 16, 32)
            )

    def test_unsupported_shape_raises(self):
        with self.assertRaises(RuntimeError):
            weights.to_dense_target_layout(torch.zeros(3), torch.empty(2, 3))


class AdaptScaleLayout(unittest.TestCase):
    def test_same_shape_is_returned(self):
        weight = torch.zeros(2, 3, 2)
        self.assertIs(weights.adapt_scale_layout(weight, weight), weight)

    def test_numel_mismatch_is_left_unchanged(self):
        weight = torch.zeros(2, 3)
        meta = torch.empty(4, 5)
        self.assertIs(weights.adapt_scale_layout(weight, meta), weight)

    def test_output_major_transpose(self):
        weight = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
        meta = torch.empty(3, 2, 2)
        result = weights.adapt_scale_layout(weight, meta)
        self.assertTrue(torch.equal(result, weight.transpose(0, 1)))

    def test_output_major_reshape(self):
        weight = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
        meta = torch.empty(3, 4)
        result = weights.adapt_scale_layout(weight, meta)
        self.assertEqual(tuple(result.shape), (3, 4))
        self.assertTrue(torch.equal(result, weight.transpose(0, 1).reshape(3, 4)))


class AdaptDtype(unittest.TestCase):
    def test_same_dtype_is_returned(self):
        weight = torch.zeros(2, dtype=torch.float32)
        self.assertIs(weights.adapt_dtype(weight, weight), weight)

    def test_float_conversion(self):
        weight = torch.ones(2, dtype=torch.float16)
        meta = torch.empty(2, dtype=torch.float32)
        result = weights.adapt_dtype(weight, meta)
        self.assertEqual(result.dtype, torch.float32)

    def test_byte_view(self):
        weight = torch.ones(4, dtype=torch.int8)
        meta = torch.empty(4, dtype=torch.uint8)
        result = weights.adapt_dtype(weight, meta)
        self.assertEqual(result.dtype, torch.uint8)
        self.assertTrue(torch.equal(result, weight.view(torch.uint8)))

    def test_incompatible_dtype_is_left_unchanged(self):
        weight = torch.ones(2, dtype=torch.float16)
        meta = torch.empty(2, dtype=torch.int8)
        result = weights.adapt_dtype(weight, meta)
        self.assertIs(result, weight)


class ViewMxfp8Expert(unittest.TestCase):
    def test_cpu_source_is_rejected(self):
        source = torch.zeros(2, 3)
        target = torch.zeros(2, 3)
        with self.assertRaisesRegex(ValueError, "resident ND NPU"):
            weights.view_mxfp8_expert(
                "model.layers.0.mlp.experts.w13_weight", source, target
            )


class AdaptWeight(unittest.TestCase):
    def test_equal_shape_applies_dtype_adaptation(self):
        weight = torch.ones(4, dtype=torch.float16)
        meta = torch.empty(4, dtype=torch.float32)
        result = weights.adapt_weight("model.norm.weight", weight, meta)
        self.assertEqual(result.dtype, torch.float32)

    def test_mxfp8_expert_requires_npu_storage(self):
        weight = torch.zeros(2, 3)
        meta = torch.zeros(2, 3, dtype=torch.float8_e4m3fn)
        with self.assertRaisesRegex(ValueError, "resident ND NPU"):
            weights.adapt_weight(
                "model.layers.0.mlp.experts.w13_weight", weight, meta
            )

    def test_dense_layout_delegates(self):
        weight = torch.arange(16 * 64, dtype=torch.float32).reshape(16, 64)
        meta = torch.empty(2, 1, 16, 32)
        result = weights.adapt_weight(
            "model.layers.0.mlp.shared_experts.gate_proj.weight", weight, meta
        )
        self.assertEqual(tuple(result.shape), tuple(meta.shape))


class ExpandSglangFusedQkvAWeights(unittest.TestCase):
    def test_weight_split(self):
        weight = torch.arange(30, dtype=torch.float32).reshape(6, 5)
        weights_dict = {
            "model.layers.0.self_attn.fused_qkv_a_proj_with_mqa.weight": weight
        }
        target_sd = {
            "model.layers.0.self_attn.q_a_proj.weight": torch.empty(2, 6),
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": torch.empty(3, 6),
        }
        weights.expand_sglang_fused_qkv_a_weights(weights_dict, target_sd)
        q = weights_dict["model.layers.0.self_attn.q_a_proj.weight"]
        kv = weights_dict["model.layers.0.self_attn.kv_a_proj_with_mqa.weight"]
        self.assertEqual(tuple(q.shape), (2, 6))
        self.assertEqual(tuple(kv.shape), (3, 6))
        self.assertTrue(torch.equal(q, weight[:, :2].t()))
        self.assertTrue(torch.equal(kv, weight[:, 2:].t()))

    def test_shared_projection_uses_host_scale_tail_only_for_checked_layout(self):
        prefix = "model.layers.0.self_attn"
        weight = torch.arange(40, dtype=torch.uint8).reshape(5, 4, 2).transpose(0, 1)
        target = {
            prefix + ".q_a_proj.weight_scale": torch.empty(2, 8),
            prefix + ".kv_a_proj_with_mqa.weight_scale": torch.empty(3, 8),
        }
        for shared in ((), (prefix,)):
            params = {prefix + ".fused_qkv_a_proj_with_mqa.weight_scale_inv": weight}
            weights.expand_sglang_fused_qkv_a_weights(params, target, shared_q=shared)
            kv = params[prefix + ".kv_a_proj_with_mqa.weight_scale_inv"]
            self.assertTrue(torch.equal(kv, weight[:, 2:].transpose(0, 1)))
            self.assertEqual(kv.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr(),
                             bool(shared))

    def test_weight_scale_split(self):
        weight = torch.arange(35, dtype=torch.float32).reshape(5, 7)
        weights_dict = {
            "model.layers.0.self_attn.fused_qkv_a_proj_with_mqa.weight_scale": weight
        }
        target_sd = {
            "model.layers.0.self_attn.q_a_proj.weight_scale": torch.empty(2, 4),
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale": torch.empty(3, 4),
        }
        weights.expand_sglang_fused_qkv_a_weights(weights_dict, target_sd)
        q = weights_dict["model.layers.0.self_attn.q_a_proj.weight_scale"]
        kv = weights_dict["model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale"]
        self.assertTrue(torch.equal(q, weight[:2]))
        self.assertTrue(torch.equal(kv, weight[2:]))

    def test_weight_scale_inv_split(self):
        # SGLang's post-ModelSlim state dict commonly exposes the fused
        # projection scale as ``weight_scale_inv``.  It must be split before
        # ``normalize_scale_inv_names`` renames the per-tensor keys.
        weight = torch.arange(35, dtype=torch.float32).reshape(5, 7)
        weights_dict = {
            "model.layers.0.self_attn.fused_qkv_a_proj_with_mqa.weight_scale_inv": weight
        }
        target_sd = {
            "model.layers.0.self_attn.q_a_proj.weight_scale": torch.empty(2, 4),
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale": torch.empty(3, 4),
        }
        weights.expand_sglang_fused_qkv_a_weights(weights_dict, target_sd)
        q = weights_dict["model.layers.0.self_attn.q_a_proj.weight_scale_inv"]
        kv = weights_dict[
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv"
        ]
        self.assertTrue(torch.equal(q, weight[:2]))
        self.assertTrue(torch.equal(kv, weight[2:]))
        state_dict = glm5_2_state_dict.normalize_scale_inv_names(weights_dict)
        self.assertIn("model.layers.0.self_attn.q_a_proj.weight_scale", state_dict)
        self.assertIn(
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale", state_dict
        )

    def test_incomplete_pair_raises(self):
        weights_dict = {
            "model.layers.0.self_attn.fused_qkv_a_proj_with_mqa.weight": torch.zeros(6, 5)
        }
        target_sd = {
            "model.layers.0.self_attn.q_a_proj.weight": torch.empty(2, 6)
        }
        with self.assertRaisesRegex(RuntimeError, "Incomplete q_a/kv_a"):
            weights.expand_sglang_fused_qkv_a_weights(weights_dict, target_sd)

    def test_unrelated_keys_are_skipped(self):
        weights_dict = {"model.norm.weight": torch.zeros(4)}
        weights.expand_sglang_fused_qkv_a_weights(weights_dict, {})
        self.assertEqual(list(weights_dict), ["model.norm.weight"])


class MapSglangMtpWeightName(unittest.TestCase):
    def setUp(self):
        self.map = map_sglang_mtp_weight_name
        self.start = 78
        self.count = 1

    def call(self, name):
        return self.map(name, self.start, self.count)

    def test_identity_prefixes(self):
        self.assertEqual(self.call("mtp_model.layers.0.enorm.weight"),
                         "mtp_model.layers.0.enorm.weight")
        self.assertEqual(self.call("embed_tokens.weight"), "embed_tokens.weight")

    def test_simple_prefix_rewrites(self):
        cases = {
            "model.embed_tokens.weight": "embed_tokens.weight",
            "lm_head.weight": "mtp_model.layers.0.shared_head.head.weight",
            "model.shared_head.norm.weight": "mtp_model.layers.0.shared_head.norm.weight",
            "model.enorm.weight": "mtp_model.layers.0.enorm.weight",
            "model.hnorm.weight": "mtp_model.layers.0.hnorm.weight",
            "model.eh_proj.weight": "mtp_model.layers.0.eh_proj.weight",
            "model.decoder.self_attn.q_proj.weight":
                "mtp_model.layers.0.mtp_block.self_attn.q_proj.weight",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(self.call(source), expected)

    def test_layer_weights(self):
        self.assertEqual(
            self.call("model.layers.78.self_attn.q_a_proj.weight"),
            "mtp_model.layers.0.mtp_block.self_attn.q_a_proj.weight",
        )
        self.assertEqual(
            self.call("model.layers.78.shared_head.norm.weight"),
            "mtp_model.layers.0.shared_head.norm.weight",
        )
        self.assertEqual(
            self.call("model.layers.78.enorm.weight"),
            "mtp_model.layers.0.enorm.weight",
        )

    def test_layer_out_of_range(self):
        self.assertIsNone(self.call("model.layers.79.self_attn.q_a_proj.weight"))
        self.assertIsNone(self.call("model.layers.77.self_attn.q_a_proj.weight"))

    def test_layer_embedding_is_dropped(self):
        self.assertIsNone(self.call("model.layers.78.embed_tokens.weight"))

    def test_unknown_prefix(self):
        self.assertIsNone(self.call("model.other.weight"))
        self.assertIsNone(self.call("unrelated"))


if __name__ == "__main__":
    unittest.main()
