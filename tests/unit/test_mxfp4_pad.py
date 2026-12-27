"""Plugin-side MXFP4 odd-K pad used before SGLang reshapes expert scales."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sgl_npu_mega.integration import mxfp4_pad


def _expert_layer(*, experts=2, hidden=64, intermediate=288):
    layer = SimpleNamespace()
    layer.w13_weight = torch.nn.Parameter(
        torch.arange(experts * 2 * intermediate * (hidden // 2), dtype=torch.int32)
        .to(torch.uint8)
        .reshape(experts, 2 * intermediate, hidden // 2),
        requires_grad=False,
    )
    layer.w13_weight_scale_inv = torch.nn.Parameter(
        torch.ones(experts, 2 * intermediate, hidden // 32, dtype=torch.uint8),
        requires_grad=False,
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.arange(experts * hidden * (intermediate // 2), dtype=torch.int32)
        .to(torch.uint8)
        .reshape(experts, hidden, intermediate // 2),
        requires_grad=False,
    )
    layer.w2_weight_scale_inv = torch.nn.Parameter(
        torch.ones(experts, hidden, intermediate // 32, dtype=torch.uint8),
        requires_grad=False,
    )
    return layer


class Mxfp4PadTests(unittest.TestCase):
    def tearDown(self):
        mxfp4_pad.reset_for_tests()

    def test_odd_tp_shard_is_padded_to_even_k32(self):
        layer = _expert_layer()
        orig_w13 = layer.w13_weight.data.clone()
        orig_w2 = layer.w2_weight.data.clone()

        mxfp4_pad.pad_odd_mxfp4_tp_intermediate(layer)

        self.assertEqual(tuple(layer.w13_weight.shape), (2, 640, 32))
        self.assertEqual(tuple(layer.w13_weight_scale_inv.shape), (2, 640, 2))
        self.assertEqual(tuple(layer.w2_weight.shape), (2, 64, 160))
        self.assertEqual(tuple(layer.w2_weight_scale_inv.shape), (2, 64, 10))
        self.assertEqual(
            layer._mxfp4_original_shapes,
            {"w13_weight": (2, 576, 32), "w2_weight": (2, 64, 144)},
        )
        self.assertTrue(torch.equal(layer.w13_weight[:, :288], orig_w13[:, :288]))
        self.assertTrue(torch.equal(layer.w13_weight[:, 320:608], orig_w13[:, 288:]))
        self.assertTrue(torch.equal(layer.w13_weight[:, 288:320], torch.zeros(2, 32, 32, dtype=torch.uint8)))
        self.assertTrue(torch.equal(layer.w13_weight[:, 608:], torch.zeros(2, 32, 32, dtype=torch.uint8)))
        self.assertTrue(torch.equal(layer.w2_weight[:, :, :144], orig_w2))
        self.assertTrue(torch.equal(layer.w2_weight[:, :, 144:], torch.zeros(2, 64, 16, dtype=torch.uint8)))
        self.assertTrue(torch.equal(layer.w2_weight_scale_inv[:, :, :9], torch.ones(2, 64, 9, dtype=torch.uint8)))
        self.assertTrue(torch.equal(layer.w2_weight_scale_inv[:, :, 9:], torch.zeros(2, 64, 1, dtype=torch.uint8)))

    def test_even_k32_is_left_unchanged(self):
        layer = _expert_layer(intermediate=320)
        before = (
            layer.w13_weight.data.clone(),
            layer.w2_weight.data.clone(),
            layer.w2_weight_scale_inv.data.clone(),
        )

        mxfp4_pad.pad_odd_mxfp4_tp_intermediate(layer)

        self.assertTrue(torch.equal(layer.w13_weight, before[0]))
        self.assertTrue(torch.equal(layer.w2_weight, before[1]))
        self.assertTrue(torch.equal(layer.w2_weight_scale_inv, before[2]))
        self.assertFalse(hasattr(layer, "_mxfp4_original_shapes"))

    def test_second_pad_is_a_noop(self):
        layer = _expert_layer()
        mxfp4_pad.pad_odd_mxfp4_tp_intermediate(layer)
        padded = layer.w2_weight_scale_inv.data.clone()

        mxfp4_pad.pad_odd_mxfp4_tp_intermediate(layer)

        self.assertTrue(torch.equal(layer.w2_weight_scale_inv, padded))
        self.assertEqual(layer._mxfp4_original_shapes["w2_weight"], (2, 64, 144))

    def test_install_pads_before_host_process(self):
        seen = {}

        def original(layer, *, npu_format=None):
            seen["k32"] = int(layer.w2_weight_scale_inv.shape[-1])
            seen["npu_format"] = npu_format
            seen["original_shapes"] = dict(layer._mxfp4_original_shapes)

        moe_utils = SimpleNamespace(process_npu_fp4_expert_weights=original)
        fp4_methods = SimpleNamespace(process_npu_fp4_expert_weights=original)
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.hardware_backend.npu.quantization.moe_utils": moe_utils,
                "sglang.srt.hardware_backend.npu.quantization.fp4_moe_methods": fp4_methods,
            },
        ):
            self.assertTrue(mxfp4_pad.install_mxfp4_odd_k_pad())
            layer = _expert_layer()
            fp4_methods.process_npu_fp4_expert_weights(layer, npu_format="nz")

        self.assertEqual(seen["k32"], 10)
        self.assertEqual(seen["npu_format"], "nz")
        self.assertEqual(seen["original_shapes"]["w13_weight"], (2, 576, 32))
        self.assertIs(moe_utils.process_npu_fp4_expert_weights, fp4_methods.process_npu_fp4_expert_weights)

    def test_install_is_idempotent(self):
        def original(layer, *, npu_format=None):
            return None

        moe_utils = SimpleNamespace(process_npu_fp4_expert_weights=original)
        with patch.dict(
            sys.modules,
            {"sglang.srt.hardware_backend.npu.quantization.moe_utils": moe_utils},
        ):
            self.assertTrue(mxfp4_pad.install_mxfp4_odd_k_pad())
            first = moe_utils.process_npu_fp4_expert_weights
            self.assertTrue(mxfp4_pad.install_mxfp4_odd_k_pad())
            self.assertIs(moe_utils.process_npu_fp4_expert_weights, first)

    def test_install_defers_until_host_module_finishes_import(self):
        def original(layer, *, npu_format=None):
            return int(layer.w2_weight_scale_inv.shape[-1])

        partial = SimpleNamespace()
        with patch.dict(
            sys.modules,
            {"sglang.srt.hardware_backend.npu.quantization.moe_utils": partial},
        ):
            self.assertTrue(mxfp4_pad.install_mxfp4_odd_k_pad())
            self.assertFalse(hasattr(partial, "process_npu_fp4_expert_weights"))
            partial.process_npu_fp4_expert_weights = original
            self.assertTrue(mxfp4_pad._try_wrap())
            layer = _expert_layer()
            self.assertEqual(partial.process_npu_fp4_expert_weights(layer), 10)
