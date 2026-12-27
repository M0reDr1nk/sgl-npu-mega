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


def _mxfp8_linear_layer(*, n_dim=16, k_dim=288, block_n=1, block_k=32, scale_dtype=torch.uint8):
    layer = SimpleNamespace()
    layer.weight = torch.nn.Parameter(
        torch.arange(n_dim * k_dim, dtype=torch.int32)
        .to(torch.uint8)
        .reshape(n_dim, k_dim),
        requires_grad=False,
    )
    scale_shape = (
        (n_dim + block_n - 1) // block_n,
        (k_dim + block_k - 1) // block_k,
    )
    if scale_dtype == torch.float32:
        scale = torch.full(scale_shape, 2.0, dtype=torch.float32)  # exponent byte = 128
    else:
        scale = torch.full(scale_shape, 127, dtype=scale_dtype)
    layer.weight_scale_inv = torch.nn.Parameter(scale, requires_grad=False)
    return layer


class Mxfp8LinearPadTests(unittest.TestCase):
    def tearDown(self):
        mxfp4_pad.reset_for_tests()

    def test_odd_k_ue8m0_linear_is_padded_and_transposed(self):
        layer = _mxfp8_linear_layer(n_dim=16, k_dim=288, block_n=1, block_k=32)
        orig_w = layer.weight.data.clone()

        mxfp4_pad.layout_npu_arch35_ue8m0_odd_k_weights(layer, [1, 32])

        self.assertEqual(tuple(layer.weight.shape), (320, 16))
        self.assertEqual(tuple(layer.weight_scale_inv.shape), (5, 16, 2))
        self.assertTrue(getattr(layer.weight_scale_inv, "format_ue8m0", False))
        self.assertEqual(getattr(layer, "_sgl_npu_mega_mxfp8_pad_k", 0), 32)
        self.assertFalse(hasattr(layer, "_npu_arch35_pad_k"))
        self.assertTrue(torch.equal(layer.weight[:288, :].T, orig_w))
        self.assertTrue(torch.equal(layer.weight[288:, :], torch.zeros(32, 16, dtype=torch.uint8)))
        sc_flat = layer.weight_scale_inv.transpose(0, 1).reshape(16, 10)
        self.assertTrue(torch.equal(sc_flat[:, :9], torch.full((16, 9), 127, dtype=torch.uint8)))
        self.assertTrue(torch.equal(sc_flat[:, 9:], torch.zeros((16, 1), dtype=torch.uint8)))

    def test_odd_k_ue8m0_block128_fp32_scale(self):
        layer = _mxfp8_linear_layer(
            n_dim=16, k_dim=288, block_n=128, block_k=128, scale_dtype=torch.float32
        )
        mxfp4_pad.layout_npu_arch35_ue8m0_odd_k_weights(layer, [128, 128])

        self.assertEqual(tuple(layer.weight.shape), (320, 16))
        self.assertEqual(tuple(layer.weight_scale_inv.shape), (5, 16, 2))
        self.assertEqual(layer.weight_scale_inv.dtype, torch.uint8)
        sc_flat = layer.weight_scale_inv.transpose(0, 1).reshape(16, 10)
        self.assertTrue(torch.equal(sc_flat[:, :9], torch.full((16, 9), 128, dtype=torch.uint8)))
        self.assertTrue(torch.equal(sc_flat[:, 9:], torch.zeros((16, 1), dtype=torch.uint8)))

    def test_wrap_delegates_even_k_and_pads_odd_k(self):
        called = []

        def orig_layout(layer, weight_block_size):
            called.append(int(layer.weight.shape[1]))

        linear_utils = SimpleNamespace(_layout_npu_arch35_ue8m0_weights=orig_layout)
        with patch.dict(
            sys.modules,
            {"sglang.srt.hardware_backend.npu.quantization.linear_utils": linear_utils},
        ):
            self.assertTrue(mxfp4_pad.install_mxfp4_odd_k_pad())
            even_layer = _mxfp8_linear_layer(n_dim=16, k_dim=320)
            linear_utils._layout_npu_arch35_ue8m0_weights(even_layer, [1, 32])
            self.assertEqual(called, [320])
            self.assertFalse(hasattr(even_layer, "_sgl_npu_mega_mxfp8_pad_k"))

            odd_layer = _mxfp8_linear_layer(n_dim=16, k_dim=288)
            linear_utils._layout_npu_arch35_ue8m0_weights(odd_layer, [1, 32])
            self.assertEqual(called, [320])  # handled by plugin pad, not orig_layout
            self.assertEqual(tuple(odd_layer.weight.shape), (320, 16))
            self.assertEqual(odd_layer._sgl_npu_mega_mxfp8_pad_k, 32)

    def test_fp8_linear_apply_pads_tensor_and_tuple_inputs(self):
        seen = []

        class FakeFp8LinearMethod:
            def apply(self, layer, x, bias=None):
                seen.append((x, bias))
                return x

        fp8_mod = SimpleNamespace(Fp8LinearMethod=FakeFp8LinearMethod)
        with patch.dict(
            sys.modules,
            {"sglang.srt.layers.quantization.fp8": fp8_mod},
        ):
            self.assertTrue(mxfp4_pad.install_mxfp4_odd_k_pad())
            method = FakeFp8LinearMethod()

            padded_layer = SimpleNamespace(_sgl_npu_mega_mxfp8_pad_k=32)
            x_dense = torch.ones((2, 288), dtype=torch.float32)
            out_dense = method.apply(padded_layer, x_dense, bias="b")
            self.assertEqual(tuple(out_dense.shape), (2, 320))
            self.assertTrue(torch.equal(out_dense[:, :288], x_dense))
            self.assertTrue(torch.equal(out_dense[:, 288:], torch.zeros((2, 32))))
            self.assertEqual(seen[-1][1], "b")

            x_q = torch.ones((2, 288), dtype=torch.uint8)
            x_s = torch.full((2, 9), 127, dtype=torch.uint8)
            out_q, out_s = method.apply(padded_layer, (x_q, x_s))
            self.assertEqual(tuple(out_q.shape), (2, 320))
            self.assertEqual(tuple(out_s.shape), (2, 10))
            self.assertTrue(torch.equal(out_s[:, 9:], torch.zeros((2, 1), dtype=torch.uint8)))

            plain_layer = SimpleNamespace()
            out_plain = method.apply(plain_layer, x_dense)
            self.assertIs(out_plain, x_dense)


class SymmWorkspaceGuardTests(unittest.TestCase):
    def tearDown(self):
        mxfp4_pad.reset_for_tests()

    def test_non_cuda_returns_false_without_calling_host(self):
        called = []

        def orig_supported(group, device):
            called.append(device.type)
            return True

        symm_mod = SimpleNamespace(is_symm_workspace_supported=orig_supported)
        with patch.dict(
            sys.modules,
            {"sglang.srt.distributed.device_communicators.symm_workspace": symm_mod},
        ):
            self.assertTrue(mxfp4_pad.install_mxfp4_odd_k_pad())
            self.assertFalse(
                symm_mod.is_symm_workspace_supported("g", SimpleNamespace(type="npu"))
            )
            self.assertEqual(called, [])
            self.assertTrue(
                symm_mod.is_symm_workspace_supported("g", SimpleNamespace(type="cuda"))
            )
            self.assertEqual(called, ["cuda"])


