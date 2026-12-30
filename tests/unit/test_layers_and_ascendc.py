"""Unit tests for layers (RMSNorm), AscendC capture wrappers, and MTP regressions."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sgl_npu_mega.layers.layernorm import RMSNorm


class RMSNormTests(unittest.TestCase):
    def test_with_bias_without_and_with_residual(self):
        norm = RMSNorm(hidden_size=4, dtype=torch.bfloat16, with_bias=True)
        self.assertEqual(norm.bias.dtype, torch.bfloat16)
        with torch.no_grad():
            norm.bias.fill_(2.0)
        x = torch.ones(2, 4, dtype=torch.bfloat16)
        y, passthrough = norm(x, residual=None)
        self.assertTrue(torch.allclose(y, torch.full_like(x, 3.0), atol=1e-2))
        self.assertIs(passthrough, x)

        norm32 = RMSNorm(hidden_size=4, dtype=torch.float32, with_bias=True)
        with torch.no_grad():
            norm32.bias.fill_(1.5)
        x32, res = torch.ones(2, 4), torch.zeros(2, 4)
        fake_npu = NS(npu_add_rms_norm=lambda a, b, w, epsilon: (a + 1.0, torch.ones(2, 1), a + b))
        with patch.dict(sys.modules, {"torch_npu": fake_npu}):
            y32, out_res = norm32(x32, residual=res)
        self.assertTrue(torch.allclose(y32, torch.full_like(x32, 3.5)))
        self.assertTrue(torch.allclose(out_res, x32))


class _NpuDevice:
    def __init__(self, kind="npu"):
        self.type, self.index = kind, None

    def __eq__(self, other):
        return isinstance(other, _NpuDevice) and self.type == other.type


class _NpuTensor:
    """A CPU tensor that reports an NPU device to the wrapper guards."""

    def __init__(self, tensor, device):
        self._tensor, self.device = tensor, device
        self.dtype, self.shape, self.ndim = tensor.dtype, tensor.shape, tensor.ndim

    def is_contiguous(self):
        return self._tensor.is_contiguous()

    def numel(self):
        return self._tensor.numel()

    def reshape(self, *args):
        return _NpuTensor(self._tensor.reshape(*args), self.device)

    def view(self, *args):
        return _NpuTensor(self._tensor.view(*args), self.device)

    def detach(self):
        return _NpuTensor(self._tensor.detach(), self.device)

    def contiguous(self):
        return _NpuTensor(self._tensor.contiguous(), self.device)


class AscendCWrapperTests(unittest.TestCase):
    def test_try_direct_route_propagates_failure_after_quant(self):
        try:
            from sgl_npu_mega.operators.ascendc import moe_init_routing
        except Exception as exc:  # pragma: no cover - depends on bladert/torch_npu
            raise unittest.SkipTest(f"requires bladert: {exc}") from exc

        hidden = NS(shape=(4, 1024), device=NS(type="npu", index=0), dtype=torch.bfloat16)
        fake_npu = NS(npu_dynamic_mx_quant=Mock(return_value=(torch.zeros(4, 1024, dtype=torch.uint8), torch.zeros(4, 16, 2, dtype=torch.uint8))))
        with (
            patch.object(moe_init_routing, "_within_direct_window", return_value=True),
            patch.object(moe_init_routing, "ASCENDC_OPS", "/fake/ascendc_ops.so"),
            patch.object(moe_init_routing, "_vector_blocks", return_value=8),
            patch.dict(sys.modules, {"torch_npu": fake_npu}),
            patch.object(torch.ops.mk_ascendc, "moe_init_routing", Mock(side_effect=RuntimeError("capture failed")), create=True),
            self.assertRaisesRegex(RuntimeError, "capture failed"),
        ):
            moe_init_routing.try_direct_route(hidden, torch.zeros(4, 8, dtype=torch.int32), 256, NS(_release_intermediate_storage=True, retain_output=Mock()))

    def test_pack_scatter_dsa_c8_kv_guards_dispatch_and_detached_alias(self):
        try:
            from sgl_npu_mega.operators.ascendc import pack_scatter_dsa_c8_kv
        except Exception as exc:  # pragma: no cover - depends on bladert/torch_npu
            raise unittest.SkipTest(f"requires bladert/torch_npu: {exc}") from exc

        kv_dim = 512 + 64 * 2 + (512 // 128) * 4
        kv_pool = NS(
            dsa_kv_cache_store_c8=True, quant_block_size=128, kv_lora_rank=512, qk_rope_head_dim=64,
            kv_cache_dim=kv_dim, dtype=torch.uint8, k_buffer=[torch.zeros(16, 1, kv_dim, dtype=torch.uint8)],
            _kv_local_offset=lambda layer_id: layer_id,
        )
        capture, slots = NS(retain_output=Mock()), torch.arange(2, dtype=torch.int32)
        k_nope, k_pe = torch.zeros(2, 512, dtype=torch.bfloat16), torch.zeros(2, 64, dtype=torch.bfloat16)

        with patch.object(pack_scatter_dsa_c8_kv, "ASCENDC_OPS", "/fake/ascendc_ops.so"):
            self.assertFalse(pack_scatter_dsa_c8_kv.try_pack_scatter_dsa_c8_kv(kv_pool, 0, slots, k_nope, k_pe, None))
            self.assertFalse(pack_scatter_dsa_c8_kv.try_pack_scatter_dsa_c8_kv(kv_pool, 0, slots.float(), k_nope, k_pe, capture))

            quant_mock = Mock()
            with patch.object(pack_scatter_dsa_c8_kv.torch_npu, "npu_dynamic_quant", quant_mock):
                self.assertFalse(pack_scatter_dsa_c8_kv.try_pack_scatter_dsa_c8_kv(kv_pool, 0, torch.arange(1, dtype=torch.int32), k_nope, k_pe, capture))
            quant_mock.assert_not_called()

            written = torch.zeros(16, kv_dim, dtype=torch.uint8)
            fake_op = Mock(return_value=written)
            with (
                patch.object(pack_scatter_dsa_c8_kv.torch_npu, "npu_dynamic_quant", return_value=(torch.zeros(8, 128, dtype=torch.uint8), torch.ones(8, dtype=torch.float32))),
                patch.object(torch.ops.mk_ascendc, "pack_scatter_dsa_c8_kv", fake_op, create=True),
            ):
                self.assertTrue(pack_scatter_dsa_c8_kv.try_pack_scatter_dsa_c8_kv(kv_pool, 0, slots, k_nope, k_pe, capture))
            self.assertIsNone(fake_op.call_args.args[4]._base)
            capture.retain_output.assert_called_once_with(written)

            cap_res = pack_scatter_dsa_c8_kv.PackScatterDsaC8KvOp().capture(
                torch.zeros(2, 512, dtype=torch.uint8), torch.zeros(2, 128, dtype=torch.uint8),
                torch.zeros(2, 16, dtype=torch.uint8), slots, written, 2,
            )
            self.assertIs(cap_res.inputs[4], written)
            self.assertIsNot(cap_res.outputs[0], written)
            self.assertIsNone(cap_res.outputs[0]._base)
            self.assertEqual((cap_res.outputs[0].data_ptr(), cap_res.outputs[0].untyped_storage()._cdata),
                             (written.data_ptr(), written.untyped_storage()._cdata))


    def test_pack_scatter_dsa_index_k_guards_and_dispatch(self):
        try:
            from sgl_npu_mega.operators.ascendc import pack_scatter_dsa_index_k
        except Exception as exc:  # pragma: no cover - depends on bladert/torch_npu
            raise unittest.SkipTest(f"requires bladert/torch_npu: {exc}") from exc

        device = _NpuDevice()
        rows, slots = 2, 16
        k = _NpuTensor(torch.zeros(rows, 128, dtype=torch.float8_e4m3fn), device)
        scale = _NpuTensor(torch.zeros(rows, dtype=torch.float32), device)
        slot_mapping = _NpuTensor(torch.arange(rows, dtype=torch.int32), device)
        k_cache = _NpuTensor(torch.zeros(slots, 128, dtype=torch.float8_e4m3fn), device)
        scale_cache = _NpuTensor(torch.zeros(slots, 1, dtype=torch.float32), device)
        capture = NS(retain_output=Mock())

        with patch.object(
            pack_scatter_dsa_index_k, "ASCENDC_OPS", "/fake/ascendc_ops.so"
        ), patch.object(
            pack_scatter_dsa_index_k, "_payload_available", return_value=True
        ):
            # Capture=None, missing payload, non-NPU, bad dtype/layout/geometry decline.
            self.assertIsNone(
                pack_scatter_dsa_index_k.try_pack_scatter_dsa_index_k(
                    None, k_cache, scale_cache, slot_mapping, k, scale
                )
            )
            with patch.object(pack_scatter_dsa_index_k, "ASCENDC_OPS", None):
                self.assertIsNone(
                    pack_scatter_dsa_index_k.try_pack_scatter_dsa_index_k(
                        capture, k_cache, scale_cache, slot_mapping, k, scale
                    )
                )
            with patch.object(
                pack_scatter_dsa_index_k, "_payload_available", return_value=False
            ):
                self.assertIsNone(
                    pack_scatter_dsa_index_k.try_pack_scatter_dsa_index_k(
                        capture, k_cache, scale_cache, slot_mapping, k, scale
                    )
                )
            cpu = _NpuDevice("cpu")
            bad_cases = (
                (
                    _NpuTensor(k._tensor, cpu),
                    scale,
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    _NpuTensor(torch.zeros(rows, 128, dtype=torch.uint8), device),
                    scale,
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    _NpuTensor(torch.zeros(rows, 64, dtype=torch.float8_e4m3fn), device),
                    scale,
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    _NpuTensor(torch.zeros(128, rows, dtype=torch.float8_e4m3fn).t(), device),
                    scale,
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    _NpuTensor(torch.zeros(rows, 1, dtype=torch.bfloat16), device),
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    scale,
                    _NpuTensor(torch.arange(rows, dtype=torch.float32), device),
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    scale,
                    slot_mapping,
                    _NpuTensor(torch.zeros(slots, 64, dtype=torch.float8_e4m3fn), device),
                    scale_cache,
                ),
                (
                    k,
                    scale,
                    slot_mapping,
                    k_cache,
                    _NpuTensor(torch.zeros(slots, 1, dtype=torch.bfloat16), device),
                ),
                (
                    _NpuTensor(torch.zeros(257, 128, dtype=torch.float8_e4m3fn), device),
                    _NpuTensor(torch.zeros(257, dtype=torch.float32), device),
                    _NpuTensor(torch.arange(257, dtype=torch.int32), device),
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    scale,
                    slot_mapping,
                    _NpuTensor(torch.zeros(0, 128, dtype=torch.float8_e4m3fn), device),
                    _NpuTensor(torch.zeros(0, 1, dtype=torch.float32), device),
                ),
                (
                    _NpuTensor(torch.zeros(0, 128, dtype=torch.float8_e4m3fn), device),
                    _NpuTensor(torch.zeros(0, dtype=torch.float32), device),
                    _NpuTensor(torch.arange(0, dtype=torch.int32), device),
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    _NpuTensor(torch.zeros(rows, dtype=torch.float32), cpu),
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    scale,
                    _NpuTensor(torch.arange(rows, dtype=torch.int64), cpu),
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    scale,
                    _NpuTensor(torch.arange(rows + 1, dtype=torch.int64), device),
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    _NpuTensor(torch.zeros(rows, 2, dtype=torch.float32), device),
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    _NpuTensor(
                        torch.zeros(rows * 2, 1, dtype=torch.float32)[::2], device
                    ),
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    scale,
                    slot_mapping,
                    _NpuTensor(
                        torch.zeros(slots, 256, dtype=torch.float8_e4m3fn)[:, ::2],
                        device,
                    ),
                    scale_cache,
                ),
                (
                    k,
                    scale,
                    slot_mapping,
                    _NpuTensor(torch.zeros(slots, 128, dtype=torch.uint8), device),
                    scale_cache,
                ),
                (
                    k,
                    scale,
                    slot_mapping,
                    _NpuTensor(k_cache._tensor, cpu),
                    scale_cache,
                ),
                (
                    k,
                    scale,
                    slot_mapping,
                    k_cache,
                    _NpuTensor(torch.zeros(slots, 2, dtype=torch.float32), device),
                ),
                (
                    k,
                    scale,
                    slot_mapping,
                    k_cache,
                    _NpuTensor(scale_cache._tensor, cpu),
                ),
            )
            for args in bad_cases:
                self.assertIsNone(
                    pack_scatter_dsa_index_k.try_pack_scatter_dsa_index_k(capture, *args)
                )

            written_k = _NpuTensor(torch.zeros(slots, 128, dtype=torch.float8_e4m3fn), device)
            written_scale = _NpuTensor(torch.zeros(slots, 1, dtype=torch.float32), device)
            fake_op = Mock(return_value=(written_k, written_scale))
            with patch.object(
                torch.ops.mk_ascendc,
                "pack_scatter_dsa_index_k",
                fake_op,
                create=True,
            ):
                packed = pack_scatter_dsa_index_k.try_pack_scatter_dsa_index_k(
                    capture, k_cache, scale_cache, slot_mapping, k, scale
                )
            self.assertIsNotNone(packed)
            out_k, out_scale = packed
            self.assertEqual(
                (out_k.dtype, tuple(out_k.shape)), (torch.float8_e4m3fn, (slots, 128))
            )
            self.assertEqual(
                (out_scale.dtype, tuple(out_scale.shape)), (torch.float32, (slots, 1))
            )
            fake_op.assert_called_once()
            args = fake_op.call_args.args
            self.assertEqual(len(args), 6)
            self.assertEqual((args[0].dtype, tuple(args[0].shape)), (torch.float8_e4m3fn, (rows, 128)))
            self.assertEqual((args[1].dtype, tuple(args[1].shape)), (torch.float32, (rows, 1)))
            self.assertEqual((tuple(args[2].shape), args[2].dtype), ((rows,), torch.int32))
            self.assertEqual((args[3].dtype, tuple(args[3].shape)), (torch.float8_e4m3fn, (slots, 128)))
            self.assertEqual((args[4].dtype, tuple(args[4].shape)), (torch.float32, (slots, 1)))
            self.assertEqual(args[5], rows)
            # Detach the view so stacked per-layer cache slices keep distinct IDs.
            self.assertIsNone(args[3]._tensor._base)
            self.assertIsNone(args[4]._tensor._base)
            self.assertEqual(capture.retain_output.call_count, 2)
            capture.retain_output.assert_any_call(written_k)
            capture.retain_output.assert_any_call(written_scale)

            # Real bridge path: [rows, 1] int64 slots and [rows, 1] FP32 scales.
            capture.retain_output.reset_mock()
            fake_op.reset_mock()
            real_slots = _NpuTensor(torch.zeros(rows, 1, dtype=torch.int64), device)
            real_scale = _NpuTensor(torch.zeros(rows, 1, dtype=torch.float32), device)
            with patch.object(
                torch.ops.mk_ascendc,
                "pack_scatter_dsa_index_k",
                fake_op,
                create=True,
            ):
                packed = pack_scatter_dsa_index_k.try_pack_scatter_dsa_index_k(
                    capture, k_cache, scale_cache, real_slots, k, real_scale,
                )
            self.assertIsNotNone(packed)
            args = fake_op.call_args.args
            self.assertEqual(
                (args[1].dtype, tuple(args[1].shape)), (torch.float32, (rows, 1))
            )
            self.assertEqual(
                (args[2].dtype, tuple(args[2].shape)), (torch.int64, (rows,))
            )
            self.assertEqual(args[5], rows)
            self.assertEqual(capture.retain_output.call_count, 2)

            # CaptureResult carries both cache aliases as detached output IDs.
            captured = (
                torch.zeros(rows, 128, dtype=torch.float8_e4m3fn),
                torch.zeros(rows, 1, dtype=torch.float32),
                slot_mapping._tensor,
                torch.zeros(slots, 128, dtype=torch.float8_e4m3fn),
                torch.zeros(slots, 1, dtype=torch.float32),
            )
            cap_res = pack_scatter_dsa_index_k.PackScatterDsaIndexKOp().capture(
                *captured, rows
            )
            self.assertEqual(len(cap_res.inputs), 5)
            self.assertEqual(len(cap_res.outputs), 2)
            for actual, expected in zip(cap_res.inputs, captured, strict=True):
                self.assertIs(actual, expected)
            for out, cache in zip(cap_res.outputs, cap_res.inputs[3:], strict=True):
                self.assertIsNot(out, cache)
                self.assertIsNone(out._base)
                self.assertEqual(out.data_ptr(), cache.data_ptr())
                self.assertEqual(
                    out.untyped_storage()._cdata, cache.untyped_storage()._cdata
                )
            self.assertEqual(cap_res.options["attrs"], {"blocks": rows, "num_slots": slots})

    def test_pack_scatter_dsa_index_k_fold_guards_and_dispatch(self):
        try:
            from sgl_npu_mega.operators.ascendc import pack_scatter_dsa_index_k_fold
        except Exception as exc:  # pragma: no cover - depends on bladert/torch_npu
            raise unittest.SkipTest(f"requires bladert/torch_npu: {exc}") from exc

        device = _NpuDevice()
        cpu = _NpuDevice("cpu")
        rows, slots = 2, 16
        k = _NpuTensor(torch.zeros(rows, 128, dtype=torch.bfloat16), device)
        slot_mapping = _NpuTensor(torch.arange(rows, dtype=torch.int32), device)
        k_cache = _NpuTensor(torch.zeros(slots, 128, dtype=torch.float8_e4m3fn), device)
        scale_cache = _NpuTensor(torch.zeros(slots, 1, dtype=torch.float32), device)
        capture = NS(retain_output=Mock())

        def call(*args, **kwargs):
            return pack_scatter_dsa_index_k_fold.try_pack_scatter_dsa_index_k_fold(
                capture, *args, **kwargs
            )

        with patch.object(
            pack_scatter_dsa_index_k_fold, "ASCENDC_OPS", "/fake/ascendc_ops.so"
        ), patch.object(
            pack_scatter_dsa_index_k_fold, "_payload_available", return_value=True
        ):
            # Capture=None, missing payload, non-NPU, bad dtype/layout/geometry decline.
            self.assertIsNone(
                pack_scatter_dsa_index_k_fold.try_pack_scatter_dsa_index_k_fold(
                    None, k_cache, scale_cache, slot_mapping, k
                )
            )
            with patch.object(pack_scatter_dsa_index_k_fold, "ASCENDC_OPS", None):
                self.assertIsNone(call(k_cache, scale_cache, slot_mapping, k))
            with patch.object(
                pack_scatter_dsa_index_k_fold, "_payload_available", return_value=False
            ):
                self.assertIsNone(call(k_cache, scale_cache, slot_mapping, k))
            bad_cases = (
                # k: device, dtype, width, layout, row window
                (_NpuTensor(k._tensor, cpu), slot_mapping, k_cache, scale_cache),
                (
                    _NpuTensor(torch.zeros(rows, 128, dtype=torch.float32), device),
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    _NpuTensor(torch.zeros(rows, 128, dtype=torch.float8_e4m3fn), device),
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    _NpuTensor(torch.zeros(rows, 64, dtype=torch.bfloat16), device),
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    _NpuTensor(torch.zeros(128, rows, dtype=torch.bfloat16).t(), device),
                    slot_mapping,
                    k_cache,
                    scale_cache,
                ),
                (
                    _NpuTensor(torch.zeros(257, 128, dtype=torch.bfloat16), device),
                    _NpuTensor(torch.arange(257, dtype=torch.int32), device),
                    k_cache,
                    scale_cache,
                ),
                (
                    _NpuTensor(torch.zeros(0, 128, dtype=torch.bfloat16), device),
                    _NpuTensor(torch.arange(0, dtype=torch.int32), device),
                    k_cache,
                    scale_cache,
                ),
                # slot_mapping: dtype, device, length
                (
                    k,
                    _NpuTensor(torch.arange(rows, dtype=torch.float32), device),
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    _NpuTensor(torch.arange(rows, dtype=torch.int64), cpu),
                    k_cache,
                    scale_cache,
                ),
                (
                    k,
                    _NpuTensor(torch.arange(rows + 1, dtype=torch.int64), device),
                    k_cache,
                    scale_cache,
                ),
                # k_cache: device, dtype, width, layout, slot count
                (
                    k,
                    slot_mapping,
                    _NpuTensor(k_cache._tensor, cpu),
                    scale_cache,
                ),
                (
                    k,
                    slot_mapping,
                    _NpuTensor(torch.zeros(slots, 128, dtype=torch.uint8), device),
                    scale_cache,
                ),
                (
                    k,
                    slot_mapping,
                    _NpuTensor(torch.zeros(slots, 64, dtype=torch.float8_e4m3fn), device),
                    scale_cache,
                ),
                (
                    k,
                    slot_mapping,
                    _NpuTensor(
                        torch.zeros(slots, 256, dtype=torch.float8_e4m3fn)[:, ::2],
                        device,
                    ),
                    scale_cache,
                ),
                (
                    k,
                    slot_mapping,
                    _NpuTensor(torch.zeros(0, 128, dtype=torch.float8_e4m3fn), device),
                    _NpuTensor(torch.zeros(0, 1, dtype=torch.float32), device),
                ),
                # scale_cache: device, dtype, shape
                (
                    k,
                    slot_mapping,
                    k_cache,
                    _NpuTensor(scale_cache._tensor, cpu),
                ),
                (
                    k,
                    slot_mapping,
                    k_cache,
                    _NpuTensor(torch.zeros(slots, 1, dtype=torch.bfloat16), device),
                ),
                (
                    k,
                    slot_mapping,
                    k_cache,
                    _NpuTensor(torch.zeros(slots, 2, dtype=torch.float32), device),
                ),
                (
                    k,
                    slot_mapping,
                    k_cache,
                    _NpuTensor(torch.zeros(slots, dtype=torch.float32), device),
                ),
            )
            for args in bad_cases:
                self.assertIsNone(call(*args), msg=f"expected decline for {args}")

            written_k = _NpuTensor(
                torch.zeros(slots, 128, dtype=torch.float8_e4m3fn), device
            )
            written_scale = _NpuTensor(torch.zeros(slots, 1, dtype=torch.float32), device)
            fake_op = Mock(return_value=(written_k, written_scale))
            with patch.object(
                torch.ops.mk_ascendc,
                "pack_scatter_dsa_index_k_fold",
                fake_op,
                create=True,
            ):
                packed = call(k_cache, scale_cache, slot_mapping, k)
            self.assertIsNotNone(packed)
            out_k, out_scale = packed
            self.assertEqual(
                (out_k.dtype, tuple(out_k.shape)), (torch.float8_e4m3fn, (slots, 128))
            )
            self.assertEqual(
                (out_scale.dtype, tuple(out_scale.shape)), (torch.float32, (slots, 1))
            )
            fake_op.assert_called_once()
            args = fake_op.call_args.args
            self.assertEqual(len(args), 6)
            self.assertEqual(
                (args[0].dtype, tuple(args[0].shape)), (torch.bfloat16, (rows, 128))
            )
            self.assertEqual((tuple(args[1].shape), args[1].dtype), ((rows,), torch.int32))
            self.assertEqual(
                (args[2].dtype, tuple(args[2].shape)), (torch.float8_e4m3fn, (slots, 128))
            )
            self.assertEqual(
                (args[3].dtype, tuple(args[3].shape)), (torch.float32, (slots, 1))
            )
            self.assertEqual(args[4], rows)
            self.assertEqual(args[5], 1)
            # Detach the view so stacked per-layer cache slices keep distinct IDs.
            self.assertIsNone(args[2]._tensor._base)
            self.assertIsNone(args[3]._tensor._base)
            self.assertEqual(capture.retain_output.call_count, 2)
            capture.retain_output.assert_any_call(written_k)
            capture.retain_output.assert_any_call(written_scale)

            # fold=0 means the row is already rotated; it reaches the kernel as-is.
            capture.retain_output.reset_mock()
            fake_op.reset_mock()
            with patch.object(
                torch.ops.mk_ascendc,
                "pack_scatter_dsa_index_k_fold",
                fake_op,
                create=True,
            ):
                self.assertIsNotNone(
                    call(k_cache, scale_cache, slot_mapping, k, fold=0)
                )
            self.assertEqual(fake_op.call_args.args[5], 0)

            # Real bridge path: [rows, 1] int64 slots.
            capture.retain_output.reset_mock()
            fake_op.reset_mock()
            real_slots = _NpuTensor(torch.zeros(rows, 1, dtype=torch.int64), device)
            with patch.object(
                torch.ops.mk_ascendc,
                "pack_scatter_dsa_index_k_fold",
                fake_op,
                create=True,
            ):
                self.assertIsNotNone(call(k_cache, scale_cache, real_slots, k))
            args = fake_op.call_args.args
            self.assertEqual(
                (args[1].dtype, tuple(args[1].shape)), (torch.int64, (rows,))
            )
            self.assertEqual(capture.retain_output.call_count, 2)

        # CaptureResult carries both cache aliases as detached output IDs.
        captured = (
            torch.zeros(rows, 128, dtype=torch.bfloat16),
            torch.arange(rows, dtype=torch.int32),
            torch.zeros(slots, 128, dtype=torch.float8_e4m3fn),
            torch.zeros(slots, 1, dtype=torch.float32),
        )
        cap_res = pack_scatter_dsa_index_k_fold.PackScatterDsaIndexKFoldOp().capture(
            *captured, rows, 1
        )
        self.assertEqual(len(cap_res.inputs), 4)
        self.assertEqual(len(cap_res.outputs), 2)
        for actual, expected in zip(cap_res.inputs, captured, strict=True):
            self.assertIs(actual, expected)
        for out, cache in zip(cap_res.outputs, cap_res.inputs[2:], strict=True):
            self.assertIsNot(out, cache)
            self.assertIsNone(out._base)
            self.assertEqual(out.data_ptr(), cache.data_ptr())
            self.assertEqual(
                out.untyped_storage()._cdata, cache.untyped_storage()._cdata
            )
        self.assertEqual(
            cap_res.options["attrs"],
            {"blocks": rows, "num_slots": slots, "fold": 1},
        )

        with self.assertRaises(NotImplementedError):
            pack_scatter_dsa_index_k_fold.PackScatterDsaIndexKFoldOp().eager(
                *captured, rows, 1
            )

    def test_split_last_dim_guards_and_dispatch(self):
        try:
            from sgl_npu_mega.operators.ascendc import split_last_dim
        except Exception as exc:  # pragma: no cover - depends on bladert/torch_npu
            raise unittest.SkipTest(f"requires bladert/torch_npu: {exc}") from exc

        device, capture = _NpuDevice(), object()
        x = _NpuTensor(torch.zeros(25, 1, 64, dtype=torch.bfloat16), device)
        split = split_last_dim.try_split_last_dim
        with patch.object(split_last_dim, "_available", return_value=False):
            self.assertIsNone(split(x, 32, capture))
        with patch.object(split_last_dim, "_available", return_value=True):
            self.assertIsNone(split(x, 32, None))
            for tensor, width in (
                (_NpuTensor(x._tensor, _NpuDevice("cpu")), 32),
                (_NpuTensor(x._tensor.float(), device), 32),
                (_NpuTensor(torch.zeros(0, 64, dtype=torch.bfloat16), device), 32),
                (_NpuTensor(torch.zeros(1, 8208, dtype=torch.bfloat16), device), 32),
                (x, 8), (x, 0), (x, 64),
            ):
                self.assertIsNone(split(tensor, width, capture))
            op = Mock(return_value=(torch.zeros(25, 16), torch.zeros(25, 48)))
            with patch.object(torch.ops.mk_ascendc, "split_last_dim", op, create=True):
                first, second = split(x, 16, capture)
            source, width, blocks = op.call_args.args
            self.assertEqual((tuple(source.shape), width, blocks), ((25, 64), 16, 24))
            self.assertEqual((tuple(first.shape), tuple(second.shape)), ((25, 1, 16), (25, 1, 48)))

        result = split_last_dim.SplitLastDimOp().capture(torch.zeros(2, 64, dtype=torch.bfloat16), 16, 2)
        self.assertEqual([tuple(t.shape) for t in result.outputs], [(2, 16), (2, 48)])
        self.assertEqual(result.options["attrs"], {"first_width": 16, "blocks": 2})


class RegressionTests(unittest.TestCase):
    def test_server_geometry_reads_model_config_when_context_length_is_none(self):
        from sgl_npu_mega.integration import policy

        policy._reset_page_geometry_cache()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "config.json").write_text(json.dumps({"max_position_embeddings": 202752}), encoding="utf-8")
                with patch.object(policy, "_read_server_args", return_value=NS(page_size=128, context_length=None, model_path=tmp)):
                    self.assertEqual(policy.page_slots(), 2048)
        finally:
            policy._reset_page_geometry_cache()

    def test_stage_target_rejects_non_contiguous_output_hidden(self):
        try:
            from sgl_npu_mega.models.glm52.target_metadata import stage_target
        except Exception as exc:  # pragma: no cover - depends on triton
            raise unittest.SkipTest(f"requires triton: {exc}") from exc

        non_contig = torch.zeros((4, 2), dtype=torch.bfloat16).t()
        buffers = NS(previous_hidden_states=non_contig, block_tables=torch.zeros((2, 16), dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, "contiguous output buffer"):
            stage_target(
                buffers, ids=torch.tensor([1, 2], dtype=torch.int32), positions=torch.tensor([0, 0], dtype=torch.int32),
                slots=torch.zeros((2, 2), dtype=torch.int32), request_indices=torch.tensor([0, 1], dtype=torch.int32),
                table=torch.zeros((2, 16), dtype=torch.int32), rope=torch.zeros((8, 64), dtype=torch.bfloat16),
                page_size=16, steps=2, hidden=torch.zeros((2, 4), dtype=torch.bfloat16),
            )

    def test_mtp_final_hidden_retained_under_release_capture(self):
        try:
            from bladert.graph.capture.dag import MegaCapture
            from bladert.graph.ops.base import OpNode
            from sgl_npu_mega.models.glm52 import glm5_2_mtp as mtp
        except Exception as exc:  # pragma: no cover - depends on bladert/torch_npu
            raise unittest.SkipTest(f"requires bladert/torch_npu: {exc}") from exc

        class _NoAuxCapture(MegaCapture):
            _installs_aux = False

        cap = _NoAuxCapture()
        cap._release_intermediate_storage = True

        class _FakeMtp(torch.nn.Module):
            num_mtp_layers, index_share_for_mtp_iteration = 1, False

            def forward(self, info, positions, token_hidden, prev_hidden, **kw):
                out = torch.ones_like(prev_hidden)
                cap.record(OpNode.from_capture(op_name="fake_norm", inputs=[prev_hidden], outputs=[out], kernel_bundle=None))
                return out, out, None

            def compute_logits(self, hidden, step, *, normalized=False):
                logits = torch.zeros(hidden.shape[0], 8, dtype=torch.float32)
                logits[:, 3] = 1.0
                cap.record(OpNode.from_capture(op_name="fake_head", inputs=[hidden], outputs=[logits], kernel_bundle=None))
                return logits

        proposer = mtp.Glm52MTPProposer(_FakeMtp(), lambda ids: ids.float().unsqueeze(-1))
        proposer.identity_recurrent_sampling = proposer.skip_position_zero_mask = True
        info = NS(kv_seq_len=torch.tensor([4]), index_rope_positions=torch.tensor([1]))
        with patch.object(mtp, "_write_draft_token", side_effect=lambda buf, step, tok: buf), cap:
            out = proposer(
                info, torch.tensor([1], dtype=torch.int32), torch.tensor([1], dtype=torch.int64),
                torch.ones((1, 4)), torch.tensor([0], dtype=torch.int64), num_spec_steps=2,
                next_batch_infos=[info], draft_token_ids_tensor=torch.zeros((2, 1), dtype=torch.int32),
                later_sample_indices=torch.tensor([0], dtype=torch.int64),
            )
            cap.retain_output(out.final_hidden_states)
        self.assertGreater(out.final_hidden_states.untyped_storage().nbytes(), 0)

    def test_mtp_shared_head_w8a8_quant_and_seed_topk_reuse(self):
        try:
            from sgl_npu_mega.models.glm52.glm5_2_kernel import Glm52MegaKernel
            from sgl_npu_mega.models.glm52.glm5_2_mtp import Glm52MTPProposer, Glm52MTPSharedHead
            from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo, ModelArgsGLM5, classify_tensor_field
        except Exception as exc:  # pragma: no cover - depends on torch_npu
            raise unittest.SkipTest(f"requires torch_npu: {exc}") from exc

        with patch("torch.distributed.get_world_size", side_effect=AssertionError("called")):
            head = Glm52MTPSharedHead(ModelArgsGLM5(hidden_size=16, vocab_size=32), tp_size=1, tp_rank=0)
        self.assertEqual(tuple(head.head.weight.shape), (32, 16))

        args = ModelArgsGLM5(hidden_size=64, moe_intermediate_size=32, n_routed_experts=2, num_nextn_predict_layers=1, routed_expert_quantization="auto")
        Glm52MegaKernel._configure_routed_expert_quantization(args, {"model.layers.0.mlp.experts.w13_weight": torch.empty((2, 64, 64), dtype=torch.float8_e4m3fn)}, tp_size=1)
        self.assertEqual(args.routed_expert_quantization, "w8a8_mxfp8")

        self.assertEqual(classify_tensor_field("seed_topk_indices", 2, 2, 2), "request")
        seed, calls = torch.arange(8, dtype=torch.int32).view(2, 1, 1, 4), []

        class _FakeMtp(torch.nn.Module):
            index_share_for_mtp_iteration = True

            def forward(self, info, positions, token_hidden, prev_hidden, spec_step_idx=0, prev_topk_indices=None, force_reuse_topk=None, mask_position_zero=True):
                calls.append((spec_step_idx, force_reuse_topk, prev_topk_indices, info.kv_seq_len))
                return prev_hidden, prev_hidden, prev_topk_indices

            def compute_logits(self, hidden, spec_step_idx=0, *, normalized=False):
                return torch.arange(16, dtype=torch.float32).view(2, 8)

        proposer = Glm52MTPProposer(_FakeMtp(), lambda ids: torch.zeros(ids.shape[0], 4))
        proposer.identity_recurrent_sampling = True
        kv0, kv1 = torch.tensor([10, 20], dtype=torch.int32), torch.tensor([11, 21], dtype=torch.int32)
        make_fbi = lambda kv, st: ForwardBatchInfo(
            None, [], [], 1, torch.zeros((2, 4), dtype=torch.int32), torch.zeros((2, 1), dtype=torch.int64),
            kv, torch.ones(2, dtype=torch.int32), 2, None, index_rope_positions=torch.tensor([10, 20]), seed_topk_indices=st,
        )
        out = proposer(
            make_fbi(kv0, seed), torch.tensor([1, 2], dtype=torch.int32), torch.tensor([10, 20], dtype=torch.int64),
            torch.zeros(2, 4), torch.tensor([0, 1], dtype=torch.int64), num_spec_steps=2,
            next_batch_infos=(make_fbi(kv1, None),), draft_token_ids_tensor=torch.zeros((2, 2), dtype=torch.int32),
            later_sample_indices=torch.tensor([0, 1], dtype=torch.int64),
        )
        self.assertEqual((len(calls), calls[0][1], calls[1][1]), (2, True, True))
        self.assertIs(calls[0][2], seed)
        self.assertIs(calls[1][2], seed)
        self.assertIs(calls[1][3], kv0)
        self.assertIs(out.first_topk_indices, seed)


if __name__ == "__main__":
    unittest.main()
