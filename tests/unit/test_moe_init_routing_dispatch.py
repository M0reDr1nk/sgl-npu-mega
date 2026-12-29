"""Dispatch-window tests for the capture-only MoE routing operator."""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from tests.unit.fixtures.graph_backend import ascendc_wrapper
from tests.unit.fixtures.npu import require


def test_native_routing_reuses_scratch_and_keeps_inverse_map():
    require("bladert", "torch_npu")

    from sgl_npu_mega.operators.native.moe_init_routing_v3 import MoeInitRoutingV3

    assert len(MoeInitRoutingV3) == 2
    for route in MoeInitRoutingV3:
        assert route.reuse_workspace
        assert route.retained_outputs == {"expanded_row_idx"}
        assert route.contract["resident_vector_sync"]


class _Device:
    def __init__(self, kind: str):
        self.type = kind

    def __eq__(self, other):
        return isinstance(other, _Device) and self.type == other.type

    def __ne__(self, other):
        return not self == other


class _Tensor:
    def __init__(
        self,
        shape,
        dtype,
        device,
        *,
        ndim=2,
        contiguous=True,
    ):
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.ndim = ndim
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous


class _Capture:
    def __init__(self, release=True):
        self._release_intermediate_storage = release


class DirectRouteWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with ascendc_wrapper("moe_init_routing", register_module=True, restore_parents=True) as wrapper:
            cls.module = wrapper

    def _inputs(self, rows, width, topk, *, experts=256, device_type="npu", **kwargs):
        torch = self.module.torch
        device = _Device(device_type)
        hidden = _Tensor(
            (rows, width),
            torch.bfloat16,
            device,
            contiguous=kwargs.get("hidden_contiguous", True),
            ndim=kwargs.get("hidden_ndim", 2),
        )
        expert_ids = _Tensor(
            (rows, topk),
            torch.int32,
            device,
            contiguous=kwargs.get("ids_contiguous", True),
        )
        return hidden, expert_ids, experts

    def _within(self, hidden, ids, experts, capture=None):
        return self.module._within_direct_window(
            hidden, ids, experts, _Capture() if capture is None else capture
        )

    def test_accepts_exact_route_boundary(self):
        for rows, topk in ((1, 8), (16, 8), (128, 1)):
            with self.subTest(rows=rows, topk=topk):
                hidden, ids, experts = self._inputs(rows, 6144, topk)
                self.assertTrue(self._within(hidden, ids, experts))

    def test_rejects_routes_beyond_the_window(self):
        for rows, topk in ((17, 8), (129, 1), (0, 8)):
            with self.subTest(rows=rows, topk=topk):
                hidden, ids, experts = self._inputs(rows, 6144, topk)
                self.assertFalse(self._within(hidden, ids, experts))

    def test_share_rows_covers_verify_up_to_512_routes_only(self):
        for rows, eligible in ((64, True), (65, False)):
            with self.subTest(rows=rows):
                hidden, ids, experts = self._inputs(rows, 4096, 8)
                self.assertEqual(self.module._within_direct_window(hidden, ids, experts, _Capture(), share_rows=True, max_routes=512), eligible)

    def test_shared_ub_histogram_alignment_and_budget(self):
        ub = self.module._shared_ub_bytes
        for experts, histogram in ((4, 32), (8, 32), (12, 64)):
            with self.subTest(experts=experts):
                self.assertEqual(ub(8, experts, 1024), 64 + 2 * histogram + 8 * experts + 2 * (1024 + 32))
        for rows, offset in ((5, -64), (6, 0), (7, 64)):
            with self.subTest(rows=rows):
                width = 114 * 1024
                self.assertEqual(ub(rows * 8, 288, width), 240 * 1024 + offset)
                args = self._inputs(rows, width, 8, experts=288)
                self.assertEqual(self.module._within_direct_window(*args, _Capture(), share_rows=True), offset <= 0)

    def test_rejects_shape_and_metadata_outside_the_contract(self):
        cases = (
            (self._inputs(8, 1025, 8), None),
            (self._inputs(8, 6144, 8, experts=6), None),
            (self._inputs(8, 6144, 8, device_type="cpu"), None),
            (self._inputs(8, 6144, 8, hidden_contiguous=False), None),
            (self._inputs(8, 6144, 8, hidden_ndim=3), None),
            (self._inputs(8, 6144, 8, ids_contiguous=False), None),
            (self._inputs(8, 6144, 8), _Capture(release=False)),
            (self._inputs(8, 6144, 8), None),
        )
        for (hidden, ids, experts), capture in cases:
            with self.subTest(shape=hidden.shape, experts=experts):
                if capture is None:
                    self.assertFalse(
                        self.module._within_direct_window(hidden, ids, experts, None)
                    )
                else:
                    self.assertFalse(self._within(hidden, ids, experts, capture))

    def test_missing_payload_and_quant_failure_fall_back(self):
        hidden, ids, experts = self._inputs(8, 6144, 8)
        self.module._payload_warning_emitted = False
        self.assertIsNone(
            self.module.try_direct_route(hidden, ids, experts, _Capture())
        )

        missing = Mock(side_effect=RuntimeError("quant unavailable"))
        torch_npu = NS(npu_dynamic_mx_quant=missing)
        with (
            patch.object(self.module, "ASCENDC_OPS", object()),
            patch.dict(sys.modules, {"torch_npu": torch_npu}),
            self.assertLogs(self.module.logger, level="WARNING"),
        ):
            self.assertIsNone(
                self.module.try_direct_route(hidden, ids, experts, _Capture())
            )
        missing.assert_called_once()

    def test_route_failure_after_quantization_propagates(self):
        args = self._inputs(1, 1024, 8)
        quant = Mock(return_value=(object(), torch.empty(32, dtype=torch.uint8)))
        route = Mock(side_effect=RuntimeError("routing failed"))
        with (
            patch.object(self.module, "ASCENDC_OPS", object()),
            patch.object(self.module, "_vector_blocks", return_value=64),
            patch.object(torch.ops.mk_ascendc, "moe_init_routing", route, create=True),
            patch.dict(sys.modules, {"torch_npu": NS(npu_dynamic_mx_quant=quant)}),
            self.assertRaisesRegex(RuntimeError, "routing failed"),
        ):
            self.module.try_direct_route(*args, _Capture())
        quant.assert_called_once()
        route.assert_called_once()

    def test_route_quantization_scale_and_capture_attributes(self):
        for share_rows, rows, width, experts, blocks in (
            (False, 4, 1024, 256, 8), (True, 64, 4096, 288, 72),
        ):
            with self.subTest(share_rows=share_rows):
                hidden, ids, _ = self._inputs(rows, width, 8, experts=experts)
                groups = width // 64
                scale = torch.empty(rows, groups, 2, dtype=torch.uint8)
                if not share_rows:
                    scale = torch.arange(128, dtype=torch.uint8).view(4, 32).t()
                    with self.assertRaises(RuntimeError):
                        scale.view(rows, groups, 2)
                quantized = torch.empty(rows, width, dtype=torch.uint8)
                expanded = torch.empty(rows * 8, groups, 2, dtype=torch.uint8)
                inverse, counts = object(), object()
                route = Mock(return_value=(quantized, expanded, inverse, counts))
                quant = Mock(return_value=(quantized, scale))
                capture = _Capture()
                capture.retain_output = Mock()
                options = {"share_rows": True, "max_routes": 512} if share_rows else {}
                with (
                    patch.object(self.module, "ASCENDC_OPS", object()),
                    patch.object(self.module, "_vector_blocks", return_value=blocks),
                    patch.object(torch.ops.mk_ascendc, "moe_init_routing", route, create=True),
                    patch.dict(sys.modules, {"torch_npu": NS(npu_dynamic_mx_quant=quant)}),
                ):
                    out, row_idx, group_counts, out_scale = self.module.try_direct_route(
                        hidden, ids, experts, capture, **options,
                    )
                x, packed, *attrs = route.call_args.args
                self.assertIs(x, quantized)
                self.assertEqual(attrs, [ids, experts, blocks, int(share_rows)])
                if share_rows:
                    self.assertEqual(packed.data_ptr(), scale.data_ptr())
                else:
                    torch.testing.assert_close(packed, scale.reshape(rows, groups, 2))
                self.assertIs(out, quantized)
                self.assertEqual((row_idx, group_counts, out_scale.dtype), (inverse, counts, torch.float8_e8m0fnu))
                capture.retain_output.assert_called_once_with(inverse)
                quant.assert_called_once_with(hidden, dst_type=torch.float8_e4m3fn, scale_alg=1)
                op = self.module.MoeInitRoutingOp()
                self.assertIn("int share_rows=0", op.schema)
                capture_args = {"share_rows": 1} if share_rows else {}
                captured = op.capture(quantized, packed, torch.empty(rows, 8, dtype=torch.int32),
                                      experts, blocks, **capture_args)
                self.assertEqual(captured.options["attrs"], dict(
                    num_experts=experts, blocks=blocks, share_rows=int(share_rows),
                ))

    def test_share_rows_limits_apply_only_to_aligned_row_sharing(self):
        for rows, width, topk, share_rows, expected in (
            (17, 4096, 8, False, False),
            (33, 4096, 4, True, False),
            (1, 128 * 1024, 8, True, False),
            (1, 128 * 1024, 8, False, True),
            (1, 0, 8, True, False),
        ):
            with self.subTest(rows=rows, width=width, topk=topk, share_rows=share_rows):
                hidden, ids, experts = self._inputs(rows, width, topk)
                self.assertEqual(
                    self.module._within_direct_window(hidden, ids, experts, _Capture(), share_rows=share_rows, max_routes=512),
                    expected,
                )

    def test_missing_payload_warns_once_and_keeps_serving(self):
        hidden, ids, experts = self._inputs(8, 6144, 8)
        self.module._payload_warning_emitted = False
        with self.assertLogs(self.module.logger, level="WARNING") as logs:
            self.assertIsNone(
                self.module.try_direct_route(hidden, ids, experts, _Capture())
            )
        self.assertEqual(len(logs.output), 1)
        self.assertIn("operator payload is missing", logs.output[0])
        with patch.object(self.module.logger, "warning") as warn:
            self.assertIsNone(
                self.module.try_direct_route(hidden, ids, experts, _Capture())
            )
        warn.assert_not_called()


    def test_try_direct_route_gates_share_rows_above_direct_limit(self):
        for rows, expected_flag in ((6, 0), (16, 0), (24, 1)):
            with self.subTest(rows=rows):
                hidden, ids, experts = self._inputs(rows, 6144, 8)
                quantized = torch.empty(rows, 6144, dtype=torch.uint8)
                scale = torch.empty(rows, 6144 // 64, 2, dtype=torch.uint8)
                inverse = object()
                counts = object()
                quant = Mock(return_value=(quantized, scale))
                route = Mock(return_value=(quantized, scale, inverse, counts))
                capture = Mock(_release_intermediate_storage=True)
                with (
                    patch.object(self.module, "ASCENDC_OPS", object()),
                    patch.object(self.module, "_vector_blocks", return_value=64),
                    patch.object(torch.ops.mk_ascendc, "moe_init_routing", route, create=True),
                    patch.dict(sys.modules, {"torch_npu": NS(npu_dynamic_mx_quant=quant)}),
                ):
                    self.module.try_direct_route(
                        hidden, ids, experts, capture,
                        share_rows=True, max_routes=self.module.SHARE_ROWS_MAX_ROUTES,
                    )
                _, _, *attrs = route.call_args.args
                self.assertEqual(attrs, [ids, experts, 64, expected_flag])


if __name__ == "__main__":
    unittest.main()
