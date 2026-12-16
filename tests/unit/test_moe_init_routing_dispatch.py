"""Dispatch-window tests for the capture-only MoE routing operator."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "sgl_npu_mega" / "operators" / "ascendc" / "moe_init_routing.py"


@unittest.skipUnless(importlib.util.find_spec("bladert") and importlib.util.find_spec("torch_npu"), "requires native routing")
def test_native_routing_reuses_scratch_and_keeps_inverse_map():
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


class _FakeOpType:
    @staticmethod
    def register(_name):
        return object()


class _FakeKernelType:
    AscendC_VEC = object()


def _fake_modules():
    torch = types.ModuleType("torch")
    torch.bfloat16 = object()
    torch.int32 = object()
    torch.int64 = object()
    torch.uint8 = object()
    torch.float8_e4m3fn = object()
    torch.float8_e8m0fnu = object()
    torch.Tensor = object
    ops = types.ModuleType("bladert.graph.ops")
    ops.AscendCOp = type("AscendCOp", (), {})
    ops.CaptureResult = type("CaptureResult", (), {})
    ops.KernelType = _FakeKernelType
    ops.OpType = _FakeOpType

    def register(*_args, **_kwargs):
        def decorate(cls):
            return cls

        return decorate

    ops.register = register
    bladert = types.ModuleType("bladert")
    bladert.__path__ = []
    graph = types.ModuleType("bladert.graph")
    graph.__path__ = []
    graph.ops = ops
    payload = types.ModuleType("sgl_npu_mega.operators.ascendc._payload")
    payload.ASCENDC_OPS = None
    modules = {
        "bladert": bladert,
        "bladert.graph": graph,
        "bladert.graph.ops": ops,
        "torch": torch,
        "sgl_npu_mega": types.ModuleType("sgl_npu_mega"),
        "sgl_npu_mega.operators": types.ModuleType("sgl_npu_mega.operators"),
        "sgl_npu_mega.operators.ascendc": types.ModuleType(
            "sgl_npu_mega.operators.ascendc"
        ),
        "sgl_npu_mega.operators.ascendc._payload": payload,
    }
    for module in modules.values():
        if not hasattr(module, "__path__"):
            module.__path__ = []
    return modules


class DirectRouteWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(sys.modules, _fake_modules()):
            spec = importlib.util.spec_from_file_location(
                "_moe_init_routing_under_test", MODULE_PATH
            )
            cls.module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.module)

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

    def _within(self, hidden, ids, experts, capture=None, *, max_routes=None):
        return self.module._within_direct_window(
            hidden, ids, experts, _Capture() if capture is None else capture,
            max_routes=self.module.DIRECT_ROUTE_MAX_ROUTES if max_routes is None else max_routes,
        )

    def test_default_window_protects_glm52_and_allows_model_override(self):
        self.assertEqual(self.module.DIRECT_ROUTE_MAX_ROUTES, 128)
        # Default GLM-5.3 window rejects >128 routes.
        self.assertFalse(self._within(*self._inputs(17, 6144, 8)))
        # GLM-5.3-Flash can opt into up to 512 routes (and up to hard limit 1024).
        for rows, topk in ((1, 8), (6, 8), (48, 8), (64, 8)):
            with self.subTest(rows=rows, topk=topk):
                self.assertTrue(self._within(*self._inputs(rows, 4096, topk), max_routes=512))
        self.assertFalse(self._within(*self._inputs(65, 4096, 8), max_routes=512))
        self.assertTrue(self._within(*self._inputs(128, 4096, 8), max_routes=1024))
        self.assertFalse(self._within(*self._inputs(129, 4096, 8), max_routes=2048))

    def test_activation_reuse_is_explicit_and_keeps_four_argument_entry(self):
        mod = self.module
        quant, scale, ids = Mock(shape=(8, 4096)), Mock(shape=(8, 64, 2)), Mock(shape=(8, 8))
        with patch.object(mod.torch, "empty", create=True), patch.object(mod, "CaptureResult") as result:
            for options, expected in (({}, 0), ({"share_rows": 1}, 1)):
                mod.MoeInitRoutingOp().capture(quant, scale, ids, 288, 64, **options)
                self.assertEqual(result.call_args.kwargs["options"]["attrs"]["share_rows"], expected)
        root = MODULE_PATH.parent / "src/moe_init_routing/register"
        kernel = (root / "op_kernel/moe_init_routing.h").read_text(encoding="utf-8")
        self.assertNotIn("verifyRows", kernel)
        self.assertNotIn("width == 4096", kernel)
        self.assertIn("tiling->shareRows", kernel)
        entry = (root / "op_kernel/moe_init_routing.cpp").read_text(encoding="utf-8")
        self.assertEqual(len(entry.split("moe_init_routing_impl_v2(", 1)[1].split(")", 1)[0].split(",")), 4)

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
        torch_npu = types.ModuleType("torch_npu")
        torch_npu.npu_dynamic_mx_quant = missing
        with (
            patch.object(self.module, "ASCENDC_OPS", object()),
            patch.dict(sys.modules, {"torch_npu": torch_npu}),
            self.assertLogs(self.module.logger, level="WARNING"),
        ):
            self.assertIsNone(
                self.module.try_direct_route(hidden, ids, experts, _Capture())
            )
        missing.assert_called_once()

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


if __name__ == "__main__":
    unittest.main()
