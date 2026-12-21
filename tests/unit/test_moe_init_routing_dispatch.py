"""Dispatch-window tests for the capture-only MoE routing operator."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "sgl_npu_mega" / "operators" / "ascendc" / "moe_init_routing.py"
)


class _Device:
    def __init__(self, kind: str):
        self.type = kind

    def __eq__(self, other):
        return isinstance(other, _Device) and self.type == other.type


class _Tensor:
    def __init__(self, shape, dtype, device, *, ndim=2, contiguous=True):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.ndim, self._contiguous = ndim, contiguous

    def is_contiguous(self):
        return self._contiguous


class _Capture:
    def __init__(self, release=True):
        self._release_intermediate_storage = release


def _fake_modules():
    torch = types.ModuleType("torch")
    for name in ("bfloat16", "int32", "uint8", "float8_e4m3fn", "float8_e8m0fnu"):
        setattr(torch, name, object())
    torch.Tensor = object
    ops = types.ModuleType("bladert.graph.ops")
    ops.AscendCOp = type("AscendCOp", (), {})
    ops.CaptureResult = type("CaptureResult", (), {})
    ops.KernelType = types.SimpleNamespace(AscendC_VEC=object())
    ops.OpType = types.SimpleNamespace(register=staticmethod(lambda _n: object()))
    ops.register = lambda *_a, **_kw: (lambda cls: cls)
    bladert, graph = types.ModuleType("bladert"), types.ModuleType("bladert.graph")
    graph.ops = ops
    payload = types.ModuleType("sgl_npu_mega.operators.ascendc._payload")
    payload.ASCENDC_OPS = None
    modules = {
        "bladert": bladert, "bladert.graph": graph, "bladert.graph.ops": ops,
        "torch": torch, "sgl_npu_mega": types.ModuleType("sgl_npu_mega"),
        "sgl_npu_mega.operators": types.ModuleType("sgl_npu_mega.operators"),
        "sgl_npu_mega.operators.ascendc": types.ModuleType("sgl_npu_mega.operators.ascendc"),
        "sgl_npu_mega.operators.ascendc._payload": payload,
    }
    for mod in modules.values():
        mod.__path__ = []
    return modules


class DirectRouteWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(sys.modules, _fake_modules()):
            spec = importlib.util.spec_from_file_location("_moe_init_routing_under_test", MODULE_PATH)
            cls.module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.module)

    def _inputs(self, rows, width, topk, *, experts=256, device_type="npu", **kw):
        device = _Device(device_type)
        hidden = _Tensor(
            (rows, width), self.module.torch.bfloat16, device,
            contiguous=kw.get("hidden_contiguous", True), ndim=kw.get("hidden_ndim", 2),
        )
        ids = _Tensor(
            (rows, topk), self.module.torch.int32, device,
            contiguous=kw.get("ids_contiguous", True),
        )
        return hidden, ids, experts

    def test_native_routing_reuses_scratch_and_keeps_inverse_map(self):
        try:
            from sgl_npu_mega.operators.native.moe_init_routing_v3 import MoeInitRoutingV3
        except Exception as exc:  # pragma: no cover - requires bladert
            self.skipTest(f"requires bladert: {exc}")
        self.assertEqual(len(MoeInitRoutingV3), 2)
        for route in MoeInitRoutingV3:
            self.assertTrue(route.reuse_workspace)
            self.assertEqual(route.retained_outputs, {"expanded_row_idx"})
            self.assertTrue(route.contract["resident_vector_sync"])

    def test_window_boundaries_and_contract_guards(self):
        for rows, topk, ok in ((1, 8, True), (16, 8, True), (128, 1, True), (17, 8, False), (129, 1, False), (0, 8, False)):
            with self.subTest(rows=rows, topk=topk):
                self.assertEqual(self.module._within_direct_window(*self._inputs(rows, 6144, topk), _Capture()), ok)
        for inputs, cap in (
            (self._inputs(8, 1025, 8), _Capture()),
            (self._inputs(8, 6144, 8, experts=6), _Capture()),
            (self._inputs(8, 6144, 8, device_type="cpu"), _Capture()),
            (self._inputs(8, 6144, 8, hidden_contiguous=False), _Capture()),
            (self._inputs(8, 6144, 8, hidden_ndim=3), _Capture()),
            (self._inputs(8, 6144, 8, ids_contiguous=False), _Capture()),
            (self._inputs(8, 6144, 8), _Capture(release=False)),
            (self._inputs(8, 6144, 8), None),
        ):
            self.assertFalse(self.module._within_direct_window(*inputs, cap))

    def test_missing_payload_warns_once_and_quant_failure_falls_back(self):
        inputs = self._inputs(8, 6144, 8)
        self.module._payload_warning_emitted = False
        with self.assertLogs(self.module.logger, level="WARNING") as logs:
            self.assertIsNone(self.module.try_direct_route(*inputs, _Capture()))
        self.assertEqual(len(logs.output), 1)
        self.assertIn("operator payload is missing", logs.output[0])
        with patch.object(self.module.logger, "warning") as warn:
            self.assertIsNone(self.module.try_direct_route(*inputs, _Capture()))
        warn.assert_not_called()

        missing = Mock(side_effect=RuntimeError("quant unavailable"))
        torch_npu = types.ModuleType("torch_npu")
        torch_npu.npu_dynamic_mx_quant = missing
        with (
            patch.object(self.module, "ASCENDC_OPS", object()),
            patch.dict(sys.modules, {"torch_npu": torch_npu}),
            self.assertLogs(self.module.logger, level="WARNING"),
        ):
            self.assertIsNone(self.module.try_direct_route(*inputs, _Capture()))
        missing.assert_called_once()


if __name__ == "__main__":
    unittest.main()
