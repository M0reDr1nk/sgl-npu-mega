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


def test_native_routing_reuses_scratch_and_keeps_inverse_map():
    try:
        from sgl_npu_mega.operators.native.moe_init_routing_v3 import MoeInitRoutingV3
    except ModuleNotFoundError as exc:
        if exc.name not in ("bladert", "torch_npu"):
            raise
        raise unittest.SkipTest(f"requires {exc.name}") from exc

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

    def test_flash_opt_in_covers_verify_up_to_512_routes_only(self):
        for rows, eligible in ((1, True), (6, True), (24, True), (48, True),
                               (64, True), (65, False), (96, False)):
            with self.subTest(rows=rows):
                hidden, ids, experts = self._inputs(rows, 4096, 8, experts=288)
                self.assertEqual(self.module._within_direct_window(
                    hidden, ids, experts, _Capture(), max_routes=512,
                ), eligible)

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

    def test_post_quant_failure_does_not_append_an_sdk_fallback(self):
        hidden, ids, experts = self._inputs(6, 4096, 8, experts=288)
        quantized = object()
        scale = Mock(dtype=self.module.torch.uint8)
        quantize = Mock(return_value=(quantized, scale))
        failed_route = Mock(side_effect=RuntimeError("capture rejected"))
        torch_npu = types.SimpleNamespace(npu_dynamic_mx_quant=quantize)
        torch_ops = types.SimpleNamespace(mk_ascendc=types.SimpleNamespace(moe_init_routing=failed_route))
        with (
            patch.object(self.module, "ASCENDC_OPS", object()),
            patch.object(self.module, "_vector_blocks", return_value=8),
            patch.object(self.module.torch, "ops", torch_ops, create=True),
            patch.dict(sys.modules, {"torch_npu": torch_npu}),
            self.assertRaisesRegex(RuntimeError, "capture rejected"),
        ):
            self.module.try_direct_route(hidden, ids, experts, _Capture(), share_rows=True, max_routes=512)
        quantize.assert_called_once_with(hidden, dst_type=self.module.torch.float8_e4m3fn, scale_alg=1)
        scale.view.assert_called_once_with(6, 64, 2)
        failed_route.assert_called_once_with(quantized, scale.view.return_value, ids, 288, 8, 1)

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
