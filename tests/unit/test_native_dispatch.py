"""Capture dispatch guards for ScalarType encodings and aten::cat."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

try:
    import torch
    import bladert  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires torch, bladert: {exc}") from exc

from sgl_npu_mega.operators.native._helpers import (
    FLOAT8_E4M3FN_DST_TYPE,
    GE_FLOAT8_E4M3FN,
    LEGACY_TORCH_FLOAT8_E4M3FN,
)
from sgl_npu_mega.operators.native.concat import ConcatD, _CatDispatch


class ScalarTypeMapTests(unittest.TestCase):
    def test_fp8_dst_type_map_covers_live_encodings(self):
        self.assertEqual(FLOAT8_E4M3FN_DST_TYPE[LEGACY_TORCH_FLOAT8_E4M3FN], GE_FLOAT8_E4M3FN)
        self.assertEqual(FLOAT8_E4M3FN_DST_TYPE[torch.float8_e4m3fn], GE_FLOAT8_E4M3FN)
        try:
            import torch_npu
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"requires torch_npu: {exc}")
        self.assertEqual(FLOAT8_E4M3FN_DST_TYPE[torch_npu.float8_e4m3fn], GE_FLOAT8_E4M3FN)


class CatDispatchTests(unittest.TestCase):
    def setUp(self):
        self.dispatch = _CatDispatch()
        self.capture = object()
        self.function = SimpleNamespace(name=lambda: "aten::cat")

    def test_two_bf16_tensors_use_concatd(self):
        left = torch.zeros(2, 512, dtype=torch.bfloat16)
        right = torch.zeros(2, 64, dtype=torch.bfloat16)
        ConcatD.capture_torch = Mock(return_value="bf16")
        try:
            result = self.dispatch.capture_torch(
                self.capture, self.function, ([left, right], -1), {}
            )
        finally:
            del ConcatD.capture_torch
        self.assertEqual(result, "bf16")

    def test_three_uint8_tensors_are_rejected(self):
        from bladert.graph.capture.registry import UnsupportedNativeCapture

        tensors = [
            torch.zeros(2, 512, dtype=torch.uint8),
            torch.zeros(2, 128, dtype=torch.uint8),
            torch.zeros(2, 16, dtype=torch.uint8),
        ]
        with self.assertRaisesRegex(UnsupportedNativeCapture, "no ConcatD contract"):
            self.dispatch.capture_torch(self.capture, self.function, (tensors, -1), {})

    def test_two_fp32_tensors_are_rejected(self):
        from bladert.graph.capture.registry import UnsupportedNativeCapture

        left = torch.zeros(2, 8, dtype=torch.float32)
        right = torch.zeros(2, 8, dtype=torch.float32)
        with self.assertRaisesRegex(UnsupportedNativeCapture, "no ConcatD contract"):
            self.dispatch.capture_torch(self.capture, self.function, ([left, right], -1), {})


if __name__ == "__main__":
    unittest.main()
