"""Static split capture, fallback and CPU simulation of the device DMA loop."""

from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch


class SplitDmaTests(unittest.TestCase):
    def test_device_sources_on_cpu(self):
        compiler = shutil.which("c++") or shutil.which("clang++")
        if compiler:
            command = [compiler]
        elif shutil.which("zig"):
            command = ["zig", "c++"]
        else:
            self.skipTest("requires a C++17 compiler")
        here = Path(__file__).resolve().parent
        kernels = here.parents[1] / "sgl_npu_mega/operators/ascendc/src/split_last_dim/register/op_kernel"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / ("split.exe" if os.name == "nt" else "split")
            for name in ("pk_kernel.h", "kernel_operator.h"):
                (Path(tmp) / name).touch()
            subprocess.run([*command, "-std=c++17", "-O2", "-I", tmp, "-I", str(kernels),
                            str(here / "split_last_dim_sim.cpp"), "-o", str(out)], check=True, cwd=tmp)
            subprocess.run([str(out)], check=True, timeout=60)


@unittest.skipUnless(find_spec("bladert") and find_spec("torch_npu"), "requires BladeRT and torch_npu")
class SplitCaptureTests(unittest.TestCase):
    def setUp(self):
        from sgl_npu_mega.operators.ascendc import split_last_dim as op
        from sgl_npu_mega.models.glm53_flash.operators import glm53_flash_target_ops as target

        self.op, self.target = op, target
        self.capture = NS(_release_intermediate_storage=True)
        self.value = NS(shape=(96, 3336), dtype=torch.bfloat16, ndim=2, device=NS(type="npu", index=0),
                        is_contiguous=lambda: True, storage_offset=lambda: 0)
        self.widths = target._SUPPORTED_SPLITS[3336]

    def test_output_schemas_and_static_attrs(self):
        for total, widths in self.target._SUPPORTED_SPLITS.items():
            op = getattr(self.op, f"Split{len(widths)}")()
            schema = getattr(torch.ops.mk_ascendc, op.kernel).default._schema
            self.assertEqual(len(schema.returns), len(widths))
            self.assertEqual([arg.name for arg in schema.arguments], ["x", *(f"w{i}" for i in range(len(widths))), "blocks"])
            x = torch.empty((3, total), dtype=torch.bfloat16)
            res = op.capture(x, *widths, 2)
            self.assertEqual(res.options["attrs"], {**{f"w{i}": w for i, w in enumerate(widths)}, "blocks": 2})
            self.assertEqual([tuple(y.shape) for y in res.outputs], [(3, w) for w in widths])
            self.assertEqual(len({y.data_ptr() for y in res.outputs}), len(widths))
            self.assertTrue(all(y.dtype == x.dtype and y.is_contiguous() and y.storage_offset() == 0 for y in res.outputs))

    def test_capture_window_and_fallback(self):
        split = self.target.Glm53FlashVerifySplit()
        parts = tuple(object() for _ in self.widths)
        with (
            patch.object(self.op, "ASCENDC_OPS", NS(split_last_dim=True)),
            patch.object(self.op, "_kernel_present", return_value=True) as present,
            patch.object(self.op, "_vector_blocks", return_value=64),
            patch.object(torch.ops.mk_ascendc, "split4_last_dim", return_value=parts) as kernel,
            patch.object(split, "_cann_slices", return_value=parts) as native,
        ):
            for rows, blocks in ((1, 4), (3, 11), (6, 21), (24, 64), (48, 64), (96, 64), (127, 64), (128, 64)):
                self.value.shape = (rows, 3336)
                self.assertIs(split.split_slices(self.capture, self.value, self.widths), parts)
                kernel.assert_called_with(self.value, *self.widths, blocks)
            native.assert_not_called()
            for attr, val in (("shape", (129, 3336)), ("shape", (0, 3336)), ("dtype", torch.float16),
                              ("is_contiguous", lambda: False), ("device", torch.device("cpu"))):
                with patch.object(self.value, attr, val):
                    self.assertIsNone(split.split_slices(self.capture, self.value, self.widths))
            for missing in (None, NS(), NS(split_last_dim=False)):
                with patch.object(self.op, "ASCENDC_OPS", missing):
                    self.assertIs(split.split_slices(self.capture, self.value, self.widths), parts)
            with patch.object(self.value, "storage_offset", return_value=8):
                self.assertIs(split.split_slices(self.capture, self.value, self.widths), parts)
            kernel.side_effect = NotImplementedError("capture declined")
            self.assertIs(split.split_slices(self.capture, self.value, self.widths), parts)
            present.return_value = False
            self.assertIs(split.split_slices(self.capture, self.value, self.widths), parts)
            self.assertEqual(native.call_count, 6)
            self.assertEqual(kernel.call_count, 9)

    def test_mixed_split4_lane_limits_and_top1_split2(self):
        with (
            patch.object(self.op, "ASCENDC_OPS", NS(split_last_dim=True)),
            patch.object(self.op, "_kernel_present", return_value=True),
            patch.object(self.op, "_vector_blocks", return_value=72) as cores,
            patch.object(torch.ops.mk_ascendc, "split4_last_dim") as four,
            patch.object(torch.ops.mk_ascendc, "split2_last_dim") as two,
        ):
            for rows, widths, lanes, expected in (
                (96, self.widths, 72, 64), (24, self.widths, 56, 56),
                (3, (8, 128, 24, 128), 64, 10), (96, (6144, 16, 128, 128), 72, 72),
                (8, (8, 32), 64, 4), (8, (16, 64), 64, 16),
            ):
                cores.return_value = lanes
                self.value.shape = (rows, sum(widths))
                self.op.try_split_last_dim(self.capture, self.value, widths)
                (four if len(widths) == 4 else two).assert_called_with(self.value, *widths, expected)
            self.value.shape = (8, 25)
            self.assertIsNone(self.op.try_split_last_dim(self.capture, self.value, (5, 20)))
            self.assertEqual(two.call_count, 2)

    def test_aligned_small_batch_uses_segment_lanes(self):
        self.value.shape = (6, 3072)
        with (
            patch.object(self.op, "ASCENDC_OPS", NS(split_last_dim=True)),
            patch.object(self.op, "_kernel_present", return_value=True),
            patch.object(self.op, "_vector_blocks", return_value=64),
            patch.object(torch.ops.mk_ascendc, "split3_last_dim") as kernel,
        ):
            self.op.try_split_last_dim(self.capture, self.value, (1024,) * 3)
            kernel.assert_called_once_with(self.value, 1024, 1024, 1024, 18)
