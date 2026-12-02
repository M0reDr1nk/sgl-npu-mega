"""A5 native embedding tilings, changing IDs and dependent row normalization."""

import importlib.util
import os
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch_npu'), 'requires torch_npu and an A5')
class NativeGatherTests(unittest.TestCase):
    def test_embedding_block_counts_and_rms_dependency(self):
        import torch
        import torch_npu
        from blade.graph.capture import MegaCapture
        from blade.graph.native import load_native
        from sgl_npu_mega.operators.native import _TORCH_CAPTURE

        if not torch.npu.is_available():
            self.skipTest('NPU unavailable')
        device_id = int(os.environ.get('DEVICE_ID', '0'))
        torch.npu.set_device(device_id)
        load_native()
        device = f'npu:{device_id}'
        with torch.inference_mode():
            # Real vocabulary geometry selects both SDK SIMD and SIMT bodies.
            # 使用真实词表宽度，覆盖 SDK 的 SIMD/SIMT 分支及非矩形搬运范围。
            weight = torch.empty(154880, 6144, dtype=torch.bfloat16, device=device).uniform_(-1, 1)
            gamma = torch.ones(6144, dtype=weight.dtype, device=device)
            cases = [(torch.int32, rows) for rows in (1, 4, 8, 16, 24, 28, 32)] + [(torch.int64, 32)]
            for dtype, rows in cases:
                with self.subTest(dtype=dtype, rows=rows):
                    indices = torch.arange(rows, dtype=dtype, device=device)

                    def forward(capture=None):
                        embedded = torch.nn.functional.embedding(indices, weight)
                        if capture is not None:
                            capture.retain_output(embedded)
                        normalized, rstd = torch_npu.npu_rms_norm(embedded, gamma, epsilon=1e-5)
                        return embedded, normalized, rstd

                    with MegaCapture(native_ops=_TORCH_CAPTURE) as capture:
                        actual = forward(capture)
                        for tensor in actual:
                            capture.retain_output(tensor)
                    graph = capture.build(device_id=device_id)
                    try:
                        self.assertEqual(len(graph.op_names), 2)
                        self.assertTrue(graph.op_names[0].startswith('GatherV2'), graph.op_names)
                        self.assertTrue(graph.op_names[1].startswith('RmsNorm'), graph.op_names)
                        for _ in range(2):
                            indices.copy_(torch.randint(0, len(weight), indices.shape, dtype=dtype, device=device))
                            gamma.uniform_(.5, 1.5)
                            expected = forward()
                            for _ in range(8):
                                graph.run()
                            torch.npu.synchronize()
                            for value, reference in zip(actual, expected):
                                torch.testing.assert_close(value.cpu(), reference.cpu(), rtol=0, atol=0)
                    finally:
                        graph.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
