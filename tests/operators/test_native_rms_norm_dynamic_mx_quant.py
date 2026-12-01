"""A5 fused RMSNorm: public API parity, scale views and projection dependencies."""

import importlib.util
import os
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch_npu'), 'requires torch_npu and an A5')
class NativeRmsNormDynamicMxQuantTests(unittest.TestCase):
    def test_model_outputs_and_projection_dependencies(self):
        import torch
        import torch_npu as npu
        from blade.graph.capture import MegaCapture
        from blade.graph.native import load_native
        from sgl_npu_mega.models.glm52.glm5_2_attention import RMSNormDynamicMxFp8
        from sgl_npu_mega.layers.quant_linear import mxfp8_projection
        from sgl_npu_mega.operators.native import _TORCH_CAPTURE

        if not torch.npu.is_available():
            self.skipTest('NPU unavailable')
        device_id = int(os.environ.get('DEVICE_ID', '0'))
        torch.npu.set_device(device_id)
        load_native()
        torch.manual_seed(53791)
        device = f'npu:{device_id}'
        with torch.inference_mode():
            for width in (1536, 2048, 6144):
                with self.subTest(width=width):
                    rows = 8
                    x = torch.randn(rows, width, dtype=torch.bfloat16, device=device) * .1
                    norm = RMSNormDynamicMxFp8(width).to(device)
                    norm.weight.normal_(mean=1, std=.1)
                    if width == 2048:
                        weight, weight_scale = npu.npu_dynamic_mx_quant(
                            torch.randn(6144, width, dtype=torch.bfloat16, device=device) * .03,
                            dst_type=torch.float8_e4m3fn,
                        )
                        weight, weight_scale = weight.T, weight_scale.transpose(0, 1)

                    def project(q, scale):
                        return mxfp8_projection(q, weight, scale, weight_scale, torch.bfloat16)

                    with MegaCapture(native_ops=_TORCH_CAPTURE) as capture:
                        actual = norm(x, 1e-6)
                        # Retain before first consumer, since capture recycles consumed storage.
                        # 首次消费者之前保留输出，否则录图会回收已消费的临时存储。
                        for value in actual:
                            capture.retain_output(value)
                        output = project(*actual) if width == 2048 else None
                        if output is not None:
                            capture.retain_output(output)
                    graph = capture.build(device_id=device_id)
                    try:
                        self.assertEqual(len(graph.op_names), 2 if output is not None else 1)
                        self.assertTrue(graph.op_names[0].startswith('RmsNormDynamicMxQuant'))
                        self.assertEqual(actual[1].shape, (rows, width // 32))
                        self.assertEqual(actual[1].dtype, torch.float8_e8m0fnu)
                        for epoch in range(12):
                            x.normal_(std=.01 * (epoch + 1))
                            y, scale, _ = npu.npu_rms_norm_dynamic_mx_quant(
                                x, norm.weight, epsilon=1e-6, dst_type=torch.float8_e4m3fn,
                            )
                            reference = (y, scale.reshape(rows, -1))
                            expected = project(*reference).cpu() if output is not None else None
                            for value in actual:
                                value.view(torch.uint8).fill_(255)
                            graph.run()
                            for value, ref in zip(actual, reference):
                                torch.testing.assert_close(value.view(torch.uint8).cpu(),
                                                           ref.view(torch.uint8).cpu(), rtol=0, atol=0)
                            if output is not None:
                                torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                        for _ in range(32):
                            graph.run()
                        for value, ref in zip(actual, reference):
                            torch.testing.assert_close(value.view(torch.uint8).cpu(),
                                                       ref.view(torch.uint8).cpu(), rtol=0, atol=0)
                        if output is not None:
                            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                    finally:
                        graph.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
