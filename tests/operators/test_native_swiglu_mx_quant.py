"""A5 SDK fusion parity and native producer/consumer replay.

Run with the A5 environment loaded:
    python tests/operators/test_native_swiglu_mx_quant.py
"""
import importlib.util
import os
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch_npu'), 'requires torch_npu and an A5')
class NativeSwigluMxQuantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import torch_npu
        from bladert.graph.capture import MegaCapture
        from bladert.graph.native import load_native
        from sgl_npu_mega.operators.native import TORCH_CAPTURE

        if not torch.npu.is_available():
            raise unittest.SkipTest('NPU unavailable')
        cls.device = int(os.environ.get('DEVICE_ID', '0'))
        torch.npu.set_device(cls.device)
        load_native()
        cls.torch, cls.npu = torch, torch_npu
        cls.capture, cls.native_ops = MegaCapture, TORCH_CAPTURE

    def test_balanced_rows_and_tail_feed_native_projection(self):
        torch, npu = self.torch, self.npu
        torch.manual_seed(74612)
        with torch.inference_mode():
            for rows, columns in ((64, 256), (128, 256), (256, 256), (65, 256), (8, 3072),
                                  (96, 256), (96, 1536), (128, 1536)):
                with self.subTest(rows=rows, columns=columns):
                    device = f'npu:{self.device}'
                    x = torch.randn((rows, 2 * columns), dtype=torch.bfloat16, device=device) * .1
                    weight, scale = npu.npu_dynamic_mx_quant(
                        torch.randn((2048, columns), dtype=torch.bfloat16, device=device) * .03,
                        dst_type=torch.float8_e4m3fn,
                    )
                    weight, scale = weight.transpose(0, 1), scale.transpose(0, 1)

                    def project(q, qs):
                        return torch.ops.npu.npu_quant_matmul(
                            q, weight, scale, scale_dtype=torch.float8_e8m0fnu,
                            pertoken_scale=qs, pertoken_scale_dtype=torch.float8_e8m0fnu,
                            output_dtype=torch.bfloat16, group_sizes=[1, 1, 32],
                        )

                    with self.capture(native_ops=self.native_ops) as capture:
                        q, qs = npu.npu_swiglu_mx_quant(x, activate_left=True, dst_type=torch.float8_e4m3fn)
                        # Retain intermediates before their first consumer releases them.
                        for value in (q, qs):
                            capture.retain_output(value)
                        output = project(q, qs)
                        capture.retain_output(output)
                    graph = capture.build(device_id=self.device)
                    self.assertEqual(len(graph.op_names), 2)
                    self.assertTrue(graph.op_names[0].startswith('SwigluMxQuant'))
                    for epoch in range(8):
                        x.normal_(std=.01 * (epoch + 1))
                        ref, ref_scale = npu.npu_dynamic_mx_quant(
                            npu.npu_swiglu(x), dst_type=torch.float8_e4m3fn,
                        )
                        expected = project(ref, ref_scale).cpu()
                        graph.run()
                        for actual, reference in ((q, ref), (qs, ref_scale)):
                            torch.testing.assert_close(actual.view(torch.uint8).cpu(),
                                                       reference.view(torch.uint8).cpu(), rtol=0, atol=0)
                        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                    for _ in range(32):
                        graph.run()
                    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


    def test_dense_ffn_bs16_rows_fuse_swiglu_mx_quant(self):
        from sgl_npu_mega.models.glm52.glm5_2_layer import Glm52DenseMLP

        torch, npu = self.torch, self.npu
        torch.manual_seed(16096)
        device = f'npu:{self.device}'
        with torch.inference_mode():
            # TP8 local shapes: gate_up width 2 * 1536 = 3072.
            model = Glm52DenseMLP(6144, 1536, quantized=True).to(device)
            for projection in (model.gate_up_proj, model.down_proj):
                source = torch.randn(projection.weight.shape, dtype=torch.bfloat16,
                                     device=device) * .01
                weight, scale = npu.npu_dynamic_mx_quant(
                    source, dst_type=torch.float8_e4m3fn,
                )
                projection.weight.copy_(weight)
                projection.weight_scale.copy_(scale.reshape(projection.weight_scale.shape))
            for rows in (96, 128):
                with self.subTest(rows=rows):
                    x = torch.randn(rows, 6144, dtype=torch.bfloat16, device=device) * .1
                    with self.capture(native_ops=self.native_ops) as capture:
                        output = model(x)
                        capture.retain_output(output)
                    graph = capture.build(device_id=self.device)
                    try:
                        self.assertTrue(
                            any(name.startswith('SwigluMxQuant')
                                for name in graph.op_names),
                            graph.op_names,
                        )
                        for epoch in range(4):
                            x.normal_(std=.01 * (epoch + 1))
                            expected = model(x).cpu()
                            graph.run()
                            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                        for _ in range(8):
                            graph.run()
                        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                    finally:
                        graph.close()
            del model

    def test_model_dense_ffn_without_handwritten_payload(self):
        from sgl_npu_mega.models.glm52.glm5_2_layer import Glm52DenseMLP

        torch, npu = self.torch, self.npu
        torch.manual_seed(6412288)
        device = f'npu:{self.device}'
        with torch.inference_mode():
            for quantized in (False, True):
                model = Glm52DenseMLP(6144, 12288, quantized=quantized).to(device)
                for projection in (model.gate_up_proj, model.down_proj):
                    source = torch.randn(projection.weight.shape, dtype=torch.bfloat16,
                                         device=device) * .01
                    if quantized:
                        weight, scale = npu.npu_dynamic_mx_quant(
                            source, dst_type=torch.float8_e4m3fn,
                        )
                        projection.weight.copy_(weight)
                        projection.weight_scale.copy_(scale.reshape(projection.weight_scale.shape))
                    else:
                        projection.weight.copy_(source)
                for rows in (1, 8):
                    with self.subTest(quantized=quantized, rows=rows):
                        x = torch.randn(rows, 6144, dtype=torch.bfloat16, device=device) * .1
                        with self.capture(native_ops=self.native_ops) as capture:
                            output = model(x)
                            capture.retain_output(output)
                        graph = capture.build(device_id=self.device)
                        try:
                            # Quantized: input quant, gate_up, fused SwigluMxQuant, down.
                            self.assertEqual(len(graph.op_names), 4 if quantized else 3,
                                             graph.op_names)
                            if quantized:
                                self.assertTrue(graph.op_names[2].startswith('SwigluMxQuant'),
                                                graph.op_names)
                            for epoch in range(8):
                                x.normal_(std=.01 * (epoch + 1))
                                expected = model(x).cpu()
                                graph.run()
                                torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                            for _ in range(32):
                                graph.run()
                            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                        finally:
                            graph.close()
                del model


if __name__ == '__main__':
    unittest.main(verbosity=2)
