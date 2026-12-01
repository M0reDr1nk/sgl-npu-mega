"""A5 native W4A8/W8A8 GateUp: SGLang parity, routing changes and MIX-to-Cube replay."""

import importlib.util
import os
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch_npu'), 'requires torch_npu and an A5')
class NativeGroupedMatmulSwigluTests(unittest.TestCase):
    def test_w4a8_count_groups_match_sglang_prefix_groups(self):
        self._check_weight_bits(4)

    def test_w8a8_count_groups_match_sglang_prefix_groups(self):
        self._check_weight_bits(8)

    def _check_weight_bits(self, weight_bits):
        import torch
        import torch_npu as npu
        from blade.graph.capture import MegaCapture
        from blade.graph.native import load_native
        from sgl_npu_mega.operators.native import _TORCH_CAPTURE

        if not torch.npu.is_available():
            self.skipTest('NPU unavailable')
        device_id = int(os.environ.get('DEVICE_ID', '0'))
        torch.npu.set_device(device_id)
        load_native()
        torch.manual_seed(537)
        device = f'npu:{device_id}'
        experts, inner, columns = 4, 6144, 256
        with torch.inference_mode():
            if weight_bits == 4:
                packed = torch.randint(256, (experts, 2 * columns, inner // 2),
                                       dtype=torch.uint8, device=device)
                weight = npu.npu_format_cast(
                    packed, 29, customize_dtype=torch.float8_e4m3fn,
                    input_dtype=npu.float4_e2m1fn_x2,
                )
                scale = torch.randint(118, 124, (experts, 2 * columns, inner // 32),
                                      dtype=torch.uint8, device=device)
            else:
                weight, scale = npu.npu_dynamic_mx_quant(
                    torch.randn(experts, 2 * columns, inner,
                                dtype=torch.bfloat16, device=device) * .03,
                    dst_type=torch.float8_e4m3fn,
                )
            weight = weight.transpose(1, 2)
            scale = scale.reshape(experts, 2 * columns, inner // 64, 2).transpose(1, 2)
            shape = (experts, 2048, columns) if weight_bits == 8 else (2048, columns)
            projection, projection_scale = npu.npu_dynamic_mx_quant(
                torch.randn(*shape, dtype=torch.bfloat16, device=device) * .03,
                dst_type=torch.float8_e4m3fn,
            )
            projection = projection.transpose(-1, -2)
            projection_scale = projection_scale.transpose(-3, -2)

            def gateup(x, xs, groups, group_list_type):
                return npu.npu_grouped_matmul_swiglu_quant_v2(
                    x=x, weight=[weight], weight_scale=[scale], x_scale=xs,
                    group_list=groups, group_list_type=group_list_type,
                    dequant_mode=2, dequant_dtype=torch.float32,
                    quant_mode=2, quant_dtype=torch.float8_e4m3fn,
                    weight_dtype=npu.float4_e2m1fn_x2 if weight_bits == 4 else None,
                    weight_scale_dtype=npu.float8_e8m0fnu, x_scale_dtype=npu.float8_e8m0fnu,
                )

            def project(q, qs, *, prefix=False):
                if weight_bits == 8:
                    return npu.npu_grouped_matmul(
                        x=[q], weight=[projection], scale=[projection_scale],
                        per_token_scale=[qs], scale_dtype=npu.float8_e8m0fnu,
                        per_token_scale_dtype=npu.float8_e8m0fnu,
                        group_list=groups.cumsum(0) if prefix else groups,
                        group_list_type=0 if prefix else 1, group_type=0, split_item=2,
                        output_dtype=torch.bfloat16,
                    )[0]
                return torch.ops.npu.npu_quant_matmul(
                    q, projection, projection_scale, scale_dtype=torch.float8_e8m0fnu,
                    pertoken_scale=qs, pertoken_scale_dtype=torch.float8_e8m0fnu,
                    output_dtype=torch.bfloat16, group_sizes=[1, 1, 32],
                )

            for rows in (8, 64):
                with self.subTest(rows=rows):
                    source = torch.randn(rows, inner, dtype=torch.bfloat16, device=device) * .1
                    groups = torch.tensor([0, rows, 0, 0], dtype=torch.int64, device=device)
                    with MegaCapture(native_ops=_TORCH_CAPTURE) as capture:
                        x, xs = npu.npu_dynamic_mx_quant(source, dst_type=torch.float8_e4m3fn)
                        q, qs = gateup(x, xs, groups, 1)
                        for value in (q, qs):
                            capture.retain_output(value)
                        output = project(q, qs)
                        capture.retain_output(output)
                    graph = capture.build(device_id=device_id)
                    try:
                        self.assertEqual(len(graph.op_names), 3)
                        self.assertTrue(graph.op_names[1].startswith('GroupedMatmulSwigluQuantV2'))
                        if weight_bits == 8:
                            self.assertTrue(graph.op_names[2].startswith('GroupedMatmul'))
                        routes = ([0, rows, 0, 0], [rows // 2, 0, rows - rows // 2, 0],
                                  [0, rows // 3, rows // 3, rows - 2 * (rows // 3)])
                        for epoch in range(12):
                            groups.copy_(torch.tensor(routes[epoch % len(routes)], device=device))
                            source.normal_(std=.01 * (epoch + 1))
                            ex, es = npu.npu_dynamic_mx_quant(source, dst_type=torch.float8_e4m3fn)
                            # SGLang passes cumulative groups; MK consumes the same counts directly.
                            # SGLang 传专家前缀和；MK 直接读取同一份专家计数，输出必须逐字节相同。
                            ref, rs = gateup(ex, es, groups.cumsum(0), 0)
                            expected = project(ref, rs, prefix=True).cpu()
                            for value in (q, qs):
                                value.view(torch.uint8).fill_(255)
                            graph.run()
                            for actual, reference in ((q, ref), (qs, rs)):
                                torch.testing.assert_close(actual.view(torch.uint8).cpu(),
                                                           reference.view(torch.uint8).cpu(), rtol=0, atol=0)
                            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                        for _ in range(32):
                            graph.run()
                        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                    finally:
                        graph.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
