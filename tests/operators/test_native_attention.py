"""A5 paged Indexer -> sparse attention: both layouts and consecutive MIX children."""

import importlib.util
import os
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch_npu'), 'requires torch_npu and an A5')
class NativeAttentionTests(unittest.TestCase):
    def test_paged_layouts_and_consecutive_mix_replay(self):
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
        device = f'npu:{device_id}'
        rng = torch.Generator().manual_seed(5731)
        with torch.inference_mode():
            for layout, rows in (('BSND', 1), ('BSND', 6), ('BSND', 24), ('TND', 6)):
                with self.subTest(layout=layout, rows=rows):
                    batch = 1 if layout == 'BSND' else 4
                    leading = (batch, rows) if layout == 'BSND' else (batch * rows,)
                    pages, heads = 33, 32
                    query = torch.empty(*leading, heads, 128, dtype=torch.float8_e4m3fn, device=device)
                    key = torch.empty(pages, 128, 1, 128, dtype=query.dtype, device=device)
                    weights = torch.empty(*leading, heads, dtype=torch.bfloat16, device=device)
                    qs = torch.empty_like(weights, dtype=torch.float32)
                    ks = torch.empty(pages, 128, 1, dtype=torch.float32, device=device)
                    q_len = torch.empty(batch, dtype=torch.int32, device=device)
                    kv_len = torch.empty_like(q_len)
                    table = torch.zeros(batch, 128, dtype=torch.int32, device=device)
                    attention_query = torch.empty(*leading, 8, 576, dtype=torch.bfloat16, device=device)
                    packed = torch.empty(pages, 128, 1, 656, dtype=torch.uint8, device=device)
                    packed[..., :512] = torch.randint(0x30, 0x38, packed[..., :512].shape,
                                                     dtype=torch.uint8, device=device)
                    packed[..., 512:640] = torch.randn(pages, 128, 1, 64, dtype=torch.bfloat16,
                                                       device=device).view(torch.uint8)
                    packed[..., 640:] = torch.full((4,), .02, device=device).view(torch.uint8)
                    cache = packed.view(torch.float8_e4m3fn)

                    def forward(capture=None):
                        indices = npu.npu_quant_lightning_indexer(
                            query, key, weights, qs, ks, 0, 0,
                            actual_seq_lengths_query=q_len, actual_seq_lengths_key=kv_len,
                            block_table=table, layout_query=layout, layout_key='PA_BSND',
                            sparse_count=2048, sparse_mode=3,
                        )
                        if capture is not None:
                            capture.retain_output(indices)
                        out = npu.npu_kv_quant_sparse_flash_attention(
                            attention_query, cache, cache, indices, .0625, 2, 2,
                            block_table=table, actual_seq_lengths_query=q_len,
                            actual_seq_lengths_kv=kv_len, layout_query=layout,
                            layout_kv='PA_BSND', attention_mode=2,
                        )
                        return indices, out

                    def change(epoch, length):
                        count = max(1, rows - epoch)
                        if layout == 'TND':
                            # Change per-request boundaries without changing total packed rows.
                            # 改变请求边界，保持打包 token 总数不变。
                            shifts = (-2, 1, -1, 2)
                            lengths = [rows + shifts[(i + epoch) % batch] for i in range(batch)]
                            q_len.copy_(torch.tensor(lengths, dtype=torch.int32).cumsum(0))
                        else:
                            q_len.fill_(count)
                        for value in (query, key):
                            value.copy_(torch.randint(-96, 97, value.shape, generator=rng,
                                                      dtype=torch.int8).to(value.dtype))
                        weights.copy_(torch.rand(weights.shape, generator=rng).bfloat16())
                        for value in (qs, ks):
                            value.copy_(torch.rand(value.shape, generator=rng) * .025 + .005)
                        kv_len.copy_(torch.arange(batch, dtype=torch.int32) * 11 + length)
                        attention_query.normal_()
                        for row in table:
                            row[:pages].copy_(torch.randperm(pages, generator=rng).int())
                        return (slice(None), slice(count)) if layout == 'BSND' else slice(None)

                    change(0, 2112)
                    with MegaCapture(native_ops=_TORCH_CAPTURE) as capture:
                        actual = forward(capture)
                        capture.retain_output(actual[1])
                    graph = capture.build(device_id=device_id)
                    try:
                        self.assertEqual(len(graph.op_names), 2)
                        for name, expected in zip(graph.op_names,
                                                  ('QuantLightningIndexer', 'KvQuantSparseFlashAttention')):
                            self.assertTrue(name.startswith(expected), graph.op_names)
                        for epoch, length in enumerate((2112, 2450, 2305)):
                            valid = change(epoch, length)
                            expected = forward()
                            # No eager call or synchronize between adjacent replay submissions.
                            # 连续重放之间不插入 eager 算子或同步。
                            for _ in range(16):
                                graph.run()
                            torch.npu.synchronize()
                            for value, reference in zip(actual, expected):
                                torch.testing.assert_close(value[valid].cpu(), reference[valid].cpu(),
                                                           rtol=0, atol=0)
                    finally:
                        graph.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
