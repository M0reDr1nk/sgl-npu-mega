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
            for layout, batch, rows in (('BSND', 1, 1), ('BSND', 1, 6), ('BSND', 1, 24),
                                        ('BSND', 2, 8), ('BSND', 3, 8), ('BSND', 4, 4),
                                        ('BSND', 4, 8), ('TND', 4, 6)):
                with self.subTest(layout=layout, batch=batch, rows=rows):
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

    def test_request_and_recurrence_staging_matches_cpu_metadata(self):
        import torch
        from types import SimpleNamespace
        from sgl_npu_mega.models.glm52.sglang_bridge import Glm52PackedDecodeBridge
        from sgl_npu_mega.models.glm52.target_metadata import stage_target

        if not torch.npu.is_available():
            self.skipTest('NPU unavailable')
        device_id = int(os.environ.get('DEVICE_ID', '0'))
        torch.npu.set_device(device_id)
        device = torch.device(f'npu:{device_id}')
        bridge = Glm52PackedDecodeBridge(SimpleNamespace(config=SimpleNamespace()))
        rope = torch.arange(512 * 64).reshape(512, 64).bfloat16()
        with torch.inference_mode():
            for batch in (1, 2, 3, 4):
                table = torch.arange(batch * 384).reshape(batch, 384)
                requests = torch.arange(batch - 1, -1, -1)
                for width, steps in ((4, 1), (8, 1), (1, 6)):
                    for split in (False, True):
                        with self.subTest(batch=batch, width=width, steps=steps, split=split):
                            positions = (torch.arange(batch)[:, None] * 17 + 125 + torch.arange(width)).flatten()
                            ids = torch.arange(batch * width) + 19
                            expected_pos = positions + torch.arange(steps)[:, None]
                            slots = table[requests.repeat_interleave(width), expected_pos]
                            phase = 'suffix' if steps > 1 else 'verify'
                            buffers = bridge._get_phase_buffers(phase=phase, batch_size=batch,
                                num_tokens=batch * width, block_table_width=128,
                                page_size=128, device=device, steps=steps)
                            if width == 8:
                                buffers.short_context_indices = torch.empty(batch, width, 1, 2048,
                                                                            dtype=torch.int32, device=device)
                            stage_target(buffers, ids.to(device), positions.to(device), slots.flatten().to(device),
                                         requests.to(device), table.to(device), rope.to(device), 128,
                                         steps=steps, split_half=split)
                            expected_len = expected_pos.reshape(steps, batch, width)[:, :, -1] + 1
                            torch.testing.assert_close(buffers.input_ids[:len(ids)].cpu(), ids.int(), rtol=0, atol=0)
                            torch.testing.assert_close(buffers.positions.cpu(), expected_pos.flatten(), rtol=0, atol=0)
                            torch.testing.assert_close(buffers.slot_mapping.flatten().cpu(), slots.flatten(), rtol=0, atol=0)
                            torch.testing.assert_close(buffers.kv_seq_len.cpu(), expected_len.flatten().int(), rtol=0, atol=0)
                            self.assertEqual(buffers.q_seq_len.cpu().tolist(), [width] * (steps * batch))
                            for step in range(steps):
                                for row, request in enumerate(requests.tolist()):
                                    count = (int(expected_len[step, row]) + 127) // 128
                                    expected = [request * 3 + i for i in range(count)] + [-1] * (128 - count)
                                    self.assertEqual(buffers.block_tables[step * batch + row].cpu().tolist(), expected)
                            cos, sin = rope[expected_pos.flatten()].chunk(2, dim=-1)
                            expand = lambda value: value.repeat(1, 2) if split else value.repeat_interleave(2, -1)
                            torch.testing.assert_close(buffers.mla_cos_cache.cpu(), expand(cos), rtol=0, atol=0)
                            torch.testing.assert_close(buffers.mla_sin_cache.cpu(), expand(sin), rtol=0, atol=0)
                            if width == 8:
                                visible = positions.reshape(batch, width) + 1
                                indices = torch.arange(2048).expand(batch, width, 2048)
                                expected = torch.where(indices < visible[:, :, None], indices, -1).int().unsqueeze(2)
                                torch.testing.assert_close(buffers.short_context_indices.cpu(), expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
