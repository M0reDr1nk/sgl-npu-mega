import unittest
from types import SimpleNamespace

import torch

from sgl_npu_mega.integration.mxfp4_pad import _install_q_head_pad


class HeadPadTest(unittest.TestCase):
    def test_legacy_backend(self):
        class Backend:
            def __init__(self, heads, v41=True):
                self._dsv4_q_head_num = heads
                self._dsv4_is_v41_model = v41
                if v41 and module.is_npu_arch35():
                    assert self._dsv4_q_head_num == 64, "needs all 64 query heads"

            def _forward_low_ratio_attention(self, q, layer, batch, sink, ratio):
                self.inputs = q, sink
                return q + 1

        module = SimpleNamespace(
            DeepseekV4AscendAttnBackend=Backend, is_npu_arch35=lambda: True
        )
        _install_q_head_pad(module)
        _install_q_head_pad(module)
        for heads in (8, 16, 32, 64):
            backend = Backend(heads)
            q = torch.randn(3, heads, 4)
            sink = torch.arange(heads).float()
            out = backend._forward_low_ratio_attention(q, None, None, sink, 1)
            padded, sinks = backend.inputs
            self.assertEqual(padded.shape, (3, 64, 4))
            self.assertEqual(sinks.shape, (64,))
            self.assertEqual(padded[:, heads:].count_nonzero(), 0)
            self.assertEqual(sinks[heads:].count_nonzero(), 0)
            torch.testing.assert_close(sinks[:heads], sink)
            torch.testing.assert_close(out, q + 1)
            self.assertTrue(out.is_contiguous())
        padded_q = torch.randn(3, 64, 4)
        padded_sink = torch.arange(64).float()
        backend = Backend(8)
        out = backend._forward_low_ratio_attention(padded_q, None, None, padded_sink, 1)
        seen_q, seen_sink = backend.inputs
        self.assertEqual(seen_q.shape, (3, 64, 4))
        self.assertEqual(seen_sink.shape, (64,))
        torch.testing.assert_close(out, padded_q + 1)
        self.assertEqual(Backend(8, False)._dsv4_q_head_num, 8)
        module.is_npu_arch35 = lambda: False
        self.assertEqual(Backend(8)._dsv4_q_head_num, 8)
