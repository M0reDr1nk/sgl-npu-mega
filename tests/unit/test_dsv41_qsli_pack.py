import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sgl_npu_mega.integration import mxfp4_pad
from sgl_npu_mega.integration.mxfp4_pad import pack_qsli_pa_bbnd_k


class QsliPackTest(unittest.TestCase):
    def tearDown(self):
        mxfp4_pad.reset_for_tests()

    def test_pack_separate_pa_rows(self):
        pages, rows = 2, 16
        k = torch.arange(pages * rows * 64, dtype=torch.int32).to(torch.uint8).reshape(
            pages, rows, 1, 64
        )
        scale = torch.arange(pages * rows * 4, dtype=torch.int32).to(torch.uint8).reshape(
            pages, rows, 1, 4
        )
        packed, descale = pack_qsli_pa_bbnd_k(k, scale)
        self.assertIsNone(descale)
        self.assertEqual(tuple(packed.shape), (pages, rows // 8, 544))
        block = 1
        token0 = block * 8
        self.assertTrue(torch.equal(packed[0, block, :512], k[0, token0 : token0 + 8].reshape(512)))
        self.assertTrue(
            torch.equal(packed[0, block, 512:], scale[0, token0 : token0 + 8].reshape(32))
        )

    def test_already_packed_drops_descale(self):
        packed_in = torch.zeros(2, 2, 544, dtype=torch.uint8)
        packed, descale = pack_qsli_pa_bbnd_k(packed_in, torch.ones(2, 16, 1, 4, dtype=torch.uint8))
        self.assertIsNone(descale)
        self.assertEqual(tuple(packed.shape), (2, 2, 544))

    def test_legacy_wrapper_packs_and_clears_descale(self):
        seen = {}

        def original(q, k, *args, **kwargs):
            seen["k"] = k
            seen["descale_k"] = kwargs.get("descale_k")
            return "ok"

        module = SimpleNamespace(quant_sparse_lightning_indexer_dsl=original)
        with patch.object(mxfp4_pad, "_qsli_legacy_packed_abi", return_value=True):
            wrapped = mxfp4_pad._wrap_qsli_dsl(original)
            k = torch.zeros(1, 8, 1, 64, dtype=torch.uint8)
            scale = torch.ones(1, 8, 1, 4, dtype=torch.uint8)
            self.assertEqual(
                wrapped(
                    torch.zeros(1, 32, 64, dtype=torch.uint8),
                    k,
                    layout_k="PA_BBND",
                    descale_k=scale,
                ),
                "ok",
            )
        self.assertEqual(tuple(seen["k"].shape), (1, 1, 544))
        self.assertIsNone(seen["descale_k"])
        self.assertTrue(mxfp4_pad._bind_qsli(module))
        self.assertTrue(getattr(module.quant_sparse_lightning_indexer_dsl, mxfp4_pad._QSLI_WRAP_FLAG))
