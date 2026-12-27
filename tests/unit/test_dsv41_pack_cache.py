import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from sgl_npu_mega.models.dsv41_flash.pack_cache import PackCache, default_cache_base


class PackCacheTest(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.get("MK_TPOT41_PACK_CACHE")

    def tearDown(self):
        if self._old is None:
            os.environ.pop("MK_TPOT41_PACK_CACHE", None)
        else:
            os.environ["MK_TPOT41_PACK_CACHE"] = self._old

    def test_roundtrip_and_flag_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "ckpt"
            model.mkdir()
            (model / "model.safetensors.index.json").write_text('{"weight_map": {}}', encoding="utf-8")
            cache_root = Path(tmp) / "cache"
            os.environ["MK_TPOT41_PACK_CACHE"] = str(cache_root)
            flags = {"normal_attn_pa": True, "indexed_hybrid": True, "fused_index_q": True}
            cache = PackCache.open(model, 3, world=8, flags=flags)
            self.assertIsNotNone(cache)
            weight = torch.arange(8, dtype=torch.uint8)
            cache.save_layer(0, {"b": weight})
            loaded = cache.load_layer(0, torch.device("cpu"))
            self.assertTrue(torch.equal(loaded["b"], weight))

            other = PackCache.open(
                model, 3, world=8, flags={**flags, "normal_attn_pa": False}
            )
            self.assertIsNone(other.load_layer(0, torch.device("cpu")))

    def test_disabled_cache(self):
        os.environ["MK_TPOT41_PACK_CACHE"] = "0"
        self.assertIsNone(PackCache.open("/no/such/model", 0, world=8, flags={}))

    def test_default_cache_skips_small_tmp(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            model = Path(tmp) / "weights" / "ckpt"
            model.mkdir(parents=True)
            spacious = model.parent / ".tpot41_pack_cache"

            def free_bytes(path):
                resolved = str(Path(path).resolve())
                if resolved.startswith("/tmp") or resolved.startswith(str(Path.home() / ".cache")):
                    return 0
                return 400 * 1024**3

            with mock.patch(
                "sgl_npu_mega.models.dsv41_flash.pack_cache._free_bytes",
                side_effect=free_bytes,
            ):
                chosen = default_cache_base(model)
            self.assertEqual(chosen, spacious)
