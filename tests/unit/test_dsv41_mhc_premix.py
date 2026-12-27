import unittest
from types import SimpleNamespace

from sgl_npu_mega.integration import mxfp4_pad


def _legacy_mhc(*args, **kwargs):
    impl = kwargs.get("impl", "auto")
    needs_pre = kwargs.get("pre_mix") is not None or kwargs.get("return_pre")
    if needs_pre and impl not in ("cann_recipes_infer_cann920", "torch_native"):
        raise ValueError(
            "pre_mix and return_pre require impl 'cann_recipes_infer_cann920' or "
            f"'torch_native', got {impl!r}"
        )
    return impl


class MhcPremixRouteTest(unittest.TestCase):
    def tearDown(self):
        mxfp4_pad.reset_for_tests()

    def test_auto_premix_uses_cann920(self):
        wrapped = mxfp4_pad._wrap_mhc_pre(_legacy_mhc)
        self.assertEqual(wrapped(pre_mix=object(), return_pre=True), "cann_recipes_infer_cann920")
        self.assertEqual(wrapped(), "auto")
        self.assertEqual(
            wrapped(pre_mix=object(), impl="torch_native"),
            "torch_native",
        )

    def test_bind_rewrites_package_export(self):
        module = SimpleNamespace(mhc_pre_dpskv4=_legacy_mhc)
        self.assertTrue(mxfp4_pad._bind_mhc(module))
        self.assertEqual(
            module.mhc_pre_dpskv4(pre_mix=object(), return_pre=True),
            "cann_recipes_infer_cann920",
        )
