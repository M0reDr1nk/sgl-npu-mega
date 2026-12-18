"""Facade re-export identity checks for the split GLM-5.2 runtime modules."""

import unittest

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert, torch_npu: {exc}") from exc

from sgl_npu_mega.models.glm52 import glm5_2
from sgl_npu_mega.models.glm52.adapter import NextN, Target
from sgl_npu_mega.models.glm52.glm5_2_kernel import Glm52MegaKernel
from sgl_npu_mega.models.glm52.glm5_2_mtp_runtime import Glm52MTPMegaKernel


class FacadeIdentity(unittest.TestCase):
    def test_public_reexports_are_the_implementation_objects(self):
        self.assertIs(glm5_2.Glm52MegaKernel, Glm52MegaKernel)
        self.assertIs(glm5_2.Glm52MTPMegaKernel, Glm52MTPMegaKernel)

    def test_adapter_bindings(self):
        self.assertIs(Target, Glm52MegaKernel)
        self.assertTrue(issubclass(NextN, Glm52MTPMegaKernel))
        self.assertTrue(issubclass(Glm52MTPMegaKernel, Glm52MegaKernel))


if __name__ == "__main__":
    unittest.main()
