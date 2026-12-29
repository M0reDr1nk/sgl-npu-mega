"""Facade re-export identity checks for the split GLM-5.2 runtime modules."""

import unittest

from tests.unit.fixtures.npu import require

require("bladert", "torch_npu")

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
        # PR #4 made the MTP runtime standalone so draft weight prepare does
        # not walk the target body. NextN still binds through this class.
        self.assertFalse(issubclass(Glm52MTPMegaKernel, Glm52MegaKernel))
        self.assertTrue(callable(Glm52MTPMegaKernel.mark_host_owned_storages))
        self.assertTrue(callable(Glm52MTPMegaKernel._prepare_runtime_weights))


if __name__ == "__main__":
    unittest.main()
