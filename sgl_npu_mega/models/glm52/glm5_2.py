"""GLM-5.2 MegaKernel facade.

Implementations live in ``glm5_2_kernel`` (target runtime) and
``glm5_2_mtp_runtime`` (MTP runtime). These re-exports preserve the public
import paths used by ``adapter``, tests and serving code.
"""

from sgl_npu_mega.models.glm52.glm5_2_kernel import Glm52MegaKernel
from sgl_npu_mega.models.glm52.glm5_2_mtp_runtime import (
    Glm52MTPMegaKernel,
    Glm52MTPPhaseOutput,
)

__all__ = ["Glm52MegaKernel", "Glm52MTPMegaKernel", "Glm52MTPPhaseOutput"]
