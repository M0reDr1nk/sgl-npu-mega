"""GLM-5.2 registration. The shared install gates live in integration."""

import logging

from sglang.kernels.plugin_kernels.npu.spec import Decline, MegakernelSpec

from sgl_npu_mega.integration.binding import open_role
from sgl_npu_mega.integration.supported_models import GLM52
from sgl_npu_mega.models.glm52.build import build_runtime
from sgl_npu_mega.models.glm52.sglang_bridge import accept

logger = logging.getLogger(__name__)


def _prepare(label, runner, cfg):
    try:
        return open_role(
            runner,
            cfg,
            label,
            accept=accept,
            build_runtime=build_runtime,
            constraints=GLM52,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.exception("[sgl_npu_mega] prepare_%s failed; declining", label)
        return Decline(f"{label}: {type(exc).__name__}: {exc}")


def prepare_target(runner, cfg):
    """Prepare the Target provider for the runner configuration."""
    return _prepare("target", runner, cfg)


def prepare_nextn(runner, cfg):
    """Prepare the NextN provider for the runner configuration."""
    return _prepare("nextn", runner, cfg)

TARGET = MegakernelSpec("target", prepare_target)
NEXTN = MegakernelSpec("nextn", prepare_nextn)
