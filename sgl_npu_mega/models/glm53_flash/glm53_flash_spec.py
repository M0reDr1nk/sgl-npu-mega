"""GLM-5.3-Flash registration. Shared install gates live in integration (mirrors glm52/spec.py)."""

from __future__ import annotations

from functools import partial
import logging

from sglang.kernels.plugin_kernels.npu.spec import MegakernelSpec

from sgl_npu_mega.integration.binding import open_role
from sgl_npu_mega.integration.supported_models import GLM53_FLASH

from .glm53_flash_sglang_bridge import accept
from .glm53_flash_adapter import NextNBinding, build_runtime

logger = logging.getLogger(__name__)


def _prepare(label, runner, cfg):
    steps = getattr(cfg, "speculative_num_steps", None) or 0
    try:
        return open_role(
            runner,
            cfg,
            label,
            accept=partial(accept, steps=steps),
            build_runtime=partial(build_runtime, decode_mode=steps == 0),
            constraints=GLM53_FLASH,
        )
    except Exception:
        logger.exception("[sgl_npu_mega] prepare_%s failed", label)
        raise


def prepare_target(runner, cfg):
    """Prepare the GLM-5.3-Flash Target provider via ``integration.binding.open_role``."""
    return _prepare("target", runner, cfg)


def prepare_nextn(runner, cfg):
    """Prepare the GLM-5.3-Flash NextN provider via ``integration.binding.open_role``."""
    return _prepare("nextn", runner, cfg)


TARGET = MegakernelSpec("target", prepare_target)
NEXTN = MegakernelSpec("nextn", prepare_nextn)

__all__ = [
    "GLM53_FLASH",
    "NEXTN",
    "NextNBinding",
    "TARGET",
    "prepare_nextn",
    "prepare_target",
]
