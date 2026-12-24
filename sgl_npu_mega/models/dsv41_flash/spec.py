"""DeepSeek-V4.1-Flash registration matching GLM-5.3 PR #51708 contract."""

from __future__ import annotations

import logging
from functools import partial

from sglang.kernels.plugin_kernels.npu.spec import MegakernelSpec

from sgl_npu_mega.integration.binding import open_role
from sgl_npu_mega.integration.supported_models import DSV41_FLASH

from .bridge import accept, build_runtime

logger = logging.getLogger(__name__)


def _prepare(label: str, runner, cfg):
    steps = getattr(cfg, "speculative_num_steps", None) or 0
    try:
        return open_role(
            runner,
            cfg,
            label,
            accept=partial(accept, steps=steps),
            build_runtime=partial(build_runtime, decode_mode=(steps == 0)),
            constraints=DSV41_FLASH,
        )
    except Exception:
        logger.exception("[sgl_npu_mega] dsv41_flash prepare_%s failed", label)
        raise


def prepare_target(runner, cfg):
    return _prepare("target", runner, cfg)


def prepare_nextn(runner, cfg):
    return _prepare("nextn", runner, cfg)


TARGET = MegakernelSpec("target", prepare_target)
NEXTN = MegakernelSpec("nextn", prepare_nextn)
