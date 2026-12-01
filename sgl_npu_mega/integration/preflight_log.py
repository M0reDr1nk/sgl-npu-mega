"""Log a preflight failure before the exception leaves the plugin."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def log_failure(label: str) -> None:
    logger.exception("[sgl_npu_mega] %s failed", label)
