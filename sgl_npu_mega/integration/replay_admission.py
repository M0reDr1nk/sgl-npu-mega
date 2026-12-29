"""Resolve replay readiness and fatal preparation errors across TP ranks."""

import logging
import os
import sys
from contextlib import suppress
from enum import IntEnum

from sglang.srt.runtime_context import get_parallel

from .routing import _minimum_tp_vote, has_tp_peers
from .tensor_bind import AddressChangedError

logger = logging.getLogger(__name__)


class ReplayStatus(IntEnum):
    """MIN gives a broken address contract priority over native fallback."""

    FATAL = -1
    DECLINE = 0
    READY = 1


def _stop_replicated_worker(error):
    # SGLang's subprocess watchdog tears down the workers when this rank exits.
    # A healthy rank may already be launching a device collective.
    try:
        rank = "unknown"
        with suppress(Exception):
            rank = get_parallel().tp_rank
        with suppress(Exception):
            logger.critical(
                "Fatal replicated graph preparation failure rank=%s pid=%d error=%s",
                rank, os.getpid(), type(error).__name__, exc_info=error,
            )
        current = logger
        while current is not None:
            for handler in current.handlers:
                with suppress(Exception):
                    handler.flush()
            current = current.parent if current.propagate else None
        for stream in (sys.stderr, sys.stdout):
            with suppress(Exception):
                stream.flush()
    finally:
        os._exit(1)


def admit_replay(mode, ready, error=None, *, fatal=False):
    """Resolve local validation before any rank launches a Session collective.

    In replicated mode, a decline without an error must be rank-equivalent.
    Local validation failures on a selected graph must be reported as errors.
    """
    if mode == "replicated":
        if error is not None:
            if has_tp_peers():
                _stop_replicated_worker(error)
            raise error
        return ready
    local = ReplayStatus.READY if ready else ReplayStatus.DECLINE
    # Native preparation failure cannot safely fall back; share the FATAL vote with address invalidation.
    if error is not None and (fatal or isinstance(error, AddressChangedError)):
        local = ReplayStatus.FATAL
    elif error is not None:
        logger.warning("Local graph validation declined replay", exc_info=error)
        local = ReplayStatus.DECLINE
    status = _minimum_tp_vote(local)
    if status == ReplayStatus.FATAL:
        if local == ReplayStatus.FATAL:
            raise error
        raise AddressChangedError("Fatal graph input preparation failure on a TP rank, rebuild graph") from error
    return status == ReplayStatus.READY
