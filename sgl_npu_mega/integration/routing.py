"""Cross-rank routing votes shared by binding, draft, and graph backends.

This module deliberately has no intra-package imports so that execution
modules can depend on it without forming an import cycle.
"""

import logging
import os
import time
from enum import IntEnum

import torch
import torch.distributed as dist
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_VOTE_TIMING = os.getenv("SGLANG_ASCEND_VOTE_TIMING") == "1"


class TargetRoute(IntEnum):
    """Execution route for a target bucket: host fallback, generic MK, or short-context."""

    HOST = 0
    GENERIC = 1
    SHORT = 2


def _minimum_tp_vote(local):
    vote = torch.tensor(int(local), dtype=torch.int32, device="cpu")
    started = time.perf_counter()
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
    if _VOTE_TIMING:
        logger.info(
            "TP vote %.3f ms local=%s rank=%s",
            (time.perf_counter() - started) * 1e3,
            int(local),
            get_parallel().tp_rank,
        )
    return vote.item()


def agree_target_route(local):
    """Return the MIN-voted target route across all TP ranks."""
    return TargetRoute(_minimum_tp_vote(local))


def all_admit(local):
    """Return ``True`` only when every TP rank admits the step."""
    return bool(_minimum_tp_vote(local))
