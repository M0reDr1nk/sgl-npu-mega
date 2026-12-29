"""Cross-rank routing votes shared by binding, draft, and graph backends.

This module only imports the dependency-free env helper in addition to stdlib,
torch, and SGLang's runtime context, so execution modules can depend on it
without forming an import cycle.
"""

import logging
import time
from enum import IntEnum

import torch
import torch.distributed as dist
from sglang.srt.runtime_context import get_parallel

from sgl_npu_mega.integration.env import env_flag

logger = logging.getLogger(__name__)

_VOTE_TIMING = env_flag("MK_VOTE_TIMING")


class TargetRoute(IntEnum):
    """Execution route for a target bucket: host fallback, generic MK, or short-context."""

    HOST = 0
    GENERIC = 1
    SHORT = 2


def check_tp_routing(*, vote_mode: str, pd_decode: bool) -> None:
    """All ranks must enter or skip the same routing collectives during replay."""
    group = get_parallel().tp_group.cpu_group
    local = (vote_mode, pd_decode)
    configs = [None] * dist.get_world_size(group)
    dist.all_gather_object(configs, local, group=group)
    if any(config != local for config in configs):
        raise RuntimeError(
            f"NPU megakernel TP ranks disagree on (vote_mode, pd_decode): {configs}"
        )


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


def has_tp_peers():
    """Check the serving TP topology once distributed state is initialized."""
    return dist.is_initialized() and get_parallel().tp_size > 1


def agree_target_route(local):
    """Return the MIN-voted target route across all TP ranks."""
    return TargetRoute(_minimum_tp_vote(local))


def all_admit(local):
    """Return ``True`` only when every TP rank admits the step."""
    return _minimum_tp_vote(local) > 0
