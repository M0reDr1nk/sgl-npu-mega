"""Static-scheduling P2P policy for GLM-5.2 graph capture.

GLM-5.2 records ordinary ``_c10d_functional`` AllReduce (attention o_proj and
each MLP) plus the LM-head AllGather inside its MegaKernel graph.  Under static
scheduling the captured graph fixes the P2P channel for every payload, so this
policy pins the OneShot/TwoShot byte ceilings while the graph is recorded.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

from sgl_npu_mega.integration.env import env_flag

logger = logging.getLogger(__name__)

# TP8 Verify BS4 x width8 is 32 rows x 6144 BF16 = 384 KiB.  Keeping this on
# OneShot preserves the default small-message path; larger Verify buckets use
# the disjoint TwoShot channel up to 2 MiB.
_P2P_MAX_BYTES = 384 * 1024
_P2P_TWOSHOT_MAX_BYTES = 2 * 1024 * 1024
_DEFAULT_POLICY = (None, 0)


def p2p_policy_enabled() -> bool:
    """Whether GLM-5.2 applies the static P2P OneShot/TwoShot policy."""
    return env_flag("SGLANG_GLM52_MK_P2P_POLICY", default=True, strict=True)


def static_p2p_limits() -> tuple:
    """Return ``(oneshot, twoshot)`` ceilings or the original strategy."""
    if not p2p_policy_enabled():
        return _DEFAULT_POLICY
    from bladert.graph.compile.scheduling import SCHEDULING_MODE

    if SCHEDULING_MODE not in ("static", "dynamic"):
        return _DEFAULT_POLICY
    return _P2P_MAX_BYTES, _P2P_TWOSHOT_MAX_BYTES


@contextmanager
def collective_p2p_policy():
    """Apply the static P2P ceilings while GLM-5.2 captures its graph."""
    oneshot, twoshot = static_p2p_limits()
    if oneshot is None:
        yield
        return
    from sgl_npu_mega.operators.collectives import supports_fixed_vector_lanes

    if not supports_fixed_vector_lanes():
        logger.info("[sgl_npu_mega] GLM-5.2 P2P policy unavailable: fixed Vector lanes unavailable")
        yield
        return
    from sgl_npu_mega.operators.collectives.provider import override_p2p_max_bytes

    with override_p2p_max_bytes(oneshot, p2p_twoshot_max_bytes=twoshot):
        yield
