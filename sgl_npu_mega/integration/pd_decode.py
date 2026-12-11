"""Record the generation of a verified PD draft KV handoff."""

import logging
from functools import cache

logger = logging.getLogger(__name__)

_TRANSFER_COMMIT = (
    "sglang.srt.disaggregation.decode.DecodeTransferQueue._commit_transfer_to_req"
)


@cache
def install_handoff_hook():
    """Install the AFTER hook that observes successful PD transfers (idempotent)."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if _TRANSFER_COMMIT in HookRegistry._patched:
        logger.warning("Ascend MK draft cannot attach to the PD transfer commit hook")
        return
    HookRegistry.register(_TRANSFER_COMMIT, _note_handoff, HookType.AFTER)
    HookRegistry.apply_hooks()
    if _TRANSFER_COMMIT not in HookRegistry._patched:
        logger.warning("Ascend MK draft could not install the PD transfer commit hook")


def _note_handoff(_result, queue, decode_req):
    from sglang.srt.disaggregation.decode import FINISH_ABORT, _is_fake_transfer

    req = decode_req.req
    prealloc = queue.scheduler.disagg_decode_prealloc_queue
    # The original method aborts on an invalid bootstrap room. A successful
    # real transfer carries the draft slots and its first-round seed together.
    ready = (
        not isinstance(req.finished_reason, FINISH_ABORT)
        and not queue.spec_algorithm.is_none()
        and not decode_req.is_rebootstrap
        and req.bootstrap_room
        and not _is_fake_transfer(req)
        and prealloc.draft_kv_ring is None
        and prealloc.draft_token_to_kv_pool is not None
    )
    req.npu_draft_kv_generation = req.retraction_count if ready else None
