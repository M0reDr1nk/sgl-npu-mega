import unittest

try:  # host / NPU-only dependencies: the CPU unit gate must skip, not fail
    import sglang.srt.disaggregation.decode  # noqa: F401
    import sglang.srt.disaggregation.utils  # noqa: F401
    import sglang.srt.plugins.hook_registry  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires sglang.srt.disaggregation.decode, sglang.srt.disaggregation.utils, sglang.srt.plugins.hook_registry: {exc}") from exc

import unittest
from collections import defaultdict
from types import SimpleNamespace as NS
from unittest.mock import patch

from sglang.srt.disaggregation.decode import DecodeTransferQueue, FINISH_ABORT
from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
from sglang.srt.plugins.hook_registry import HookRegistry

from sgl_npu_mega.integration.pd_decode import install_handoff_hook


class TestPDHandoff(unittest.TestCase):
    def setUp(self):
        install_handoff_hook.cache_clear()
        self.addCleanup(install_handoff_hook.cache_clear)

    def test_only_real_successful_transfer_marks_the_generation(self):
        def commit(queue, decode_req):
            self.assertEqual(decode_req.req.npu_draft_kv_generation, 3)
            if decode_req.case == "abort":
                decode_req.req.finished_reason = FINISH_ABORT()

        cases = ("real", "fake", "rebootstrap", "no_pool", "ring", "abort", "no_room")
        with (
            patch.object(HookRegistry, "_hooks", defaultdict(list)),
            patch.object(HookRegistry, "_patched", set()),
            patch.object(DecodeTransferQueue, "_commit_transfer_to_req", commit),
        ):
            install_handoff_hook()
            for case in cases:
                with self.subTest(case=case):
                    req = NS(
                        bootstrap_host=FAKE_BOOTSTRAP_HOST if case == "fake" else "peer",
                        bootstrap_room=0 if case == "no_room" else 41,
                        finished_reason=None,
                        retraction_count=4,
                        npu_draft_kv_generation=3,
                    )
                    prealloc = NS(
                        draft_token_to_kv_pool=None if case == "no_pool" else object(),
                        draft_kv_ring=object() if case == "ring" else None,
                    )
                    queue = NS(
                        scheduler=NS(disagg_decode_prealloc_queue=prealloc),
                        spec_algorithm=NS(is_none=lambda: False),
                    )
                    decode_req = NS(req=req, case=case, is_rebootstrap=case == "rebootstrap")
                    DecodeTransferQueue._commit_transfer_to_req(queue, decode_req)
                    self.assertEqual(
                        req.npu_draft_kv_generation, 4 if case == "real" else None
                    )


if __name__ == "__main__":
    unittest.main()
