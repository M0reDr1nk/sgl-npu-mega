"""CPU contracts for the GLM-5.2 static P2P policy."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert, torch_npu: {exc}") from exc

from sgl_npu_mega.models.glm52 import glm5_2_collectives as coll
from sgl_npu_mega.operators import collectives
from sgl_npu_mega.operators.collectives import provider


def _active_policy():
    return provider._P2P_MAX_BYTES_OVERRIDE.get(), provider._P2P_TWOSHOT_MAX_BYTES_OVERRIDE.get()


def _scheduling(mode):
    return patch.dict(sys.modules, {"bladert.graph.compile.scheduling": NS(SCHEDULING_MODE=mode)})


class TestGlm52CollectivePolicy(unittest.TestCase):
    def test_static_policy_selects_glm52_channels(self):
        policy = (384 * 1024, 2 * 1024 * 1024)
        for mode in ("static", "dynamic"):
            with self.subTest(mode=mode):
                with _scheduling(mode), patch.object(collectives, "supports_fixed_vector_lanes", return_value=True):
                    self.assertEqual(coll.static_p2p_limits(), policy)
                    with coll.collective_p2p_policy():
                        self.assertEqual(_active_policy(), policy)
                        # TP8, hidden=6144, 64 vector cores: verify and draft hidden AllReduce.
                        for rows, expected in (
                            (4, "oneshot"),
                            (16, "oneshot"),
                            (24, "oneshot"),  # BS4 x width6 = 288 KiB, covered by OneShot ceiling
                            (32, "oneshot"),  # BS4 x width8 = 384 KiB
                            (48, "twoshot"),  # BS8 x width6 = 576 KiB
                            (96, "twoshot"),  # BS16 x width6 = 1.125 MiB
                            (128, "twoshot"),  # max verify tokens = 1.5 MiB
                        ):
                            with self.subTest(rows=rows):
                                sample = torch.empty(rows, 6144, dtype=torch.bfloat16)
                                self.assertEqual(
                                    provider.NativeCollectives.p2p_channel(sample, 64, 8),
                                    (expected, 64),
                                )
                self.assertEqual(_active_policy(), (None, 0))

    def test_disabled_or_non_static_policy_keeps_original_channel(self):
        for mode, env in (
            ("unsupported", {}),
            ("static", {"SGLANG_GLM52_MK_P2P_POLICY": "0"}),
            ("dynamic", {"SGLANG_GLM52_MK_P2P_POLICY": "0"}),
        ):
            with self.subTest(mode=mode, env=env):
                with (
                    _scheduling(mode),
                    patch.dict(os.environ, env, clear=True),
                    patch.object(collectives, "supports_fixed_vector_lanes", return_value=True),
                ):
                    self.assertEqual(coll.static_p2p_limits(), coll._DEFAULT_POLICY)
                    sample = torch.empty(96, 6144, dtype=torch.bfloat16)
                    with coll.collective_p2p_policy():
                        self.assertEqual(_active_policy(), (None, 0))
                        self.assertEqual(
                            provider.NativeCollectives.p2p_channel(sample, 64, 8),
                            ("oneshot", 64),
                        )
        with _scheduling("static"), patch.dict(os.environ, {"SGLANG_GLM52_MK_P2P_POLICY": "bad"}, clear=True):
            with self.assertRaisesRegex(ValueError, "SGLANG_GLM52_MK_P2P_POLICY"):
                coll.p2p_policy_enabled()

    def test_policy_context_restores_and_declines_without_fixed_lanes(self):
        policy = (384 * 1024, 2 * 1024 * 1024)
        before = _active_policy()
        with _scheduling("static"), patch.object(collectives, "supports_fixed_vector_lanes", return_value=True):
            with coll.collective_p2p_policy():
                self.assertEqual(_active_policy(), policy)
            self.assertEqual(_active_policy(), before)
        with _scheduling("static"), patch.object(collectives, "supports_fixed_vector_lanes", return_value=False):
            with coll.collective_p2p_policy():
                self.assertEqual(_active_policy(), before)


if __name__ == "__main__":
    unittest.main()
