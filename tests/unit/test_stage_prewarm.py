"""Serving-variant staging prewarm (capture replay with the live request table)."""

import os
import types
import unittest

import torch

from sgl_npu_mega.integration.env import warmup_enabled
from sgl_npu_mega.integration.routing import TargetRoute
from sgl_npu_mega.models.glm52.sglang_bridge import (
    Glm52PackedDecodeBridge,
    NextNBridge,
)


class TargetPrewarmTests(unittest.TestCase):
    def test_replays_target_inputs_with_real_dtype(self):
        calls = []

        class Fake:
            def _target_inputs(self, batch, input_ids, mode, variant):
                calls.append((mode, variant, input_ids.dtype))
                return None

        batch = types.SimpleNamespace(input_ids=torch.zeros(8, dtype=torch.int64))
        Glm52PackedDecodeBridge.prewarm_serving_staging(
            Fake(), batch, mode="target_verify", variant=TargetRoute.SHORT, steps=5)
        self.assertEqual(calls, [("target_verify", TargetRoute.SHORT, torch.int64)])


class NextNPrewarmTests(unittest.TestCase):
    def _batch(self):
        spec = types.SimpleNamespace(
            topk_index=torch.zeros(4, 1, dtype=torch.int64),
            hidden_states=torch.zeros(4, 8, dtype=torch.bfloat16),
        )
        return types.SimpleNamespace(
            spec_info=spec,
            batch_size=4,
            out_cache_loc=torch.zeros(4 * 5, dtype=torch.int64),
        )

    def test_fused_draft_replays_round_inputs(self):
        calls = []

        class Fake:
            def draft_round_inputs(self, batch, ids, hidden, *, steps, short, bind_output):
                calls.append((steps, short, bind_output))

        NextNBridge.prewarm_serving_staging(
            Fake(), self._batch(), mode="draft_decode", variant=TargetRoute.SHORT, steps=5)
        self.assertEqual(calls, [(5, True, True)])

    def test_stepwise_draft_replays_step_inputs(self):
        calls = []

        class Fake:
            def _draft_step_inputs(self, batch, ids, hidden, slots):
                calls.append(tuple(slots.shape))

        NextNBridge.prewarm_serving_staging(
            Fake(), self._batch(), mode="draft_decode_step", variant=TargetRoute.GENERIC, steps=5)
        self.assertEqual(len(calls), 1)


class EnvGateTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(lambda: os.environ.pop("SGLANG_NPU_MK_STAGE_PREWARM", None))

    def test_default_enabled(self):
        self.assertTrue(warmup_enabled("SGLANG_NPU_MK_STAGE_PREWARM"))

    def test_disabled(self):
        os.environ["SGLANG_NPU_MK_STAGE_PREWARM"] = "0"
        self.assertFalse(warmup_enabled("SGLANG_NPU_MK_STAGE_PREWARM"))


if __name__ == "__main__":
    unittest.main()
