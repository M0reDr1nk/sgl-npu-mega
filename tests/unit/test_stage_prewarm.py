"""Serving-variant staging prewarm (capture replay with the live request table)."""

import os
import types
import unittest

import torch

from sgl_npu_mega.integration.env import warmup_enabled

from importlib import import_module

fixtures = import_module(".graph_backend_fixtures", __package__) if __package__ else import_module("graph_backend_fixtures")
graph, bridge = fixtures.warmup_modules()
TargetRoute = graph.TargetRoute
Glm52PackedDecodeBridge = bridge.Glm52PackedDecodeBridge
NextNBridge = bridge.NextNBridge


class TargetPrewarmTests(unittest.TestCase):
    def test_target_uses_serving_slot_dtype_without_changing_capture(self):
        calls = []

        class Fake:
            def _target_inputs(self, batch, input_ids, mode, variant):
                calls.append((mode, variant, input_ids.dtype, batch.out_cache_loc.dtype))

        for mode, variant, dtype in (
            ("target_verify", TargetRoute.GENERIC, torch.int64),
            ("target_verify", TargetRoute.SHORT, torch.int64),
            ("target_decode", TargetRoute.GENERIC, torch.int32),
        ):
            with self.subTest(mode=mode, variant=variant):
                slots = torch.zeros(5 if mode == "target_verify" else 1, dtype=torch.int32)
                batch = types.SimpleNamespace(input_ids=slots.long(), out_cache_loc=slots)
                Glm52PackedDecodeBridge.prewarm_serving_staging(
                    Fake(), batch, mode=mode, variant=variant, steps=4
                )
                self.assertEqual(calls.pop(), (mode, variant, torch.int64, dtype))
                self.assertIs(batch.out_cache_loc, slots)


class NextNPrewarmTests(unittest.TestCase):
    def _batch(self):
        spec = types.SimpleNamespace(
            topk_index=torch.zeros(4, 1, dtype=torch.int64),
            hidden_states=torch.zeros(4, 8, dtype=torch.bfloat16),
        )
        return types.SimpleNamespace(
            spec_info=spec,
            batch_size=4,
            out_cache_loc=torch.zeros(4 * 5, dtype=torch.int32),
        )

    def test_fused_draft_replays_round_inputs(self):
        calls = []

        class Fake:
            def draft_round_inputs(self, batch, ids, hidden, *, steps, short, bind_output):
                calls.append((steps, short, bind_output, batch.out_cache_loc.dtype))

        batch = self._batch()
        slots = batch.out_cache_loc
        NextNBridge.prewarm_serving_staging(
            Fake(), batch, mode="draft_decode", variant=TargetRoute.SHORT, steps=5)
        self.assertEqual(calls, [(5, True, True, torch.int64)])
        self.assertIs(batch.out_cache_loc, slots)

    def test_stepwise_draft_replays_step_inputs(self):
        calls = []

        class Fake:
            def _draft_step_inputs(self, batch, ids, hidden, slots):
                calls.append((tuple(slots.shape), slots.dtype))

        batch = self._batch()
        slots = batch.out_cache_loc
        NextNBridge.prewarm_serving_staging(
            Fake(), batch, mode="draft_decode_step", variant=TargetRoute.GENERIC, steps=5)
        self.assertEqual(calls, [((4,), torch.int64)])
        self.assertIs(batch.out_cache_loc, slots)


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
