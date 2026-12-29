"""Unit tests for parameterized ModelConstraints in integration.policy."""

import os
import unittest
import warnings
from types import SimpleNamespace as NS
from unittest.mock import patch

from sgl_npu_mega.integration import policy
from sgl_npu_mega.integration.policy import (
    ModelConstraints,
    serving_batch_warnings,
    serving_config_failures,
    window_fits,
)
from sgl_npu_mega.integration.supported_models import GLM52

from tests.unit._fixtures import serving_args


class PolicyConstraintTests(unittest.TestCase):
    def test_supported_constraints_match_glm52_defaults(self):
        self.assertEqual(GLM52.page_size, 128)
        self.assertEqual(GLM52.kv_cache_dtype, "fp8_e4m3")
        self.assertEqual(GLM52.tp_size, 8)
        self.assertIsNone(GLM52.max_window)
        self.assertEqual(serving_config_failures(serving_args(), constraints=GLM52), [])

    def test_resolved_dwdp_and_hidden_state_modes_still_decline(self):
        cfg = serving_args(attn_dp_size=8, ep_size=8)
        self.assertEqual(
            serving_config_failures(cfg, constraints=GLM52),
            ["attn_dp_size=8, expected 1", "ep_size=8, expected 1"],
        )
        for mode in ("last", "full"):
            with self.subTest(mode=mode):
                cfg = serving_args(return_hidden_states_mode=mode)
                self.assertEqual(
                    serving_config_failures(cfg, constraints=GLM52),
                    [f"return_hidden_states_mode={mode!r}"],
                )

    def test_scheduling_mode_does_not_gate_megakernel(self):
        for disabled in (False, True):
            with self.subTest(disable_overlap_schedule=disabled):
                cfg = serving_args(
                    disable_overlap_schedule=disabled,
                    speculative_algorithm="NEXTN",
                    speculative_eagle_topk=1,
                    speculative_num_steps=7,
                    speculative_num_draft_tokens=8,
                )
                self.assertEqual(serving_config_failures(cfg, constraints=GLM52), [])

    def test_custom_model_constraints_admit_non_glm_configs(self):
        custom = ModelConstraints(
            page_size=64,
            kv_cache_dtype="bf16",
            tp_size=4,
            max_window=4096,
        )
        cfg = serving_args(page_size=64, kv_cache_dtype="bf16", tp_size=4)
        self.assertEqual(serving_config_failures(cfg, constraints=custom), [])

        default_failures = "; ".join(serving_config_failures(cfg, constraints=GLM52))
        self.assertIn("page_size=64, expected 128", default_failures)
        self.assertIn("kv_cache_dtype='bf16', expected 'fp8_e4m3'", default_failures)
        self.assertIn("tp_size=4, expected 8", default_failures)

    def test_window_fits_respects_custom_max_window(self):
        batch = NS(seq_lens_cpu=[4090])
        self.assertTrue(window_fits(batch, 6, max_window=4096))
        self.assertFalse(window_fits(batch, 7, max_window=4096))
        self.assertTrue(window_fits(batch, 7, max_window=128 * 128))


class PageSlotsFallbackTests(unittest.TestCase):
    def setUp(self):
        self._clear_caches()
        self.addCleanup(self._clear_caches)

    @staticmethod
    def _clear_caches():
        policy._reset_page_geometry_cache()

    def test_defaults_and_warning_when_server_args_unavailable(self):
        def unavailable():
            raise ValueError("Global server args is not set yet!")

        with patch(
            "sgl_npu_mega.integration.policy._read_server_args", side_effect=unavailable
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(policy.page_slots(), policy.MIN_PAGE_SLOTS)
                self.assertEqual(policy._page_size(), policy.DEFAULT_PAGE_SIZE)
        self.assertTrue(
            any(issubclass(w.category, RuntimeWarning) for w in caught),
            "a RuntimeWarning is expected when server args are unavailable",
        )

    def test_unavailable_server_args_do_not_pin_later_geometry(self):
        def unavailable():
            raise ValueError("Global server args is not set yet!")

        live = NS(page_size=128, context_length=131072)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with patch(
                "sgl_npu_mega.integration.policy._read_server_args",
                side_effect=unavailable,
            ):
                self.assertEqual(policy.page_slots(), policy.MIN_PAGE_SLOTS)
                self.assertEqual(policy._page_size(), policy.DEFAULT_PAGE_SIZE)
            with patch(
                "sgl_npu_mega.integration.policy._read_server_args",
                return_value=None,
            ):
                self.assertEqual(policy.page_slots(), policy.MIN_PAGE_SLOTS)
                self.assertEqual(policy._page_size(), policy.DEFAULT_PAGE_SIZE)
            with patch(
                "sgl_npu_mega.integration.policy._read_server_args",
                return_value=live,
            ) as reader:
                self.assertEqual(policy.page_slots(), 1024)
                self.assertEqual(policy._page_size(), 128)
                self.assertEqual(policy.page_slots(), 1024)
                self.assertEqual(reader.call_count, 1)
            with patch(
                "sgl_npu_mega.integration.policy._read_server_args",
                side_effect=unavailable,
            ) as reader:
                self.assertEqual(policy.page_slots(), 1024)
                self.assertEqual(policy._page_size(), 128)
                self.assertEqual(reader.call_count, 0)


class DeclaredTPSizeTests(unittest.TestCase):
    def test_declared_set_admits_every_member(self):
        constraints = ModelConstraints(128, "fp8_e4m3", 8, tp_sizes=(2, 4, 8))
        self.assertEqual(constraints.declared_tp_sizes(), (2, 4, 8))
        for size in (2, 4, 8):
            self.assertEqual(
                serving_config_failures(serving_args(tp_size=size), constraints=constraints), []
            )
        failures = serving_config_failures(serving_args(tp_size=1), constraints=constraints)
        self.assertEqual(len(failures), 1)
        self.assertIn("tp_size=1, expected one of [2, 4, 8]", failures[0])

    def test_single_declared_size_keeps_the_historical_message(self):
        failures = serving_config_failures(serving_args(tp_size=4), constraints=GLM52)
        self.assertIn("tp_size=4, expected 8", failures)

    def test_tp_size_must_be_one_of_the_declared_sizes(self):
        with self.assertRaises(ValueError):
            ModelConstraints(128, "fp8_e4m3", 8, tp_sizes=(4,))

    def test_unparsable_plan_stream_switch_fails_closed(self):
        with patch.dict(os.environ, {"SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "maybe"}):
            failures = serving_config_failures(serving_args(), constraints=GLM52)
        self.assertEqual(len(failures), 1)
        self.assertIn("SGLANG_ENABLE_OVERLAP_PLAN_STREAM", failures[0])

    def test_missing_host_attributes_decline_instead_of_raising(self):
        sparse = NS(page_size=128, kv_cache_dtype="fp8_e4m3", tp_size=8)
        self.assertEqual(serving_config_failures(sparse, constraints=GLM52), [])
        bad = NS(page_size=64)
        failures = serving_config_failures(bad, constraints=GLM52)
        self.assertTrue(any("page_size=64" in item for item in failures))
        self.assertTrue(any("tp_size=None" in item for item in failures))

    def test_plan_stream_switch_is_reported(self):
        with patch.dict(os.environ, {"SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1"}):
            failures = serving_config_failures(serving_args(), constraints=GLM52)
        self.assertEqual(failures, ["SGLANG_ENABLE_OVERLAP_PLAN_STREAM is enabled"])


class BatchAndRoleConstraintTests(unittest.TestCase):
    def test_batch_warnings_cover_batch_and_verify_token_limits(self):
        cfg = serving_args(
            max_running_requests=16,
            cuda_graph_config=NS(decode=NS(backend="full", bs=[1, 16])),
            speculative_algorithm="NEXTN",
            speculative_eagle_topk=1,
            speculative_num_steps=7,
            speculative_num_draft_tokens=8,
        )
        # 16 rows and 128 verify tokens are the declared limits themselves, so
        # the exact boundary stays on the megakernel.
        self.assertEqual(serving_batch_warnings(cfg, constraints=GLM52), [])
        self.assertEqual(serving_config_failures(cfg, constraints=GLM52), [])

        cfg.max_running_requests = 32
        hints = serving_batch_warnings(cfg, constraints=GLM52)
        self.assertTrue(any("max_batch_size=16" in item for item in hints))
        self.assertTrue(any("max_verify_tokens=128" in item for item in hints))
        # A batch hint must not decline the whole binding.
        self.assertEqual(serving_config_failures(cfg, constraints=GLM52), [])

    def test_nextn_role_skips_target_verify_token_warning(self):
        cfg = serving_args(
            max_running_requests=32,
            speculative_algorithm="NEXTN",
            speculative_eagle_topk=1,
            speculative_num_steps=5,
            speculative_num_draft_tokens=6,
        )
        hints = serving_batch_warnings(cfg, constraints=GLM52, role="nextn")
        self.assertTrue(any("max_batch_size=16" in item for item in hints))
        self.assertFalse(any("max_verify_tokens" in item for item in hints))


if __name__ == "__main__":
    unittest.main()
