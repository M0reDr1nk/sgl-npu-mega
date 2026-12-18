"""Unit tests for parameterized ModelConstraints in integration.policy."""

import unittest
import warnings
from types import SimpleNamespace as NS
from unittest.mock import patch

from sgl_npu_mega.integration import policy
from sgl_npu_mega.integration.policy import (
    ModelConstraints,
    serving_config_failures,
    open_glm_capture,
    open_native_capture,
    window_fits,
)
from sgl_npu_mega.integration.supported_models import GLM52


def _cfg(**overrides):
    base = dict(
        page_size=128,
        kv_cache_dtype="fp8_e4m3",
        disaggregation_mode="null",
        disable_overlap_schedule=False,
        attn_dp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        attn_cp_size=1,
        moe_dp_size=1,
        dcp_size=1,
        tp_size=8,
        enable_return_routed_experts=False,
        enable_return_indexer_topk=False,
        enable_hisparse=False,
        enable_hierarchical_cache=False,
        enable_lora=False,
        enable_two_batch_overlap=False,
        speculative_adaptive=False,
        enable_multi_layer_eagle=False,
        speculative_use_rejection_sampling=False,
        return_hidden_states_mode=None,
        speculative_algorithm=None,
        speculative_eagle_topk=None,
        speculative_num_steps=None,
        speculative_num_draft_tokens=None,
    )
    base.update(overrides)
    return NS(**base)


class PolicyConstraintTests(unittest.TestCase):
    def test_supported_constraints_match_glm52_defaults(self):
        self.assertEqual(GLM52.page_size, 128)
        self.assertEqual(GLM52.kv_cache_dtype, "fp8_e4m3")
        self.assertEqual(GLM52.tp_size, 8)
        self.assertIsNone(GLM52.max_window)
        self.assertEqual(serving_config_failures(_cfg(), constraints=GLM52), [])

    def test_resolved_dwdp_and_hidden_state_modes_still_decline(self):
        cfg = _cfg(attn_dp_size=8, ep_size=8)
        self.assertEqual(
            serving_config_failures(cfg, constraints=GLM52),
            ["attn_dp_size=8, expected 1", "ep_size=8, expected 1"],
        )
        for mode in ("last", "full"):
            with self.subTest(mode=mode):
                cfg = _cfg(return_hidden_states_mode=mode)
                self.assertEqual(
                    serving_config_failures(cfg, constraints=GLM52),
                    [f"return_hidden_states_mode={mode!r}"],
                )

    def test_scheduling_mode_does_not_gate_megakernel(self):
        for disabled in (False, True):
            with self.subTest(disable_overlap_schedule=disabled):
                cfg = _cfg(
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
        cfg = _cfg(page_size=64, kv_cache_dtype="bf16", tp_size=4)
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

    def test_open_glm_capture_alias_is_preserved(self):
        self.assertIs(open_glm_capture, open_native_capture)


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


if __name__ == "__main__":
    unittest.main()
