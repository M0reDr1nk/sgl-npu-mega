"""Unit tests for parameterized ModelConstraints in integration.policy."""

import os
import unittest
import warnings
from types import SimpleNamespace as NS
from unittest.mock import patch

from sgl_npu_mega.integration import policy
from sgl_npu_mega.integration.policy import (
    DEFAULT_MODEL_CONSTRAINTS,
    ModelConstraints,
    linear_config,
    linear_config_failures,
    open_glm_capture,
    open_native_capture,
    window_fits,
)


def _cfg(**overrides):
    base = dict(
        device="npu",
        page_size=128,
        kv_cache_dtype="fp8_e4m3",
        disaggregation_mode="null",
        disable_overlap_schedule=False,
        attn_dp_size=1,
        dwdp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        attn_cp_size=1,
        moe_dp_size=1,
        dcp_size=1,
        tp_size=8,
        enable_return_hidden_states=False,
        enable_return_routed_experts=False,
        enable_return_indexer_topk=False,
        enable_hisparse=False,
        enable_hierarchical_cache=False,
        enable_watermark=False,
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
    def test_default_constraints_match_glm52_defaults(self):
        self.assertEqual(DEFAULT_MODEL_CONSTRAINTS.page_size, 128)
        self.assertEqual(DEFAULT_MODEL_CONSTRAINTS.kv_cache_dtype, "fp8_e4m3")
        self.assertEqual(DEFAULT_MODEL_CONSTRAINTS.tp_size, 8)
        self.assertIsNone(DEFAULT_MODEL_CONSTRAINTS.max_window)
        self.assertEqual(linear_config_failures(_cfg()), [])
        self.assertTrue(linear_config(_cfg()))

    def test_custom_model_constraints_admit_non_glm_configs(self):
        custom = ModelConstraints(
            page_size=64,
            kv_cache_dtype="bf16",
            tp_size=4,
            max_window=4096,
        )
        cfg = _cfg(page_size=64, kv_cache_dtype="bf16", tp_size=4)
        self.assertEqual(linear_config_failures(cfg, constraints=custom), [])
        self.assertTrue(linear_config(cfg, constraints=custom))

        default_failures = "; ".join(linear_config_failures(cfg))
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

        with patch.dict(os.environ, {"SGLANG_NPU_MK_PAGE_SLOTS": ""}), patch(
            "sgl_npu_mega.integration.policy._read_server_args", side_effect=unavailable
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(policy.page_slots(), policy.DEFAULT_PAGE_SIZE)
                self.assertEqual(policy._page_size(), policy.DEFAULT_PAGE_SIZE)
        self.assertTrue(
            any(issubclass(w.category, RuntimeWarning) for w in caught),
            "a RuntimeWarning is expected when server args are unavailable",
        )

    def test_explicit_page_slots_override_wins(self):
        with patch.dict(os.environ, {"SGLANG_NPU_MK_PAGE_SLOTS": "256"}):
            self.assertEqual(policy.page_slots(), 256)

    def test_invalid_page_slots_override_raises(self):
        for bad in ("0", "300"):
            with self.subTest(value=bad), patch.dict(
                os.environ, {"SGLANG_NPU_MK_PAGE_SLOTS": bad}
            ):
                with self.assertRaises(ValueError):
                    policy.page_slots()

    def test_unavailable_server_args_do_not_pin_later_geometry(self):
        def unavailable():
            raise ValueError("Global server args is not set yet!")

        live = NS(page_size=128, context_length=131072)
        with patch.dict(os.environ, {"SGLANG_NPU_MK_PAGE_SLOTS": ""}), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with patch(
                "sgl_npu_mega.integration.policy._read_server_args",
                side_effect=unavailable,
            ):
                self.assertEqual(policy.page_slots(), policy.DEFAULT_PAGE_SIZE)
                self.assertEqual(policy._page_size(), policy.DEFAULT_PAGE_SIZE)
            with patch(
                "sgl_npu_mega.integration.policy._read_server_args",
                return_value=None,
            ):
                self.assertEqual(policy.page_slots(), policy.DEFAULT_PAGE_SIZE)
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
