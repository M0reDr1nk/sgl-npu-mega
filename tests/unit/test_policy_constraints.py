"""Unit tests for parameterized ModelConstraints and page geometry in integration.policy."""

import os
import unittest
import warnings
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests.unit._fixtures import make_server_cfg as _cfg
from sgl_npu_mega.integration import policy
from sgl_npu_mega.integration.policy import (
    ModelConstraints,
    serving_batch_warnings,
    serving_config_failures,
    window_fits,
)
from sgl_npu_mega.integration.supported_models import GLM52


class PolicyConstraintTests(unittest.TestCase):
    def test_glm52_defaults_and_scheduling_modes(self):
        self.assertEqual((GLM52.page_size, GLM52.kv_cache_dtype, GLM52.tp_size, GLM52.max_window), (128, "fp8_e4m3", 8, None))
        self.assertEqual(serving_config_failures(_cfg(), constraints=GLM52), [])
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

    def test_dwdp_hidden_state_and_custom_constraints(self):
        self.assertEqual(
            serving_config_failures(_cfg(attn_dp_size=8, ep_size=8), constraints=GLM52),
            ["attn_dp_size=8, expected 1", "ep_size=8, expected 1"],
        )
        for mode in ("last", "full"):
            with self.subTest(mode=mode):
                self.assertEqual(
                    serving_config_failures(_cfg(return_hidden_states_mode=mode), constraints=GLM52),
                    [f"return_hidden_states_mode={mode!r}"],
                )
        custom = ModelConstraints(page_size=64, kv_cache_dtype="bf16", tp_size=4, max_window=4096)
        cfg = _cfg(page_size=64, kv_cache_dtype="bf16", tp_size=4)
        self.assertEqual(serving_config_failures(cfg, constraints=custom), [])
        default_failures = "; ".join(serving_config_failures(cfg, constraints=GLM52))
        for piece in ("page_size=64, expected 128", "kv_cache_dtype='bf16', expected 'fp8_e4m3'", "tp_size=4, expected 8"):
            self.assertIn(piece, default_failures)

    def test_missing_host_attributes_decline_instead_of_raising(self):
        sparse = NS(page_size=128, kv_cache_dtype="fp8_e4m3", tp_size=8)
        self.assertEqual(serving_config_failures(sparse, constraints=GLM52), [])
        bad = NS(page_size=64)
        failures = serving_config_failures(bad, constraints=GLM52)
        self.assertTrue(any("page_size=64" in item for item in failures))
        self.assertTrue(any("tp_size=None" in item for item in failures))

    def test_window_fits_respects_custom_max_window_and_2d_seq_lens(self):
        batch = NS(seq_lens_cpu=[4090])
        self.assertTrue(window_fits(batch, 6, max_window=4096))
        self.assertFalse(window_fits(batch, 7, max_window=4096))
        self.assertTrue(window_fits(batch, 7, max_window=128 * 128))
        # 2D tensor-like seq_lens_cpu (with reshape/tolist) must flatten cleanly.
        class _Fake2D:
            def __len__(self):
                return 2
            def reshape(self, *_):
                return self
            def tolist(self):
                return [10, 20]
        self.assertTrue(window_fits(NS(seq_lens_cpu=_Fake2D()), 5, positive=True, max_window=32))
        self.assertFalse(window_fits(NS(seq_lens_cpu=_Fake2D()), 15, positive=True, max_window=32))


    def test_declared_tp_sizes_spec_limit_and_backend_gates(self):
        constraints = ModelConstraints(128, "fp8_e4m3", 8, tp_sizes=(2, 4, 8))
        self.assertEqual(constraints.declared_tp_sizes(), (2, 4, 8))
        for size in (2, 4, 8):
            self.assertEqual(serving_config_failures(_cfg(tp_size=size), constraints=constraints), [])
        self.assertEqual(serving_config_failures(_cfg(tp_size=1), constraints=constraints),
                         ["tp_size=1, expected one of [2, 4, 8]"])
        with self.assertRaises(ValueError):
            ModelConstraints(128, "fp8_e4m3", 8, tp_sizes=(4,))

        too_deep = _cfg(speculative_algorithm="NEXTN", speculative_eagle_topk=1,
                        speculative_num_steps=8, speculative_num_draft_tokens=9)
        self.assertIn("steps=8", "".join(serving_config_failures(too_deep, constraints=GLM52)))
        backend = _cfg(cuda_graph_config=NS(decode=NS(backend="disabled")))
        self.assertEqual(serving_config_failures(backend, constraints=GLM52),
                         ["decode.backend='disabled', expected 'full'"])

        with patch.dict(os.environ, {"SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1"}):
            self.assertEqual(serving_config_failures(_cfg(), constraints=GLM52),
                             ["SGLANG_ENABLE_OVERLAP_PLAN_STREAM is enabled"])
        with patch.dict(os.environ, {"SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "maybe"}):
            failures = serving_config_failures(_cfg(), constraints=GLM52)
        self.assertEqual(len(failures), 1)
        self.assertIn("SGLANG_ENABLE_OVERLAP_PLAN_STREAM", failures[0])

    def test_batch_warnings_cover_batch_and_verify_token_limits(self):
        cfg = _cfg(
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
        cfg = _cfg(
            max_running_requests=32,
            speculative_algorithm="NEXTN",
            speculative_eagle_topk=1,
            speculative_num_steps=5,
            speculative_num_draft_tokens=6,
        )
        hints = serving_batch_warnings(cfg, constraints=GLM52, role="nextn")
        self.assertTrue(any("max_batch_size=16" in item for item in hints))
        self.assertFalse(any("max_verify_tokens" in item for item in hints))


class PageSlotsFallbackTests(unittest.TestCase):
    def setUp(self):
        policy._reset_page_geometry_cache()
        self.addCleanup(policy._reset_page_geometry_cache)

    def test_unavailable_server_args_warn_without_pinning_later_geometry(self):
        def unavailable():
            raise ValueError("Global server args is not set yet!")

        with patch("sgl_npu_mega.integration.policy._read_server_args", side_effect=unavailable):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(policy.page_slots(), policy.MIN_PAGE_SLOTS)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

        live = NS(page_size=128, context_length=131072)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with patch("sgl_npu_mega.integration.policy._read_server_args", return_value=None):
                self.assertEqual(policy.page_slots(), policy.MIN_PAGE_SLOTS)
            with patch("sgl_npu_mega.integration.policy._read_server_args", return_value=live) as reader:
                self.assertEqual(policy.page_slots(), 1024)
                self.assertEqual(policy.page_slots(), 1024)
                self.assertEqual(reader.call_count, 1)
            with patch("sgl_npu_mega.integration.policy._read_server_args", side_effect=unavailable) as reader:
                self.assertEqual(policy.page_slots(), 1024)
                self.assertEqual(reader.call_count, 0)


if __name__ == "__main__":
    unittest.main()
