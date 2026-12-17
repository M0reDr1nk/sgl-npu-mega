"""Arg-time configuration gate: previous-first, warn-and-fall-back, never over-reject."""

import unittest
import ast
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

try:
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # Optional host stack on CPU.
    HOST_ERROR = str(exc)
else:
    HOST_ERROR = None

from sgl_npu_mega.integration import arg_gate
from sgl_npu_mega.integration.supported_models import SUPPORTED_MODELS

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _cfg(**overrides):
    base = dict(
        device="npu",
        enable_npu_megakernel=True,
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
        _model_config=NS(hf_config=NS(architectures=["GlmMoeDsaForCausalLM"])),
    )
    base.update(overrides)
    return NS(**base)


requires_host = unittest.skipIf(HOST_ERROR is not None, f"requires bladert, torch_npu: {HOST_ERROR}")


class ArgGateTests(unittest.TestCase):
    def setUp(self):
        arg_gate.reset_for_tests()
        self.addCleanup(arg_gate.reset_for_tests)
        if HOST_ERROR is not None:
            host = NS(resolved_view=lambda args: args)
            self.enterContext(patch.dict(sys.modules, {"sglang.srt.arg_groups.model_override_base": host}))

    def test_flash_tp_and_speculative_limits(self):
        model = NS(hf_config=NS(architectures=["Glm5NextForConditionalGeneration"]))
        for tp in (1, 2, 4, 8, 3):
            cfg = _cfg(page_size=512, kv_cache_dtype="bfloat16", tp_size=tp, _model_config=model)
            self.assertEqual(bool(arg_gate._failures(cfg)), tp == 3)
        for steps in (0, 1, 5, 7, 8):
            cfg = _cfg(page_size=512, kv_cache_dtype="bfloat16", _model_config=model,
                       speculative_algorithm="NEXTN", speculative_eagle_topk=1,
                       speculative_num_steps=steps, speculative_num_draft_tokens=steps + 1)
            self.assertEqual(bool(arg_gate._failures(cfg)), steps in (0, 8))

    def test_previous_runs_before_the_gate(self):
        # `previous` is what fixes the configuration the gate reads: a gate that
        # ran first would refuse this record, and one that never calls it would
        # drop the host step's declarations.
        server_args = _cfg(page_size=1)
        previous = Mock(side_effect=lambda args: setattr(args, "page_size", 128))
        arg_gate._around(server_args, previous)
        previous.assert_called_once_with(server_args)
        self.assertEqual(server_args.page_size, 128)

    def test_previous_runs_even_when_the_gate_warns(self):
        server_args = _cfg(tp_size=2)
        previous = Mock()
        with self.assertLogs(arg_gate.logger, level="WARNING"):
            arg_gate._around(server_args, previous)
        previous.assert_called_once_with(server_args)

    def test_every_reason_is_listed_once(self):
        server_args = _cfg(
            page_size=64,
            kv_cache_dtype="bf16",
            tp_size=2,
            disaggregation_mode="prefill",
            disable_overlap_schedule=True,
            pp_size=2,
            enable_lora=True,
            enable_hierarchical_cache=True,
            return_hidden_states_mode="full",
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=2,
            speculative_num_steps=1,
            speculative_num_draft_tokens=1,
        )
        with self.assertLogs(arg_gate.logger, level="WARNING") as caught:
            arg_gate._around(server_args, Mock())
        message = caught.output[0]
        self.assertEqual(message.count("page_size=64, expected 128"), 1)
        for piece in (
            "kv_cache_dtype='bf16', expected 'fp8_e4m3'",
            "tp_size=2, expected 8",
            "disaggregation_mode='prefill'",
            "disable_overlap_schedule is set",
            "pp_size=2, expected 1",
            "enable_lora is enabled",
            "enable_hierarchical_cache is enabled",
            "return_hidden_states_mode='full'",
            "algorithm='EAGLE'",
        ):
            self.assertIn(piece, message)
        self.assertEqual(message.count("\n  - "), 10)

    def test_supported_configuration_passes(self):
        arg_gate._around(_cfg(), Mock())
        arg_gate._around(
            _cfg(
                speculative_algorithm="NEXTN",
                speculative_eagle_topk=1,
                speculative_num_steps=7,
                speculative_num_draft_tokens=8,
                _model_config=NS(hf_config=NS(architectures=["GlmMoeDsaForCausalLMNextN"])),
            ),
            Mock(),
        )

    def test_non_npu_device_is_not_refused(self):
        for device in ("cuda", "cpu", None):
            with self.subTest(device=device):
                arg_gate._around(_cfg(device=device, tp_size=2), Mock())

    def test_disabled_megakernel_is_not_refused(self):
        # Without the opt-in flag the host never installs a megakernel, so an
        # unsupported configuration is a normal deployment.
        arg_gate._around(_cfg(enable_npu_megakernel=False, tp_size=2), Mock())
        arg_gate._around(_cfg(enable_npu_megakernel=None, tp_size=2), Mock())

    def test_other_and_unknown_architectures_are_not_refused(self):
        for model_config in (
            NS(hf_config=NS(architectures=["Qwen3MoeForCausalLM"])),
            NS(hf_config=NS(architectures=None)),
            NS(hf_config=None),
            None,
        ):
            with self.subTest(model_config=model_config):
                arg_gate._around(_cfg(tp_size=2, _model_config=model_config), Mock())

    def test_unreadable_record_does_not_fail_startup(self):
        server_args = NS(enable_npu_megakernel=True)
        previous = Mock()
        arg_gate._around(server_args, previous)
        previous.assert_called_once_with(server_args)

    @requires_host
    def test_declarations_are_read_like_prepare_reads_them(self):
        # The raw record is not what `prepare` reads: resolution declares
        # page_size and the KV dtype over it. Reading the raw fields would
        # refuse a configuration the host resolved into a supported one.
        server_args = _cfg(page_size=None, kv_cache_dtype="auto")
        server_args._resolved_overrides = [
            ("set_default_server_args", {"page_size": 128}),
            ("_page_size_default", {"kv_cache_dtype": "fp8_e4m3"}),
        ]
        arg_gate._around(server_args, Mock())

    @requires_host
    def test_real_record_fields_are_all_readable(self):
        from sglang.srt.server_args import ServerArgs

        server_args = ServerArgs(
            model_path="dummy",
            device="npu",
            enable_npu_megakernel=True,
            tp_size=2,
            page_size=128,
            kv_cache_dtype="fp8_e4m3",
        )
        server_args._model_config = NS(hf_config=NS(architectures=["GlmMoeDsaForCausalLM"]))
        with self.assertLogs(arg_gate.logger, level="WARNING") as caught:
            arg_gate._around(server_args, Mock())
        self.assertEqual(caught.output[0].count("\n  - "), 1)
        self.assertIn("tp_size=2, expected 8", caught.output[0])

    @requires_host
    def test_host_mechanism_binds_the_wrapper(self):
        from sglang.srt.arg_groups import resolution_hooks

        registered = resolution_hooks._HOOKS.setdefault(arg_gate.STEP, [])
        del registered[:]
        self.addCleanup(lambda: registered.clear())

        self.assertTrue(arg_gate.install_arg_gate())
        self.assertEqual(len(registered), 1)

        def handle_other_validations(server_args):
            server_args.page_size = 128

        server_args = _cfg(page_size=1)
        resolution_hooks.run_hook(handle_other_validations, server_args)
        self.assertEqual(server_args.page_size, 128)

        with self.assertLogs(arg_gate.logger, level="WARNING"):
            resolution_hooks.run_hook(handle_other_validations, _cfg(tp_size=2))

    @requires_host
    def test_repeated_install_registers_once(self):
        from sglang.srt.arg_groups import resolution_hooks

        registered = resolution_hooks._HOOKS.setdefault(arg_gate.STEP, [])
        del registered[:]
        self.addCleanup(lambda: registered.clear())

        self.assertTrue(arg_gate.install_arg_gate())
        self.assertTrue(arg_gate.install_arg_gate())
        self.assertEqual(len(registered), 1)

    def test_repeated_resolution_is_idempotent(self):
        server_args = _cfg(tp_size=2)
        previous = Mock()
        with self.assertLogs(arg_gate.logger, level="WARNING") as caught:
            for _ in range(3):
                arg_gate._around(server_args, previous)
        self.assertEqual(previous.call_count, 3)
        self.assertEqual(len(caught.records), 1, "the same reasons warn once")
        self.assertIn("tp_size=2, expected 8", caught.output[0])
        self.assertFalse(hasattr(server_args, "_resolved_overrides"))

    def test_unsupported_configuration_does_not_fail_startup(self):
        # The host keeps serving with its native NPU path; only `prepare`
        # declines the megakernel.
        arg_gate._around(_cfg(tp_size=2), Mock())

    def test_distinct_reason_sets_each_warn_once(self):
        with self.assertLogs(arg_gate.logger, level="WARNING") as caught:
            arg_gate._around(_cfg(tp_size=2), Mock())
            arg_gate._around(_cfg(tp_size=2), Mock())
            arg_gate._around(_cfg(page_size=64), Mock())
        self.assertEqual(len(caught.records), 2)

    def test_missing_host_mechanism_degrades(self):
        with patch.dict(sys.modules, {"sglang.srt.arg_groups.resolution_hooks": None}):
            self.assertFalse(arg_gate.install_arg_gate())

    @requires_host
    def test_unoverridable_step_degrades(self):
        with patch(
            "sglang.srt.arg_groups.resolution_hooks.register_resolution_hook",
            side_effect=ValueError("not an overridable resolution hook"),
        ):
            self.assertFalse(arg_gate.install_arg_gate())

    @requires_host
    def test_registration_installs_the_gate(self):
        from sgl_npu_mega import register

        with (
            patch("sglang.kernels.plugin_kernels.npu.spec.register") as register_spec,
            patch("sgl_npu_mega.integration.profile_follow.install_profile_follow"),
            patch("sgl_npu_mega.integration.arg_gate.install_arg_gate") as gate,
        ):
            register()
        gate.assert_called_once_with()
        # The gate only speaks for the architectures a spec is registered for.
        self.assertEqual(
            {call.kwargs["architecture"] for call in register_spec.call_args_list},
            set(SUPPORTED_MODELS),
        )

    @requires_host
    def test_supported_table_entry_is_the_glm52_spec_constraints(self):
        from sgl_npu_mega.models.glm52.spec import GLM52
        from sgl_npu_mega.models.glm53_flash.glm53_flash_spec import GLM53_FLASH

        self.assertIs(GLM52, SUPPORTED_MODELS["GlmMoeDsaForCausalLM"].constraints)
        for name in ("Glm5NextForConditionalGeneration", "Glm5NextForConditionalGenerationNextN"):
            self.assertIs(GLM53_FLASH, SUPPORTED_MODELS[name].constraints)
        arg_gate._around(
            _cfg(
                page_size=512,
                kv_cache_dtype="bfloat16",
                tp_size=8,
                _model_config=NS(hf_config=NS(architectures=["Glm5NextForConditionalGeneration"])),
            ),
            Mock(),
        )

    def test_gate_imports_no_device_stack(self):
        for path in (
            ROOT / "sgl_npu_mega" / "__init__.py",
            ROOT / "sgl_npu_mega" / "integration" / "arg_gate.py",
        ):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                else:
                    continue
                for module in modules:
                    root = module.split(".")[0]
                    self.assertNotIn(
                        root, ("torch", "bladert"), f"{path.name} imports {module}"
                    )

    @requires_host
    def test_importing_and_installing_stays_torch_free(self):
        source = (
            "import sys;"
            "from sgl_npu_mega.integration import arg_gate;"
            "assert arg_gate.install_arg_gate() is True;"
            "assert 'torch' not in sys.modules, 'torch imported';"
            "assert 'bladert' not in sys.modules, 'bladert imported'"
        )
        environment = dict(os.environ, PYTHONPATH=str(ROOT))
        result = subprocess.run(
            [sys.executable, "-c", source],
            capture_output=True,
            text=True,
            env=environment,
            cwd=str(ROOT),
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
