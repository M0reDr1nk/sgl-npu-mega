"""Arg-time configuration gate: previous-first, warn-and-fall-back, never over-reject."""

import ast
import os
import pathlib
import subprocess
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from tests.unit._fixtures import make_server_cfg as _cfg
from sgl_npu_mega.integration import arg_gate
from sgl_npu_mega.integration.supported_models import SUPPORTED_MODELS

ROOT = pathlib.Path(__file__).resolve().parents[2]
try:
    import sglang.srt.arg_groups.resolution_hooks  # noqa: F401
    _HAS_SGLANG = True
except Exception:
    _HAS_SGLANG = False


class ArgGateCpuTests(unittest.TestCase):
    def setUp(self):
        arg_gate.reset_for_tests()
        self.addCleanup(arg_gate.reset_for_tests)

    def test_gate_imports_no_device_stack(self):
        for path in (ROOT / "sgl_npu_mega" / "__init__.py", ROOT / "sgl_npu_mega" / "integration" / "arg_gate.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                )
                for mod in mods:
                    self.assertNotIn(mod.split(".")[0], ("torch", "bladert"), f"{path.name} imports {mod}")

    def test_missing_host_mechanism_degrades(self):
        with patch.dict(sys.modules, {"sglang.srt.arg_groups.resolution_hooks": None}):
            self.assertFalse(arg_gate.install_arg_gate())


@unittest.skipUnless(_HAS_SGLANG, "requires sglang")
class ArgGateHostTests(unittest.TestCase):
    def setUp(self):
        arg_gate.reset_for_tests()
        self.addCleanup(arg_gate.reset_for_tests)

    def test_previous_runs_first_and_resolved_declarations_apply(self):
        args = _cfg(page_size=1)
        prev = Mock(side_effect=lambda a: setattr(a, "page_size", 128))
        arg_gate._around(args, prev)
        prev.assert_called_once_with(args)
        self.assertEqual(args.page_size, 128)

        resolved = _cfg(page_size=None, kv_cache_dtype="auto")
        resolved._resolved_overrides = [
            ("set_default_server_args", {"page_size": 128}),
            ("_page_size_default", {"kv_cache_dtype": "fp8_e4m3"}),
        ]
        arg_gate._around(resolved, Mock())

    def test_every_reason_listed_once_and_warnings_deduplicated(self):
        bad = _cfg(
            page_size=64, kv_cache_dtype="bf16", tp_size=2, disaggregation_mode="prefill",
            enable_two_batch_overlap=True, pp_size=2, enable_lora=True,
            enable_hierarchical_cache=True, return_hidden_states_mode="full",
            speculative_algorithm="EAGLE", speculative_eagle_topk=2,
            speculative_num_steps=1, speculative_num_draft_tokens=1,
        )
        with self.assertLogs(arg_gate.logger, level="WARNING") as caught:
            for _ in range(3):
                arg_gate._around(bad, Mock())
            arg_gate._around(_cfg(page_size=64), Mock())
        self.assertEqual(len(caught.records), 2)
        msg = caught.output[0]
        self.assertEqual(msg.count("\n  - "), 10)
        for piece in (
            "page_size=64, expected 128", "kv_cache_dtype='bf16', expected 'fp8_e4m3'",
            "tp_size=2, expected 8", "disaggregation_mode='prefill'", "enable_two_batch_overlap is enabled",
            "pp_size=2, expected 1", "enable_lora is enabled", "enable_hierarchical_cache is enabled",
            "return_hidden_states_mode='full'", "algorithm='EAGLE'",
        ):
            self.assertIn(piece, msg)

    def test_supported_disabled_other_and_unreadable_configs_do_not_warn(self):
        for cfg in (
            _cfg(),
            _cfg(speculative_algorithm="NEXTN", speculative_eagle_topk=1, speculative_num_steps=7,
                 speculative_num_draft_tokens=8, _model_config=NS(hf_config=NS(architectures=["GlmMoeDsaForCausalLMNextN"]))),
            _cfg(device="cuda", tp_size=2),
            _cfg(device="cpu", tp_size=2),
            _cfg(device=None, tp_size=2),
            _cfg(enable_npu_megakernel=False, tp_size=2),
            _cfg(enable_npu_megakernel=None, tp_size=2),
            _cfg(tp_size=2, _model_config=NS(hf_config=NS(architectures=["Qwen3MoeForCausalLM"]))),
            _cfg(tp_size=2, _model_config=NS(hf_config=None)),
            _cfg(tp_size=2, _model_config=None),
            NS(enable_npu_megakernel=True),
        ):
            with self.subTest(cfg=cfg):
                prev = Mock()
                arg_gate._around(cfg, prev)
                prev.assert_called_once_with(cfg)

    def test_real_server_args_and_hook_installation(self):
        from sglang.srt.arg_groups import resolution_hooks
        from sglang.srt.server_args import ServerArgs

        server_args = ServerArgs(
            model_path="dummy", device="npu", enable_npu_megakernel=True,
            tp_size=2, page_size=128, kv_cache_dtype="fp8_e4m3",
        )
        server_args._model_config = NS(hf_config=NS(architectures=["GlmMoeDsaForCausalLM"]))
        with self.assertLogs(arg_gate.logger, level="WARNING") as caught:
            arg_gate._around(server_args, Mock())
        self.assertEqual(caught.output[0].count("\n  - "), 1)
        self.assertIn("tp_size=2, expected 8", caught.output[0])

        registered = resolution_hooks._HOOKS.setdefault(arg_gate.STEP, [])
        del registered[:]
        self.addCleanup(registered.clear)
        self.assertTrue(arg_gate.install_arg_gate())
        self.assertTrue(arg_gate.install_arg_gate())
        self.assertEqual(len(registered), 1)

        def handle_other_validations(sa):
            sa.page_size = 128

        sa = _cfg(page_size=1)
        resolution_hooks.run_hook(handle_other_validations, sa)
        self.assertEqual(sa.page_size, 128)
        with self.assertLogs(arg_gate.logger, level="WARNING"):
            resolution_hooks.run_hook(handle_other_validations, _cfg(tp_size=2))

        arg_gate.reset_for_tests()
        with patch("sglang.srt.arg_groups.resolution_hooks.register_resolution_hook", side_effect=ValueError("bad")):
            self.assertFalse(arg_gate.install_arg_gate())

    def test_registration_installs_gate_and_stays_torch_free(self):
        from sgl_npu_mega import register

        with (
            patch("sglang.kernels.plugin_kernels.npu.spec.register") as reg,
            patch("sgl_npu_mega.integration.arg_gate.install_arg_gate") as gate,
        ):
            register()
        gate.assert_called_once_with()
        self.assertEqual({c.kwargs["architecture"] for c in reg.call_args_list}, set(SUPPORTED_MODELS))

        src = (
            "import sys; from sgl_npu_mega.integration import arg_gate; "
            "assert arg_gate.install_arg_gate() is True; "
            "assert 'torch' not in sys.modules and 'bladert' not in sys.modules"
        )
        res = subprocess.run(
            [sys.executable, "-c", src], capture_output=True, text=True,
            env=dict(os.environ, PYTHONPATH=str(ROOT)), cwd=str(ROOT), check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
