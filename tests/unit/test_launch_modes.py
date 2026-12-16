import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

LAUNCH = Path(__file__).resolve().parents[2] / "scripts" / "launch.sh"

# launch.sh ends with `exec "${PYTHON:-python3}" -m sglang.launch_server ...`, so a
# stub interpreter is enough to see what the server would have been started with:
# the environment launch.sh exported, and the switches it passed on.
STUB = """#!/usr/bin/env bash
echo "STUB_ENV MK_DRAFT=${SGLANG_NPU_MK_DRAFT_DECODE} FUSE=${SGLANG_NPU_FUSE_DRAFT_DECODE} MHC_FUSE=${SGLANG_OPT_FUSE_MHC_POST_PRE:-unset}"
echo "$@"
"""


def run(*args, python=None, profile="auto", steps="7"):
    env = dict(os.environ, MODEL="/tmp/unused-checkpoint", MODEL_PROFILE=profile, STEPS=steps)
    if python is not None:
        env["PYTHON"] = python
    return subprocess.run(
        ["bash", str(LAUNCH), *args], env=env, capture_output=True, text=True
    )


def config(mode=None, **kwargs):
    args = ["--print-config"] + ([mode] if mode is not None else [])
    result = run(*args, **kwargs)
    assert result.returncode == 0, result.stderr
    return dict(part.split("=", 1) for part in result.stdout.strip().split(" "))


class LaunchModeTests(unittest.TestCase):
    def test_two_dimensions_are_independent(self):
        # (target impl, draft impl, draft fused, MK owns draft, supported)
        expected = {
            "sglang_nospec": ("sglang", "none", "0", "0"),
            "sglang_spec": ("sglang", "sglang", "0", "0"),
            "mega_nospec": ("mega", "none", "0", "0"),
            "mega_spec_sglang_draft": ("mega", "sglang", "0", "0"),
            "mega_spec_fused_draft": ("mega", "mega", "1", "1"),
            "mega_spec_no_fuse_draft": ("mega", "mega", "0", "1"),
        }
        for mode, (target, draft, fused, mk_draft) in expected.items():
            with self.subTest(mode=mode):
                cfg = config(mode)
                self.assertEqual(cfg["model_profile"], "glm53")
                self.assertEqual(config(mode, profile="glm53_flash"), dict(cfg, model_profile="glm53_flash"))
                self.assertEqual(config(mode, profile="glm53"), cfg)
                self.assertEqual(cfg["mode"], mode)
                self.assertEqual(cfg["target_impl"], target)
                self.assertEqual(cfg["draft_impl"], draft)
                self.assertEqual(cfg["draft_fused"], fused)
                self.assertEqual(cfg["mk_draft"], mk_draft)
                self.assertEqual(cfg["fuse_draft"], fused)
                self.assertEqual(cfg["supported"], "1")
                self.assertEqual(cfg["plugin"], "0" if mode.startswith("sglang") else "1")
                self.assertEqual(cfg["spec"], "0" if mode.endswith("nospec") else "1")

    def test_flash_one_step_leaves_fallback_to_the_host(self):
        cfg = config("mega_spec_fused_draft", profile="glm53_flash", steps="1")
        self.assertEqual((cfg["supported"], cfg["mk_draft"], cfg["fuse_draft"]), ("1", "1", "1"))

    def test_model_swap_and_fusion_are_not_the_same_thing(self):
        sglang_draft = config("mega_spec_sglang_draft")
        stepwise = config("mega_spec_no_fuse_draft")
        fused = config("mega_spec_fused_draft")
        self.assertEqual(sglang_draft["draft_impl"], "sglang")
        self.assertEqual(stepwise["draft_impl"], "mega")
        self.assertEqual(stepwise["draft_fused"], "0")
        self.assertEqual(fused["draft_impl"], "mega")
        self.assertEqual(fused["draft_fused"], "1")
        self.assertNotEqual(sglang_draft["mode"], stepwise["mode"])
        self.assertNotEqual(stepwise["mode"], fused["mode"])

    def test_every_mode_reaches_the_server_with_its_own_switches(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8", newline="\n")
            stub.chmod(0o755)
            for mode, mk_draft, fuse in (
                ("mega_spec_sglang_draft", "0", "0"),
                ("mega_spec_no_fuse_draft", "1", "0"),
                ("mega_spec_fused_draft", "1", "1"),
            ):
                with self.subTest(mode=mode):
                    result = run(mode, python=stub.as_posix())
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(
                        f"STUB_ENV MK_DRAFT={mk_draft} FUSE={fuse} MHC_FUSE=unset",
                        result.stdout,
                    )
                    self.assertIn("--enable-npu-megakernel", result.stdout)
                    self.assertIn("--speculative-algorithm NEXTN", result.stdout)
                    flash = run(mode, python=stub.as_posix(), profile="glm53_flash")
                    self.assertEqual(flash.returncode, 0, flash.stderr)
                    self.assertIn(
                        f"STUB_ENV MK_DRAFT={mk_draft} FUSE={fuse} MHC_FUSE=0",
                        flash.stdout,
                    )
                    self.assertIn("--page-size 512", flash.stdout)
                    self.assertIn("--tp-size 8", flash.stdout)
                    self.assertIn("--watchdog-timeout 600", flash.stdout)
                    self.assertNotIn("--watchdog-timeout", result.stdout)
                    self.assertIn("--chunked-prefill-size 8192", flash.stdout)
                    self.assertIn(
                        '--cuda-graph-config {"decode":{"backend":"full","bs":[1]}}',
                        flash.stdout,
                    )
                    self.assertIn("--page-size 128", result.stdout)
                    self.assertIn("--chunked-prefill-size 8192", result.stdout)
                    self.assertIn(
                        '--cuda-graph-config {"decode":{"backend":"full","bs":[1]}}',
                        result.stdout,
                    )

    def test_flash_rejects_incompatible_mhc_fusion(self):
        with patch.dict(os.environ, {"SGLANG_OPT_FUSE_MHC_POST_PRE": "1"}):
            result = run("--print-config", profile="glm53_flash")
            self.assertEqual(result.returncode, 2)
            self.assertIn("SGLANG_OPT_FUSE_MHC_POST_PRE=0", result.stderr)
            self.assertEqual(config(profile="glm53")["model_profile"], "glm53")

    def test_default_is_the_fused_draft_mode(self):
        default = config()
        self.assertEqual(default["mode"], "mega_spec_fused_draft")
        self.assertEqual(default["mk_draft"], "1")
        self.assertEqual(default["fuse_draft"], "1")

    def test_unknown_mode_fails_with_usage(self):
        result = run("not_a_mode")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unknown launch mode", result.stderr)
        self.assertIn("mega_spec_no_fuse_draft", result.stderr)

    def test_help_explains_both_dimensions(self):
        result = run("--help")
        self.assertEqual(result.returncode, 0)
        for mode in (
            "sglang_nospec",
            "sglang_spec",
            "mega_nospec",
            "mega_spec_sglang_draft",
            "mega_spec_fused_draft",
            "mega_spec_no_fuse_draft",
        ):
            self.assertIn(mode, result.stdout)
        self.assertIn("SGLANG_NPU_MK_DRAFT_DECODE", result.stdout)
        self.assertIn("SGLANG_NPU_FUSE_DRAFT_DECODE", result.stdout)


if __name__ == "__main__":
    unittest.main()
