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


def run(*args, python=None, profile="auto", steps="7", model="/tmp/unused-checkpoint", extra_env=None):
    env = dict(os.environ, MODEL=model, MODEL_PROFILE=profile, STEPS=steps)
    env.pop("SPECULATIVE_ALGORITHM", None)
    env.pop("DSPARK_BLOCK_SIZE", None)
    if extra_env:
        env.update(extra_env)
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

    def test_auto_profile_detects_dsv41_flash(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "config.json").write_text(
                '{"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "dspark_block_size": 5}',
                encoding="utf-8",
            )
            cfg = config(model=model.as_posix(), profile="auto")
        self.assertEqual(cfg["model_profile"], "dsv41_flash")
        self.assertEqual(cfg["speculative_algorithm"], "DSPARK")
        self.assertEqual(cfg["dspark_block_size"], "5")

    def test_dsv41_flash_launches_with_dspark_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8", newline="\n")
            stub.chmod(0o755)
            result = run(
                "sglang_spec",
                python=stub.as_posix(),
                profile="dsv41_flash",
                extra_env={"DSPARK_BLOCK_SIZE": "5"},
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--speculative-algorithm DSPARK", result.stdout)
        self.assertIn("--speculative-dspark-block-size 5", result.stdout)
        self.assertIn("--speculative-num-steps 1", result.stdout)
        self.assertIn("--speculative-num-draft-tokens 6", result.stdout)
        self.assertNotIn("--speculative-algorithm NEXTN", result.stdout)
        self.assertNotIn("--quantization modelslim", result.stdout)
        self.assertIn("--context-length 8192", result.stdout)
        self.assertIn("--mem-fraction-static 0.80", result.stdout)

    def test_dspark_block_size_sets_verify_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8", newline="\n")
            stub.chmod(0o755)
            result = run(
                "mega_spec_no_fuse_draft",
                python=stub.as_posix(),
                profile="dsv41_flash",
                extra_env={"DSPARK_BLOCK_SIZE": "7"},
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--enable-npu-megakernel", result.stdout)
        self.assertIn("--speculative-dspark-block-size 7", result.stdout)
        self.assertIn("--speculative-num-draft-tokens 8", result.stdout)

    def test_dsv41_gamma_comes_from_checkpoint_when_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "ckpt"
            model.mkdir()
            (model / "config.json").write_text(
                '{"architectures": ["DeepseekV41ForCausalLM"], "dspark_block_size": 4}',
                encoding="utf-8",
            )
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8", newline="\n")
            stub.chmod(0o755)
            result = run(
                "sglang_spec",
                python=stub.as_posix(),
                profile="auto",
                model=model.as_posix(),
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--speculative-dspark-block-size 4", result.stdout)
        self.assertIn("--speculative-num-draft-tokens 5", result.stdout)


if __name__ == "__main__":
    unittest.main()
