import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

LAUNCH = Path(__file__).resolve().parents[2] / "scripts" / "launch.sh"

# launch.sh ends with `exec "${PYTHON:-python3}" -m sglang.launch_server ...`, so a
# stub interpreter is enough to see what the server would have been started with:
# the environment launch.sh exported, and the switches it passed on.
STUB = """#!/usr/bin/env bash
echo "STUB_ENV MK_DRAFT=${SGLANG_NPU_MK_DRAFT_DECODE} FUSE=${SGLANG_NPU_FUSE_DRAFT_DECODE}"
echo "POOL=${SGLANG_NPU_MK_EXPERT_POOL:-0}"
echo "$@"
"""


def run(*args, python=None):
    env = dict(os.environ, MODEL="/tmp/unused-checkpoint")
    env.setdefault("STEPS", "7")
    if python is not None:
        env["PYTHON"] = python
    return subprocess.run(
        ["bash", str(LAUNCH), *args], env=env, capture_output=True, text=True
    )


def config(mode=None):
    args = ["--print-config"] + ([mode] if mode is not None else [])
    result = run(*args)
    assert result.returncode == 0, result.stderr
    return dict(part.split("=", 1) for part in result.stdout.strip().split(" "))


class LaunchModeTests(unittest.TestCase):
    @patch.dict(os.environ, STEPS="5", SGLANG_NPU_MK_EXPERT_POOL="1")
    def test_expert_pool_is_consumed_by_launcher(self):
        flag = "--speculative-expert-pool-config"
        cfg = '{"protected_positions": 3, "suffix_experts": 0}'
        self.assertEqual(config()["expert_pool"], "P2E2")
        preview = run("--print-config", f"{flag}={cfg}")
        self.assertIn("expert_pool=P3E0", preview.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8")
            stub.chmod(0o755)
            result = run("mega_spec_fused_draft", "--enable-metrics", flag, cfg,
                         "--port", "12345", python=str(stub))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("POOL=P3E0", result.stdout)
        self.assertNotIn(flag, result.stdout)
        self.assertIn("--enable-metrics --port 12345", result.stdout)

    @patch.dict(os.environ, STEPS="5")
    def test_expert_pool_checks_effective_verify_width(self):
        flag = "--speculative-expert-pool-config"
        cfg = '{"protected_positions":6,"suffix_experts":8}'
        self.assertIn("expert_pool=P6E8", run("--print-config", flag, cfg).stdout)
        for args in (("sglang_spec",), ("mega_nospec",), ("--speculative-num-steps=4",),
                     ("--speculative-num-draft-tokens", "5"), (flag, cfg)):
            with self.subTest(args=args):
                self.assertNotEqual(run("--print-config", *args, flag, cfg).returncode, 0)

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
                self.assertEqual(cfg["mode"], mode)
                self.assertEqual(cfg["target_impl"], target)
                self.assertEqual(cfg["draft_impl"], draft)
                self.assertEqual(cfg["draft_fused"], fused)
                self.assertEqual(cfg["mk_draft"], mk_draft)
                self.assertEqual(cfg["fuse_draft"], fused)
                self.assertEqual(cfg["supported"], "1")
                self.assertEqual(cfg["plugin"], "0" if mode.startswith("sglang") else "1")
                self.assertEqual(cfg["spec"], "0" if mode.endswith("nospec") else "1")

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
                        f"STUB_ENV MK_DRAFT={mk_draft} FUSE={fuse}",
                        result.stdout,
                    )
                    self.assertIn("--enable-npu-megakernel", result.stdout)
                    self.assertNotIn("--disable-overlap-schedule", result.stdout)
                    self.assertIn("--speculative-algorithm NEXTN", result.stdout)
                    self.assertIn("--page-size 128", result.stdout)
                    self.assertIn("--chunked-prefill-size 8192", result.stdout)
                    self.assertIn(
                        '--cuda-graph-config {"decode":{"backend":"full","bs":[1]}}',
                        result.stdout,
                    )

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
