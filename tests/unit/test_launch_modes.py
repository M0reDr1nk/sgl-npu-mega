import os
import subprocess
import unittest
from pathlib import Path

LAUNCH = Path(__file__).resolve().parents[2] / "scripts" / "launch.sh"


def run(*args, python=None):
    env = dict(os.environ, MODEL="/tmp/unused-checkpoint")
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
        stub = Path("/tmp/mkstub/python3")
        if not stub.is_file():
            self.skipTest("stub interpreter not present")
        for mode, mk_draft, fuse in (
            ("mega_spec_sglang_draft", "0", "0"),
            ("mega_spec_no_fuse_draft", "1", "0"),
            ("mega_spec_fused_draft", "1", "1"),
        ):
            with self.subTest(mode=mode):
                result = run(mode, python=str(stub))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"STUB_ENV MK_DRAFT={mk_draft} FUSE={fuse}", result.stdout
                )
                self.assertIn("--enable-npu-megakernel", result.stdout)
                self.assertIn("--speculative-algorithm NEXTN", result.stdout)

    def test_default_is_the_fused_draft_mode(self):
        default = config()
        legacy = config("decode_loop")
        self.assertEqual(default["mode"], "mega_spec_fused_draft")
        for field in (
            "plugin", "spec", "mk_draft", "fuse_draft",
            "target_impl", "draft_impl", "draft_fused",
        ):
            self.assertEqual(default[field], legacy[field])
        self.assertEqual(default["mk_draft"], "1")
        self.assertEqual(default["fuse_draft"], "1")

    def test_aliases_map_to_canonical_modes(self):
        aliases = {
            "mega_spec": "mega_spec_fused_draft",
            "mega_spec_fuse_draft": "mega_spec_fused_draft",
            "decode_loop": "mega_spec_fused_draft",
            "off": "sglang_spec",
            "off_target": "sglang_nospec",
            "target": "mega_nospec",
            "native": "mega_spec_sglang_draft",
        }
        for alias, canonical in aliases.items():
            with self.subTest(alias=alias):
                result = run("--print-config", alias)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"mode={canonical} ", result.stdout)
                self.assertIn("is an alias", result.stderr)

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
