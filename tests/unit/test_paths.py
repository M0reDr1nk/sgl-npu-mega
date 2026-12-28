"""Runtime operator payload path resolution tests."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert: {exc}") from exc

from bladert.graph import constants
from sgl_npu_mega import paths


class PathsOperatorHomeTests(unittest.TestCase):
    def setUp(self):
        constants.set_operator_home(None)
        self.addCleanup(constants.set_operator_home, None)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.wheel = self.root / "wheel"
        self.override = self.root / "override"
        self.wheel.mkdir()
        self.override.mkdir()
        (self.wheel / paths.PAYLOAD_SO_NAME).write_bytes(b"wheel")
        (self.override / paths.PAYLOAD_SO_NAME).write_bytes(b"override")

    def test_wheel_resolution_and_env_override_ignored(self):
        for env in ({}, {"MK_OPERATOR_HOME": str(self.override)}):
            with (
                self.subTest(env=env),
                patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
                patch.dict(os.environ, env, clear=True),
            ):
                self.assertEqual(paths.resolve_operator_home(), self.wheel.resolve())
                self.assertEqual(
                    paths.ascendc_payload_so(),
                    (self.wheel / paths.PAYLOAD_SO_NAME).resolve(),
                )

    def test_dev_tree_fallback_and_ensure_publishes_to_blade(self):
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=None),
            patch.object(paths, "_PKG_ROOT", self.root / "pkg"),
            patch.dict(os.environ, {}, clear=True),
        ):
            self.assertEqual(
                paths.resolve_operator_home(),
                (self.root / "output" / "ascendc").resolve(),
            )
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            patch.dict(os.environ, {}, clear=True),
        ):
            home = paths.ensure_operator_home()
            self.assertEqual(home, self.wheel.resolve())
            self.assertEqual(constants.operator_home(), self.wheel.resolve())
            self.assertNotIn("MK_OPERATOR_HOME", os.environ)

    def test_lib_layout_uses_selected_home(self):
        wheel_lib = self.wheel / "lib"
        wheel_lib.mkdir()
        (wheel_lib / paths.PAYLOAD_SO_NAME).write_bytes(b"wheel-lib")
        (self.wheel / paths.PAYLOAD_SO_NAME).unlink()
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            patch.dict(os.environ, {}, clear=True),
        ):
            self.assertEqual(paths.resolve_operator_home(), self.wheel.resolve())
            self.assertEqual(
                paths.ascendc_payload_so(),
                (wheel_lib / paths.PAYLOAD_SO_NAME).resolve(),
            )


if __name__ == "__main__":
    unittest.main()
