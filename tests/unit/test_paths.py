"""Compatibility tests for runtime path helpers."""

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


class PathsCompatibilityTests(unittest.TestCase):
    def test_packaged_aliases_are_available(self):
        self.assertIs(paths.packaged_native_root, paths.packaged_ascendc_root)
        result = paths.packaged_ascendc_root()
        self.assertTrue(result is None or isinstance(result, Path))

    def test_legacy_runtime_env_imports(self):
        from sgl_npu_mega import _runtime_env

        self.assertIs(_runtime_env.packaged_ascendc_root, paths.packaged_ascendc_root)
        self.assertIs(_runtime_env.packaged_native_root, paths.packaged_native_root)
        self.assertIs(_runtime_env.packaged_payload_root, paths.packaged_ascendc_root)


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

    def _env(self, **values):
        return patch.dict(os.environ, values, clear=True)

    def test_env_override_is_ignored(self):
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            self._env(MK_OPERATOR_HOME=str(self.override)),
        ):
            self.assertEqual(paths.resolve_operator_home(), self.wheel.resolve())
            self.assertEqual(
                paths.ascendc_payload_so(),
                (self.wheel / paths.PAYLOAD_SO_NAME).resolve(),
            )

    def test_packaged_wheel_is_used_without_an_override(self):
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            self._env(),
        ):
            self.assertEqual(paths.resolve_operator_home(), self.wheel.resolve())
            self.assertEqual(
                paths.ascendc_payload_so(),
                (self.wheel / paths.PAYLOAD_SO_NAME).resolve(),
            )

    def test_dev_tree_is_the_fallback(self):
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=None),
            patch.object(paths, "_PKG_ROOT", self.root / "pkg"),
            self._env(),
        ):
            self.assertEqual(
                paths.resolve_operator_home(),
                (self.root / "output" / "ascendc").resolve(),
            )

    def test_mega_kernel_home_is_not_a_payload_override(self):
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            self._env(MEGA_KERNEL_HOME=str(self.override)),
        ):
            self.assertEqual(paths.resolve_operator_home(), self.wheel.resolve())

    def test_ensure_publishes_to_blade_config(self):
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            self._env(),
        ):
            home = paths.ensure_operator_home()
            self.assertEqual(home, self.wheel.resolve())
            self.assertEqual(constants.operator_home(), self.wheel.resolve())
            self.assertNotIn("MK_OPERATOR_HOME", os.environ)

    def test_lib_layout_uses_the_selected_home(self):
        wheel_lib = self.wheel / "lib"
        wheel_lib.mkdir()
        (wheel_lib / paths.PAYLOAD_SO_NAME).write_bytes(b"wheel-lib")
        (self.wheel / paths.PAYLOAD_SO_NAME).unlink()
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            self._env(),
        ):
            self.assertEqual(paths.resolve_operator_home(), self.wheel.resolve())
            self.assertEqual(
                paths.ascendc_payload_so(),
                (wheel_lib / paths.PAYLOAD_SO_NAME).resolve(),
            )

    def test_legacy_payload_name_still_resolves(self):
        (self.wheel / paths.PAYLOAD_SO_NAME).unlink()
        (self.wheel / paths.LEGACY_PAYLOAD_SO_NAME).write_bytes(b"legacy")
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            self._env(),
        ):
            self.assertEqual(paths.resolve_operator_home(), self.wheel.resolve())
            self.assertEqual(
                paths.ascendc_payload_so(),
                (self.wheel / paths.LEGACY_PAYLOAD_SO_NAME).resolve(),
            )

    def test_blockrt_ops_so_is_an_alias(self):
        self.assertIs(paths.blockrt_ops_so, paths.ascendc_payload_so)


if __name__ == "__main__":
    unittest.main()
