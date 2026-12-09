"""Compatibility tests for runtime path helpers."""

import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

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

    def test_explicit_payload_wins_over_packaged_wheel(self):
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            self._env(MK_OPERATOR_HOME=str(self.override)),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            self.assertEqual(paths.resolve_operator_home(), self.override.resolve())
            self.assertEqual(
                paths.ascendc_payload_so(),
                (self.override / paths.PAYLOAD_SO_NAME).resolve(),
            )
        self.assertTrue(any(issubclass(item.category, RuntimeWarning) for item in caught))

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

    def test_mega_kernel_home_is_not_a_payload_override(self):
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            self._env(MEGA_KERNEL_HOME=str(self.override)),
        ):
            self.assertEqual(paths.resolve_operator_home(), self.wheel.resolve())
            self.assertEqual(
                paths.ascendc_payload_so(),
                (self.wheel / paths.PAYLOAD_SO_NAME).resolve(),
            )

    def test_lib_layout_uses_the_selected_home(self):
        lib = self.override / "lib"
        lib.mkdir()
        (lib / paths.PAYLOAD_SO_NAME).write_bytes(b"override")
        (self.override / paths.PAYLOAD_SO_NAME).unlink()
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            self._env(MK_OPERATOR_HOME=str(self.override)),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            self.assertEqual(paths.resolve_operator_home(), self.override.resolve())
            self.assertEqual(
                paths.ascendc_payload_so(), (lib / paths.PAYLOAD_SO_NAME).resolve()
            )

    def test_legacy_payload_name_still_resolves(self):
        (self.override / paths.PAYLOAD_SO_NAME).unlink()
        (self.override / paths.LEGACY_PAYLOAD_SO_NAME).write_bytes(b"legacy")
        with (
            patch.object(paths, "packaged_ascendc_root", return_value=self.wheel),
            self._env(MK_OPERATOR_HOME=str(self.override)),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            self.assertEqual(paths.resolve_operator_home(), self.override.resolve())
            self.assertEqual(
                paths.ascendc_payload_so(),
                (self.override / paths.LEGACY_PAYLOAD_SO_NAME).resolve(),
            )

    def test_blockrt_ops_so_is_an_alias(self):
        self.assertIs(paths.blockrt_ops_so, paths.ascendc_payload_so)


if __name__ == "__main__":
    unittest.main()
