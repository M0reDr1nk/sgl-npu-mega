"""Compatibility tests for runtime path helpers."""

import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
