import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from sgl_npu_mega.paths import ensure_operator_home, ensure_operator_sources, resolve_operator_home


class OperatorHomeOverrideTests(unittest.TestCase):
    def _so(self, directory: Path, *, nested_lib: bool = False) -> None:
        if nested_lib:
            lib = directory / "lib"
            lib.mkdir(parents=True)
            (lib / "blockrt_ops.so").write_bytes(b"")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "blockrt_ops.so").write_bytes(b"")

    def test_native_wheel_metadata_ignores_framework_build_home(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = Path(__file__).resolve().parents[2]
            for name in ("setup.py", "pyproject.toml"):
                shutil.copy2(source / name, root / name)
            framework = root / "framework-output"
            framework.mkdir()
            env = dict(os.environ, MEGA_KERNEL_HOME=str(framework), MK_OPERATOR_HOME="")
            result = subprocess.run(
                [sys.executable, "setup.py", "--name"], cwd=root, env=env,
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("sgl-npu-mega", result.stdout)
            self.assertEqual(list(framework.iterdir()), [])

    def test_warns_when_env_hides_the_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wheel = root / "wheel"
            other = root / "other"
            self._so(wheel)
            self._so(other)
            env = {
                "MK_OPERATOR_HOME": str(other),
                "MEGA_KERNEL_HOME": "",
            }
            with patch.dict(os.environ, env, clear=False), patch(
                "sgl_npu_mega.paths.packaged_ascendc_root", return_value=wheel
            ):
                with self.assertWarns(RuntimeWarning) as caught:
                    home = resolve_operator_home()
            self.assertEqual(home, other.resolve())
            text = str(caught.warning)
            self.assertIn("MK_OPERATOR_HOME", text)
            self.assertIn(str(wheel.resolve()), text)

    def test_warns_for_deprecated_home_when_operator_home_is_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wheel = root / "wheel"
            other = root / "legacy"
            self._so(wheel)
            self._so(other, nested_lib=True)
            env = {
                "MK_OPERATOR_HOME": "",
                "MEGA_KERNEL_HOME": str(other),
            }
            with patch.dict(os.environ, env, clear=False), patch(
                "sgl_npu_mega.paths.packaged_ascendc_root", return_value=wheel
            ):
                with self.assertWarns(RuntimeWarning) as caught:
                    home = resolve_operator_home()
            self.assertEqual(home, other.resolve())
            self.assertIn("MEGA_KERNEL_HOME", str(caught.warning))

    def test_same_directory_is_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "wheel"
            self._so(wheel)
            env = {
                "MK_OPERATOR_HOME": str(wheel),
                "MEGA_KERNEL_HOME": "",
            }
            with patch.dict(os.environ, env, clear=False), patch(
                "sgl_npu_mega.paths.packaged_ascendc_root", return_value=wheel
            ):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    home = resolve_operator_home()
            self.assertEqual(home, wheel.resolve())
            self.assertEqual(caught, [])

    def test_dev_tree_without_packaged_payload_is_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "output"
            self._so(other)
            env = {
                "MK_OPERATOR_HOME": str(other),
                "MEGA_KERNEL_HOME": "",
            }
            with patch.dict(os.environ, env, clear=False), patch(
                "sgl_npu_mega.paths.packaged_ascendc_root", return_value=None
            ):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    home = resolve_operator_home()
            self.assertEqual(home, other.resolve())
            self.assertEqual(caught, [])

    def test_ensure_operator_home_does_not_change_ld_library_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "output"
            self._so(other)
            env = {
                "MK_OPERATOR_HOME": str(other),
                "MEGA_KERNEL_HOME": "",
                "LD_LIBRARY_PATH": "/cann/lib64",
            }
            with patch.dict(os.environ, env, clear=False), patch(
                "sgl_npu_mega.paths.packaged_ascendc_root", return_value=None
            ):
                home = ensure_operator_home()
                self.assertEqual(home, other.resolve())
                self.assertEqual(os.environ["MK_OPERATOR_HOME"], str(other.resolve()))
                self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/cann/lib64")

    def test_source_dir_override_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packaged = root / "operators" / "ascendc"
            packaged.mkdir(parents=True)
            other = root / "elsewhere"
            other.mkdir()
            env = {"MK_OPERATOR_SOURCE_DIR": str(other), "MK_CATLASS_ROOT": ""}
            with patch.dict(os.environ, env, clear=False), patch(
                "sgl_npu_mega.paths._PKG_ROOT", root
            ):
                with self.assertWarns(RuntimeWarning) as caught:
                    ensure_operator_sources()
            self.assertIn("MK_OPERATOR_SOURCE_DIR", str(caught.warning))
            self.assertIn(str(packaged.resolve()), str(caught.warning))

    def test_catlass_root_override_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "third_party" / "catlass_a5" / "include").mkdir(parents=True)
            other = root / "other-catlass"
            other.mkdir()
            env = {"MK_CATLASS_ROOT": str(other), "MK_OPERATOR_SOURCE_DIR": ""}
            with patch.dict(os.environ, env, clear=False), patch(
                "sgl_npu_mega.paths._PKG_ROOT", root
            ):
                with self.assertWarns(RuntimeWarning) as caught:
                    ensure_operator_sources()
            self.assertIn("MK_CATLASS_ROOT", str(caught.warning))


if __name__ == "__main__":
    unittest.main()
