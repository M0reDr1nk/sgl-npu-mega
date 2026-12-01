#!/usr/bin/env python3
"""Package the plugin, including a built AscendC payload when present."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
_PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
_VERSION = re.search(r'^version\s*=\s*"([^"]+)"', _PYPROJECT, re.M).group(1)
_REQUIRES = re.search(
    r'dependencies\s*=\s*\[(.*?)\]', _PYPROJECT, re.S
).group(1)
INSTALL_REQUIRES = [s.strip().strip('"') for s in _REQUIRES.split(",") if s.strip()]


def _locate_ascendc_sources(home: Path) -> tuple[Path, Path] | None:
    if (home / "blockrt_ops.so").is_file():
        return home / "blockrt_ops.so", home / "kernels"
    if (home / "lib" / "blockrt_ops.so").is_file():
        return home / "lib" / "blockrt_ops.so", home / "examples" / "operators"
    return None


def _ascendc_payload() -> tuple[Path, Path] | None:
    # The framework build directory is not the plugin's optional AscendC payload.
    # 框架构建目录与插件可选手写算子载荷分开，Native wheel 不要求手写算子。
    override = os.environ.get("MK_OPERATOR_HOME")
    if override:
        home = Path(override).expanduser().resolve()
        payload = _locate_ascendc_sources(home) or _locate_ascendc_sources(home / "ascendc")
        if payload is None:
            raise FileNotFoundError(f"No AscendC payload under {home}")
        return payload
    return _locate_ascendc_sources(ROOT / "output" / "ascendc") or _locate_ascendc_sources(ROOT / "output")


_ASCENDC = _ascendc_payload()


def _ignore_operator_build_noise(_directory, names):
    """Ship sources. Drop bytecode and compiled objects."""
    return [
        n for n in names
        if n == "__pycache__" or n.endswith((".pyc", ".pyo", ".o", ".so", ".delete"))
    ]


class BuildPy(build_py):
    def run(self) -> None:
        # Rebuild the package staging tree so removed operators stay out of the wheel.
        package = Path(self.build_lib) / "sgl_npu_mega"
        source_package = ROOT / "sgl_npu_mega"
        if package.resolve() == source_package:
            raise ValueError("The wheel staging directory overlaps the package source")
        if package.exists():
            shutil.rmtree(package)
        super().run()
        if _ASCENDC is None:
            return
        source = source_package / "operators" / "ascendc"
        if not source.is_dir():
            raise FileNotFoundError(
                f"Operator sources missing at {source}; the wheel must ship them."
            )
        dest = Path(self.build_lib) / "sgl_npu_mega" / "operators" / "ascendc"
        shutil.copytree(
            source, dest, dirs_exist_ok=True, ignore=_ignore_operator_build_noise,
        )
        so_src, kernels_src = _ASCENDC

        dest = Path(self.build_lib) / "sgl_npu_mega" / "operators" / "runtime"
        kernels_dest = dest / "kernels"
        kernels_dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(so_src, dest / "blockrt_ops.so")

        manifest: dict[str, str] = {}
        copied = 0
        if kernels_src.is_dir():
            flat = sorted(kernels_src.glob("*.o"))
            if flat:
                for obj in flat:
                    shutil.copy2(obj, kernels_dest / obj.name)
                    manifest[obj.stem] = f"kernels/{obj.name}"
                    copied += 1
            else:
                for op_dir in sorted(kernels_src.iterdir()):
                    if not op_dir.is_dir():
                        continue
                    for obj in sorted(op_dir.glob("*.o")):
                        shutil.copy2(obj, kernels_dest / obj.name)
                        manifest[obj.stem] = f"kernels/{obj.name}"
                        copied += 1
        if copied == 0:
            raise FileNotFoundError(f"No kernel .o files next to {kernels_src}")

        (dest / "artifacts.json").write_text(
            json.dumps({"version": 1, "kernels": manifest}, indent=2) + "\n",
            encoding="utf-8",
        )
        _copy_catlass_includes(Path(self.build_lib))


def _copy_catlass_includes(build_lib: Path) -> None:
    """Ship Catlass headers so dynamic fusion does not use the build machine path."""
    src = ROOT / "3rdparty" / "catlass_a5" / "include"
    if not (src / "catlass").is_dir():
        raise FileNotFoundError(
            f"Catlass headers missing at {src}. Initialize 3rdparty/catlass_a5."
        )
    dest = build_lib / "sgl_npu_mega" / "third_party" / "catlass_a5" / "include"
    shutil.copytree(src, dest, dirs_exist_ok=True)


setup(
    name="sgl-npu-mega",
    version=_VERSION,
    python_requires=">=3.10",
    install_requires=INSTALL_REQUIRES,
    packages=find_packages(include=["sgl_npu_mega", "sgl_npu_mega.*"]),
    ext_modules=[Extension("sgl_npu_mega._wheel_stub", sources=[])] if _ASCENDC else [],
    cmdclass={"build_py": BuildPy},
    zip_safe=False,
)