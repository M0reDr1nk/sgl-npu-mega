#!/usr/bin/env python3
"""Package sgl-npu-mega: Python + ``sgl_npu_mega/operators/runtime`` (AscendC binaries)."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

ROOT = Path(__file__).resolve().parent
_PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
_VERSION = re.search(r'^version\s*=\s*"([^"]+)"', _PYPROJECT, re.M).group(1)
_REQUIRES = re.search(
    r'dependencies\s*=\s*\[(.*?)\]', _PYPROJECT, re.S
).group(1)
INSTALL_REQUIRES = [s.strip().strip('"') for s in _REQUIRES.split(",") if s.strip()]


def _artifact_home() -> Path:
    override = os.environ.get("MK_OPERATOR_HOME") or os.environ.get("MEGA_KERNEL_HOME")
    if override:
        return Path(override).expanduser().resolve()
    ascendc = ROOT / "output" / "ascendc"
    return ascendc if ascendc.is_dir() else ROOT / "output"


def _locate_ascendc_sources(home: Path) -> tuple[Path, Path | None, Path | None]:
    """Return (dest_root, blockrt_ops_src, kernels_dir_src)."""
    if (home / "blockrt_ops.so").is_file():
        return home, home / "blockrt_ops.so", home / "kernels"
    if (home / "lib" / "blockrt_ops.so").is_file():
        legacy_kernels = home / "examples" / "operators"
        return home, home / "lib" / "blockrt_ops.so", legacy_kernels
    if (home / "ascendc" / "blockrt_ops.so").is_file():
        sub = home / "ascendc"
        return sub, sub / "blockrt_ops.so", sub / "kernels"
    raise FileNotFoundError(
        f"No ascendc payload under {home}. Expected output/ascendc/ after cmake install."
    )


def _ignore_operator_build_noise(_directory, names):
    """Ship sources. Drop bytecode and compiled objects."""
    return [
        n for n in names
        if n == "__pycache__" or n.endswith((".pyc", ".pyo", ".o", ".so", ".delete"))
    ]


class BuildPyWithAscendc(build_py):
    def run(self) -> None:
        super().run()
        source = ROOT / "sgl_npu_mega" / "operators" / "ascendc"
        if not source.is_dir():
            raise FileNotFoundError(
                f"Operator sources missing at {source}; the wheel must ship them."
            )
        dest = Path(self.build_lib) / "sgl_npu_mega" / "operators" / "ascendc"
        shutil.copytree(
            source, dest, dirs_exist_ok=True, ignore=_ignore_operator_build_noise,
        )
        home = _artifact_home()
        _, so_src, kernels_src = _locate_ascendc_sources(home)

        dest = Path(self.build_lib) / "sgl_npu_mega" / "operators" / "runtime"
        kernels_dest = dest / "kernels"
        kernels_dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(so_src, dest / "blockrt_ops.so")

        manifest: dict[str, str] = {}
        copied = 0
        if kernels_src and kernels_src.is_dir():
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
    dest_root = build_lib / "sgl_npu_mega" / "third_party"
    for name in ("catlass", "catlass_a5"):
        src = ROOT / "3rdparty" / name / "include"
        if not (src / "catlass").is_dir():
            raise FileNotFoundError(
                f"Catlass headers missing at {src}. "
                "Initialize the 3rdparty submodules before building the wheel."
            )
        dest = dest_root / name / "include"
        shutil.copytree(src, dest, dirs_exist_ok=True)


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


setup(
    name="sgl-npu-mega",
    version=_VERSION,
    python_requires=">=3.10",
    install_requires=INSTALL_REQUIRES,
    packages=find_packages(include=["sgl_npu_mega", "sgl_npu_mega.*"]),
    ext_modules=[Extension("sgl_npu_mega._wheel_stub", sources=[])],
    cmdclass={"build_py": BuildPyWithAscendc},
    distclass=BinaryDistribution,
    zip_safe=False,
)