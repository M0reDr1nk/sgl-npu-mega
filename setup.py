#!/usr/bin/env python3
"""Package sgl-npu-mega, with an optional built AscendC payload."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

ROOT = Path(__file__).resolve().parent
_PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
_VERSION = re.search(r'^version\s*=\s*"([^"]+)"', _PYPROJECT, re.M).group(1)
_REQUIRES = re.search(r'dependencies\s*=\s*\[(.*?)\]', _PYPROJECT, re.S).group(1)
INSTALL_REQUIRES = [s.strip().strip('"') for s in _REQUIRES.split(",") if s.strip()]


def _artifact_home() -> Path:
    override = os.environ.get("MK_OPERATOR_HOME") or os.environ.get("MEGA_KERNEL_HOME")
    if override:
        return Path(override).expanduser().resolve()
    ascendc = ROOT / "output" / "ascendc"
    return ascendc if ascendc.is_dir() else ROOT / "output"


def _locate_ascendc_sources(home: Path) -> tuple[Path, Path, Path | None]:
    if (home / "blockrt_ops.so").is_file():
        return home, home / "blockrt_ops.so", home / "kernels"
    if (home / "lib" / "blockrt_ops.so").is_file():
        return home, home / "lib" / "blockrt_ops.so", home / "examples" / "operators"
    if (home / "ascendc" / "blockrt_ops.so").is_file():
        sub = home / "ascendc"
        return sub, sub / "blockrt_ops.so", sub / "kernels"
    raise FileNotFoundError(
        f"No AscendC payload under {home}. Expected output/ascendc after cmake install."
    )


def _ascendc_payload() -> tuple[Path, Path, Path | None] | None:
    home = _artifact_home()
    try:
        return _locate_ascendc_sources(home)
    except FileNotFoundError:
        incomplete = (
            os.environ.get("MK_OPERATOR_HOME")
            or os.environ.get("MEGA_KERNEL_HOME")
            or (ROOT / "output" / "ascendc").is_dir()
            or (home / "blockrt_ops.so").is_file()
            or (home / "kernels").is_dir()
            or (home / "lib").is_dir()
        )
        if incomplete:
            raise
        return None


class BuildPyWithAscendc(build_py):
    """Copy the prebuilt AscendC runtime and kernel objects into the wheel."""

    def run(self) -> None:
        # Rebuild the staging tree so removed operators stay out of the wheel.
        package = Path(self.build_lib) / "sgl_npu_mega"
        source_package = ROOT / "sgl_npu_mega"
        if package.resolve() == source_package:
            raise ValueError("The wheel staging directory overlaps the package source")
        if package.exists():
            shutil.rmtree(package)
        super().run()
        payload = _ascendc_payload()
        if payload is None:
            return
        _, so_src, kernels_src = payload
        dest = Path(self.build_lib) / "sgl_npu_mega" / "operators" / "runtime"
        kernels_dest = dest / "kernels"
        kernels_dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(so_src, dest / "blockrt_ops.so")

        manifest: dict[str, str] = {}
        if kernels_src and kernels_src.is_dir():
            flat = sorted(kernels_src.glob("*.o"))
            if flat:
                for obj in flat:
                    shutil.copy2(obj, kernels_dest / obj.name)
                    manifest[obj.stem] = f"kernels/{obj.name}"
            else:
                for op_dir in sorted(kernels_src.iterdir()):
                    if not op_dir.is_dir():
                        continue
                    for obj in sorted(op_dir.glob("*.o")):
                        shutil.copy2(obj, kernels_dest / obj.name)
                        manifest[obj.stem] = f"kernels/{obj.name}"
        if not manifest:
            raise FileNotFoundError(f"No kernel .o files next to {kernels_src}")

        (dest / "artifacts.json").write_text(
            json.dumps({"version": 1, "kernels": manifest}, indent=2) + "\n",
            encoding="utf-8",
        )


class BinaryDistribution(Distribution):
    """Mark the wheel as platform-specific when an AscendC payload is bundled."""

    def has_ext_modules(self) -> bool:
        """Report the wheel as non-pure when an AscendC payload is bundled."""
        return _ascendc_payload() is not None


setup(
    name="sgl-npu-mega",
    version=_VERSION,
    python_requires=">=3.10",
    install_requires=INSTALL_REQUIRES,
    packages=find_packages(include=["sgl_npu_mega", "sgl_npu_mega.*"]),
    cmdclass={"build_py": BuildPyWithAscendc},
    distclass=BinaryDistribution,
    zip_safe=False,
)
