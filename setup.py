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


#: Payload library name written into the wheel. ``blockrt_ops.so`` is the
#: pre-2026-12 name and is still accepted when locating a build tree.
PAYLOAD_SO_NAME = "ascendc_ops.so"
LEGACY_PAYLOAD_SO_NAME = "blockrt_ops.so"
_PAYLOAD_SO_NAMES = (PAYLOAD_SO_NAME, LEGACY_PAYLOAD_SO_NAME)


def _locate_ascendc_sources(home: Path) -> tuple[Path, Path, Path | None]:
    for name in _PAYLOAD_SO_NAMES:
        if (home / name).is_file():
            return home, home / name, home / "kernels"
        if (home / "lib" / name).is_file():
            return home, home / "lib" / name, home / "examples" / "operators"
        if (home / "ascendc" / name).is_file():
            sub = home / "ascendc"
            return sub, sub / name, sub / "kernels"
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
            or any((home / name).is_file() for name in _PAYLOAD_SO_NAMES)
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
        shutil.copy2(so_src, dest / PAYLOAD_SO_NAME)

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
            json.dumps(
                {
                    "version": 1,
                    # blade resolves the library through this field, so the
                    # payload no longer depends on its legacy default name.
                    "operator_so": PAYLOAD_SO_NAME.removesuffix(".so"),
                    "kernels": manifest,
                },
                indent=2,
            )
            + "\n",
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
