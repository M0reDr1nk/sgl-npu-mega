#!/usr/bin/env python3
"""Package sgl-npu-mega, with an optional built AscendC payload."""

from __future__ import annotations

import json
import os
import shutil
import warnings
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

ROOT = Path(__file__).resolve().parent


def _artifact_home() -> Path:
    override = os.environ.get("MEGA_KERNEL_HOME")
    if override:
        return Path(override).expanduser().resolve()
    ascendc = ROOT / "output" / "ascendc"
    return ascendc if ascendc.is_dir() else ROOT / "output"


#: Payload library name written into the wheel.
PAYLOAD_SO_NAME = "ascendc_ops.so"


def _locate_ascendc_sources(home: Path) -> tuple[Path, Path, Path | None]:
    if (home / PAYLOAD_SO_NAME).is_file():
        return home, home / PAYLOAD_SO_NAME, home / "kernels"
    if (home / "lib" / PAYLOAD_SO_NAME).is_file():
        return home, home / "lib" / PAYLOAD_SO_NAME, home / "examples" / "operators"
    if (home / "ascendc" / PAYLOAD_SO_NAME).is_file():
        sub = home / "ascendc"
        return sub, sub / PAYLOAD_SO_NAME, sub / "kernels"
    raise FileNotFoundError(
        f"No AscendC payload under {home}. Expected output/ascendc after cmake install."
    )


def _ascendc_payload() -> tuple[Path, Path, Path | None] | None:
    home = _artifact_home()
    try:
        return _locate_ascendc_sources(home)
    except FileNotFoundError:
        incomplete = (
            os.environ.get("MEGA_KERNEL_HOME")
            or (ROOT / "output" / "ascendc").is_dir()
            or (home / PAYLOAD_SO_NAME).is_file()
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
            warnings.warn(
                "Building sgl-npu-mega without an AscendC payload (output/ascendc "
                "absent); run scripts/build.sh to bundle ascendc_ops.so.",
                UserWarning,
                stacklevel=2,
            )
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
                    # BladeRT resolves the library through this field, so the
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
    cmdclass={"build_py": BuildPyWithAscendc},
    distclass=BinaryDistribution,
    zip_safe=False,
)
