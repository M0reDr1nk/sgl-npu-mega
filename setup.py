#!/usr/bin/env python3
"""Package the pure-native sgl-npu-mega plugin."""

from __future__ import annotations

import re
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent
_PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
_VERSION = re.search(r'^version\s*=\s*"([^"]+)"', _PYPROJECT, re.M).group(1)
_REQUIRES = re.search(r'dependencies\s*=\s*\[(.*?)\]', _PYPROJECT, re.S).group(1)
INSTALL_REQUIRES = [s.strip().strip('"') for s in _REQUIRES.split(",") if s.strip()]

setup(
    name="sgl-npu-mega",
    version=_VERSION,
    python_requires=">=3.10",
    install_requires=INSTALL_REQUIRES,
    packages=find_packages(include=["sgl_npu_mega", "sgl_npu_mega.*"]),
    zip_safe=False,
)
