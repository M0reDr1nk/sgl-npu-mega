"""AscendC operators.

Python registrations live in this directory (``moe_init_routing.py``). C++
kernels, ``CMakeLists.txt`` and ``registration.cpp`` live under ``src/``.
"""

from ._payload import ASCENDC_OPS
from . import moe_init_routing as _moe_init_routing  # noqa: F401

__all__ = ["ASCENDC_OPS"]
