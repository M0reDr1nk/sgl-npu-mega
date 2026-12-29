"""AscendC operators.

Python registrations live in this directory (``moe_init_routing.py``). C++
kernels, ``CMakeLists.txt`` and ``registration.cpp`` live under ``src/``.
"""

from ._payload import ASCENDC_OPS
from . import moe_init_routing as _moe_init_routing  # noqa: F401
from . import pack_scatter_dsa_c8_kv as _pack_scatter_dsa_c8_kv  # noqa: F401
from . import pack_scatter_dsa_index_k as _pack_scatter_dsa_index_k  # noqa: F401

__all__ = ["ASCENDC_OPS"]
