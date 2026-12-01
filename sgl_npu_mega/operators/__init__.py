"""Operator packages for native CANN contracts, AscendC and Triton."""

import os
from functools import cache


@cache
def load_custom_operators() -> None:
    """Register the handwritten operators used by mixed model graphs."""
    if os.getenv("MK_TRITON_SUPPORT_ENABLE", "0") == "1":
        from . import triton  # noqa: F401
    from . import python  # noqa: F401
