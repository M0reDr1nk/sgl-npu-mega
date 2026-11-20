"""``rms_norm_rope_scatter`` — AscendC combine rms_norm and rope with different parts of input.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import List, Tuple

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context
from pathlib import Path

from sgl_npu_mega.operators.ascendc import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path
_KERNEL_O = kernel_object_path("rms_norm_rope_scatter")
_KERNEL_NAME = "mega_rms_norm_rope_scatter"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.RMSNORMROPESCATTER,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_rms_norm_rope_scatter(
        X: Tensor, Gamma: Tensor, Sin: Tensor, Cos: Tensor, KvKrCache: Tensor, CacheIndex: Tensor, epsilon: float = 1e-5
) -> Tensor:
    """Capture-aware AscendC combine rms_norm and rope with different parts of input.

    Returns ``out``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        KvKrCacheOut = KvKrCache.detach().as_strided(KvKrCache.shape, KvKrCache.stride())
        opnode = OpNode.from_capture(
            op_name="rms_norm_rope_scatter",
            inputs=[X, Gamma, Sin, Cos, KvKrCache, CacheIndex],
            outputs=[KvKrCacheOut],
            kernel_bundle=_kernel_bundle,
            attrs={'epsilon': epsilon,}
        )
        return ctx.record(opnode)

    return blockrt_ops.rms_norm_rope_scatter(X, Gamma, Sin, Cos, KvKrCache, CacheIndex, epsilon)
