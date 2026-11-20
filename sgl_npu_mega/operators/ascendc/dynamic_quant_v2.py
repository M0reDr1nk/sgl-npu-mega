"""``dynamic_quant_v2`` — AscendC dynamic quantization v2 (FP8).

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import Tuple

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context

from sgl_npu_mega.operators.ascendc import blockrt_ops

from blockrt.constants import kernel_object_path

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
_KERNEL_O = kernel_object_path("dynamic_quant_v2")
_KERNEL_NAME = "tiled_dynamic_quant_v2_mk"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.DYNAMIC_QUANT_V2,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_dynamic_quant_v2(x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Capture-aware AscendC dynamic_quant_v2.

    Quantizes BF16/FP32 input to FP8_E4M3 with per-row scales and offsets.

    Args:
        x: Input tensor, shape ``(..., D)``, inner-most dim D.

    Returns:
        ``(y, scale, offset)``:
        - y: Quantized output, dtype FP8_E4M3, shape same as ``x``.
        - scale: Per-row scale, dtype float32, shape ``(...,)``.
        - offset: Per-row offset, dtype float32, shape ``(...,)``.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        *batch_dims, D = x.shape
        y = torch.empty(*batch_dims, D, dtype=torch.float8_e4m3fn, device=x.device)
        scale = torch.empty(*batch_dims, dtype=torch.float32, device=x.device)
        offset = torch.empty(*batch_dims, dtype=torch.float32, device=x.device)
        opnode = OpNode.from_capture(
            op_name="dynamic_quant_v2",
            inputs=[x],
            outputs=[y, scale, offset],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.dynamic_quant_v2(x)
