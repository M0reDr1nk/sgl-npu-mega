"""``dynamic_mx_quant`` — AscendC dynamic MX (microscaling) quantisation.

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
_KERNEL_O = kernel_object_path("dynamic_mx_quant")
_KERNEL_NAME = "tiled_dynamic_mx_quant_mk"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.DYNAMICMXQUANT,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_dynamic_mx_quant(x: Tensor) -> Tuple[Tensor, Tensor]:
    """Capture-aware AscendC dynamic_mx_quant.

    Quantises BF16/FP32 input to FP8_E4M3 with MX-block (32-element) scales.

    Args:
        x: Input tensor, shape ``(..., D)``.

    Returns:
        ``(y, scale)``:
        - y: Quantised output, dtype FP8_E4M3, shape same as ``x``.
        - scale: MX-block scales, dtype FP8_E8M0.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        *batch_dims, D = x.shape
        y = torch.empty(*batch_dims, D, dtype=torch.float8_e4m3fn, device=x.device)
        blocks_per_row = (D + 31) // 32
        scale_dim = (blocks_per_row + 1) // 2
        scale = torch.empty(
            *batch_dims, scale_dim, 2,
            dtype=torch.float8_e8m0fnu, device=x.device,
        )
        opnode = OpNode.from_capture(
            op_name="dynamic_mx_quant",
            inputs=[x],
            outputs=[y, scale],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.dynamic_mx_quant(x)
