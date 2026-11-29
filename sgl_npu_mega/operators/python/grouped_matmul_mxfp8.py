"""A5 grouped MXFP8 matmul with shared ND expert weights."""

import torch

from blade.graph.constants import kernel_object_path
from blade.graph.capture import OpNode
from blade.graph.capture.kernel import KernelBundle
from blade.graph.capture.types import KernelType, OpType
from blade.graph.capture.registry import _get_capture_context


_KERNEL_NAME = "tiled_grouped_matmul_w8a8_nd"
_KERNEL_BUNDLE = KernelBundle(
    kernel_fn=kernel_object_path("grouped_matmul_w8a8"),
    kernel_name=_KERNEL_NAME,
    kernel_type=KernelType.AscendC_CUBE,
    op_type=OpType.GROUPEDMATMUL,
)


def grouped_matmul_mxfp8(x, weight, group_list, scale_a, scale_b, active_experts):
    context = _get_capture_context()
    if context is None:
        raise RuntimeError("Grouped MXFP8 requires DAG capture")
    if x.ndim != 2 or weight.ndim != 3:
        raise ValueError("Grouped MXFP8 expects X [M,K] and ND W [E,N,K]")

    m, k = x.shape
    experts, n, weight_k = weight.shape
    if (
        n % 16 or k % 64 or weight_k != k
        or x.dtype != torch.float8_e4m3fn or weight.dtype != x.dtype
        or group_list.shape != (experts,) or group_list.dtype != torch.int64
        or active_experts.shape != (experts + 1,) or active_experts.dtype != torch.int32
        or scale_a.shape != (m, k // 64, 2) or scale_b.shape != (experts, n, k // 32)
        or scale_a.dtype != torch.float8_e8m0fnu or scale_b.dtype != scale_a.dtype
        or any(t.device != x.device or not t.is_contiguous()
               for t in (x, weight, group_list, scale_a, scale_b, active_experts))
    ):
        raise ValueError("Invalid grouped MXFP8 inputs")

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    return context.record(OpNode.from_capture(
        op_name=_KERNEL_NAME,
        inputs=[x, weight, group_list, scale_a, scale_b, active_experts],
        outputs=[out],
        kernel_bundle=_KERNEL_BUNDLE,
    ))
