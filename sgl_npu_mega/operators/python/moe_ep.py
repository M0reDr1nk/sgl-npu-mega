"""Capture-only coarse EP communication using operator-owned SHMEM workspaces."""

import torch

from blade.graph.constants import kernel_object_path
from blade.graph.capture import OpNode
from blade.graph.capture.kernel import KernelBundle
from blade.graph.capture.types import KernelType, OpType
from blade.graph.capture.registry import _get_capture_context


def _attrs(rank, rank_size, global_expert_num):
    if not 1 <= rank_size <= 8 or not 0 <= rank < rank_size:
        raise ValueError("EP communication requires 1 <= rank_size <= 8 and a valid rank")
    if not 0 < global_expert_num <= 4096 or global_expert_num % rank_size:
        raise ValueError("global expert count must be positive and EP divisible")
    return {"rank": rank, "rank_size": rank_size,
            "global_expert_num": global_expert_num}


def _record(name, inputs, outputs, attrs):
    ctx = _get_capture_context()
    if ctx is None:
        raise NotImplementedError(f"{name}: use DAG capture; eager mode is unavailable")
    bundle = KernelBundle(
        kernel_fn=kernel_object_path(name), kernel_name=name,
        op_type=OpType.UNKNOWN, kernel_type=KernelType.AscendC_VEC,
    )
    return ctx.record(OpNode.from_capture(
        op_name=name, inputs=inputs, outputs=outputs,
        kernel_bundle=bundle, attrs=attrs,
    ))


def _matrix_attrs(matrix, rank, rank_size):
    if matrix.ndim != 2 or matrix.dtype != torch.int64 or matrix.shape[1] != rank_size:
        raise ValueError("EP cumsum matrix must be I64[global_experts, rank_size]")
    return _attrs(rank, rank_size, int(matrix.shape[0]))


def _impl_moe_metadata_exchange(local_cumsum, rank, rank_size):
    if local_cumsum.ndim != 1 or local_cumsum.dtype != torch.int64:
        raise ValueError("metadata exchange requires global expert cumsum I64[E]")
    attrs = _attrs(rank, rank_size, int(local_cumsum.shape[0]))
    matrix = local_cumsum.new_empty((local_cumsum.shape[0], rank_size))
    return _record("moe_metadata_exchange", [local_cumsum], [matrix], attrs)


def _impl_moe_dispatch(expanded_x, expanded_scale, matrix, rank, rank_size):
    attrs = _matrix_attrs(matrix, rank, rank_size)
    if (expanded_x.ndim != 2 or expanded_x.shape[0] <= 0
            or expanded_x.shape[1] <= 0 or expanded_x.shape[1] % 64):
        raise ValueError("Dispatch requires positive rows and H divisible by 64")
    rows, hidden = expanded_x.shape
    if (expanded_x.dtype != torch.float8_e4m3fn
            or expanded_scale.dtype != torch.float8_e8m0fnu
            or tuple(expanded_scale.shape) != (rows, hidden // 64, 2)
            or expanded_x.device != expanded_scale.device
            or expanded_x.device != matrix.device):
        raise ValueError("Dispatch requires FP8 X[R,H], E8M0 scale[R,H/64,2] on one device")
    local_experts = matrix.shape[0] // rank_size
    outputs = [
        expanded_x.new_empty((rows * rank_size, hidden)),
        expanded_scale.new_empty((rows * rank_size, hidden // 64, 2)),
        matrix.new_empty((local_experts,)),
        matrix.new_empty((local_experts + 1,), dtype=torch.int32),
    ]
    return _record("moe_dispatch", [expanded_x, expanded_scale, matrix], outputs, attrs)


def _impl_moe_combine(local_output, matrix, rank, rank_size):
    attrs = _matrix_attrs(matrix, rank, rank_size)
    if (local_output.ndim != 2 or local_output.dtype != torch.bfloat16
            or local_output.shape[0] <= 0 or local_output.shape[0] % rank_size
            or local_output.shape[1] <= 0 or local_output.device != matrix.device):
        raise ValueError("Combine requires BF16[P*R,H] and cumsum on one device")
    returned = local_output.new_empty((local_output.shape[0] // rank_size,
                                       local_output.shape[1]))
    return _record("moe_combine", [local_output, matrix], [returned], attrs)
