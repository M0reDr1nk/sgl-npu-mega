"""Capture-only coarse EP communication using operator-owned SHMEM workspaces."""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelBundle, KernelType, OpType, register
from blade.graph.constants import kernel_object_path


class _MoeEPBase(AscendCOp):
    """Shared helpers for the three EP communication ops."""

    @staticmethod
    def _attrs(rank: int, rank_size: int, global_expert_num: int) -> dict:
        if not 1 <= rank_size <= 8 or not 0 <= rank < rank_size:
            raise ValueError("EP communication requires 1 <= rank_size <= 8 and a valid rank")
        if not 0 < global_expert_num <= 4096 or global_expert_num % rank_size:
            raise ValueError("global expert count must be positive and EP divisible")
        return {"rank": rank, "rank_size": rank_size,
                "global_expert_num": global_expert_num}

    @classmethod
    def _matrix_attrs(cls, matrix: Tensor, rank: int, rank_size: int) -> dict:
        if matrix.ndim != 2 or matrix.dtype != torch.int64 or matrix.shape[1] != rank_size:
            raise ValueError("EP cumsum matrix must be I64[global_experts, rank_size]")
        return cls._attrs(rank, rank_size, int(matrix.shape[0]))

    @staticmethod
    def _record(name: str, inputs: list, outputs: list, attrs: dict) -> CaptureResult:
        bundle = KernelBundle(
            kernel_fn=kernel_object_path(name), kernel_name=name,
            op_type=OpType.UNKNOWN, kernel_type=KernelType.AscendC_VEC,
        )
        return CaptureResult(
            inputs=inputs, outputs=outputs,
            options={"op_name": name, "kernel_bundle": bundle, "attrs": attrs},
        )


@register("mk_ascendc", op_type=OpType.UNKNOWN, kernel_type=KernelType.AscendC_VEC)
class MoeMetadataExchangeOp(_MoeEPBase):
    schema = "moe_metadata_exchange(Tensor local_cumsum, int rank, int rank_size) -> Tensor"
    kernel = "moe_metadata_exchange"
    kernel_object = "moe_metadata_exchange"

    def _preflight(self, local_cumsum: Tensor, rank: int, rank_size: int) -> None:
        if local_cumsum.ndim != 1 or local_cumsum.dtype != torch.int64:
            raise ValueError("metadata exchange requires global expert cumsum I64[E]")
        self._attrs(rank, rank_size, int(local_cumsum.shape[0]))

    def capture(self, local_cumsum: Tensor, rank: int, rank_size: int):
        self._preflight(local_cumsum, rank, rank_size)
        attrs = self._attrs(rank, rank_size, int(local_cumsum.shape[0]))
        matrix = local_cumsum.new_empty((local_cumsum.shape[0], rank_size))
        return self._record("moe_metadata_exchange", [local_cumsum], [matrix], attrs)

    def eager(self, local_cumsum: Tensor, rank: int, rank_size: int):
        self._preflight(local_cumsum, rank, rank_size)
        raise NotImplementedError("moe_metadata_exchange: use DAG capture; eager mode is unavailable")


@register("mk_ascendc", op_type=OpType.UNKNOWN, kernel_type=KernelType.AscendC_VEC)
class MoeDispatchOp(_MoeEPBase):
    schema = "moe_dispatch(Tensor expanded_x, Tensor expanded_scale, Tensor matrix, int rank, int rank_size) -> (Tensor, Tensor, Tensor, Tensor)"
    kernel = "moe_dispatch"
    kernel_object = "moe_dispatch"

    def _preflight(self, expanded_x: Tensor, expanded_scale: Tensor, matrix: Tensor, rank: int, rank_size: int) -> None:
        # Baseline validates the EP matrix before the activation tensor; keep
        # the same first-error ordering as well as the same valid-input path.
        self._matrix_attrs(matrix, rank, rank_size)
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

    def capture(self, expanded_x: Tensor, expanded_scale: Tensor, matrix: Tensor, rank: int, rank_size: int):
        self._preflight(expanded_x, expanded_scale, matrix, rank, rank_size)
        attrs = self._matrix_attrs(matrix, rank, rank_size)
        rows, hidden = expanded_x.shape
        local_experts = matrix.shape[0] // rank_size
        outputs = [
            expanded_x.new_empty((rows * rank_size, hidden)),
            expanded_scale.new_empty((rows * rank_size, hidden // 64, 2)),
            matrix.new_empty((local_experts,)),
            matrix.new_empty((local_experts + 1,), dtype=torch.int32),
        ]
        return self._record("moe_dispatch", [expanded_x, expanded_scale, matrix], outputs, attrs)

    def eager(self, expanded_x: Tensor, expanded_scale: Tensor, matrix: Tensor, rank: int, rank_size: int):
        self._preflight(expanded_x, expanded_scale, matrix, rank, rank_size)
        raise NotImplementedError("moe_dispatch: use DAG capture; eager mode is unavailable")


@register("mk_ascendc", op_type=OpType.UNKNOWN, kernel_type=KernelType.AscendC_VEC)
class MoeCombineOp(_MoeEPBase):
    schema = "moe_combine(Tensor local_output, Tensor matrix, int rank, int rank_size) -> Tensor"
    kernel = "moe_combine"
    kernel_object = "moe_combine"

    def _preflight(self, local_output: Tensor, matrix: Tensor, rank: int, rank_size: int) -> None:
        self._matrix_attrs(matrix, rank, rank_size)
        if (local_output.ndim != 2 or local_output.dtype != torch.bfloat16
                or local_output.shape[0] <= 0 or local_output.shape[0] % rank_size
                or local_output.shape[1] <= 0 or local_output.device != matrix.device):
            raise ValueError("Combine requires BF16[P*R,H] and cumsum on one device")

    def capture(self, local_output: Tensor, matrix: Tensor, rank: int, rank_size: int):
        self._preflight(local_output, matrix, rank, rank_size)
        attrs = self._matrix_attrs(matrix, rank, rank_size)
        returned = local_output.new_empty((local_output.shape[0] // rank_size,
                                           local_output.shape[1]))
        return self._record("moe_combine", [local_output, matrix], [returned], attrs)

    def eager(self, local_output: Tensor, matrix: Tensor, rank: int, rank_size: int):
        self._preflight(local_output, matrix, rank, rank_size)
        raise NotImplementedError("moe_combine: use DAG capture; eager mode is unavailable")
