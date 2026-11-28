"""``matmul_f32_bf16`` — A5 AscendC MoE-router matmul (capture-only).

BF16 A [M,K] × BF16 B [N,K] (column-major) → FP32 C [M,N].
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

MATMULF32BF16 = OpType.register("MATMULF32BF16")


@register("mk_ascendc", op_type=MATMULF32BF16, kernel_type=KernelType.AscendC_CUBE)
class MatmulF32Bf16Op(AscendCOp):
    schema = "matmul_f32_bf16(Tensor a, Tensor b, int total_tiles=-1) -> Tensor"
    kernel = "tiled_matmulA5_f32_bf16"
    kernel_object = "matmulA5"

    def _preflight(self, a: Tensor, b: Tensor) -> None:
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(
                "matmul_f32_bf16 requires A and B to be 2D, "
                f"got {a.shape=} {b.shape=}"
            )
        if a.device != b.device:
            raise RuntimeError(
                "matmul_f32_bf16 requires A and B on the same device, "
                f"got {a.device} and {b.device}"
            )

    def capture(self, a: Tensor, b: Tensor, total_tiles: int = -1):
        self._preflight(a, b)
        out = torch.empty((a.shape[0], b.shape[0]), dtype=torch.float32, device=a.device)
        attrs = {"tile_count": total_tiles} if total_tiles >= 0 else {}
        return CaptureResult(
            inputs=[a, b],
            outputs=[out],
            options={"op_name": "matmulA5_f32_bf16", "attrs": attrs},
        )

    def eager(self, a: Tensor, b: Tensor, total_tiles: int = -1):
        self._preflight(a, b)
        raise RuntimeError(
            "matmul_f32_bf16 is only supported under DAGCapture; "
            "the legacy AscendC eager launcher does not expose the A5 router kernel ABI"
        )
