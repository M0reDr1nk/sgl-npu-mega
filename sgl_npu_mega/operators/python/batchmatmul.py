"""``batchmatmul`` — Quantized matrix multiply (capture-only stub).

V3 (FP8×FP8): x[M,K] × w[N,K] → [M,N] (2D weight).
V4 (FP8×FP4): logical NZ weight, physical FP4x2-packed uint8 storage.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

BATCHMATMUL = OpType.register("BATCHMATMUL")


@register("mk_ascendc", op_type=BATCHMATMUL, kernel_type=KernelType.AscendC_MIX)
class BatchmatmulOp(AscendCOp):
    schema = "batchmatmul(Tensor x, Tensor w, Tensor x_scale, Tensor w_scale, int total_tiles=-1) -> Tensor"
    kernel = "tiled_matmulA5_w4a8"
    kernel_object = "matmulA5_w4a8"

    def capture(
        self,
        x: Tensor,
        w: Tensor,
        x_scale: Tensor,
        w_scale: Tensor,
        total_tiles: int = -1,
    ):
        M, K = x.shape
        input_shape_overrides = {}
        if w.ndim == 4:
            if K % 2 != 0:
                raise RuntimeError(f"W4A8 requires even activation K, got K={K}")
            # Restore the logical NZ shape while retaining the packed tensor's
            # address and allocation (two FP4 values per byte).
            logical_w_shape = [
                int(w.shape[0]) * 2,
                int(w.shape[1]),
                int(w.shape[2]),
                int(w.shape[3]),
            ]
            N = logical_w_shape[1] * logical_w_shape[2]
            logical_k = logical_w_shape[0] * logical_w_shape[3]
            if logical_k != K:
                raise RuntimeError(
                    "W4A8 logical weight K does not match activation K: "
                    f"physical_shape={tuple(w.shape)}, "
                    f"logical_shape={tuple(logical_w_shape)}, activation_k={K}"
                )
            packed_bytes = w.numel() * w.element_size()
            expected_packed_bytes = (K // 2) * N
            if packed_bytes != expected_packed_bytes:
                raise RuntimeError(
                    "W4A8 physical storage size mismatch: "
                    f"physical_shape={tuple(w.shape)}, bytes={packed_bytes}, "
                    f"expected_bytes={expected_packed_bytes}, K={K}, N={N}"
                )
            input_shape_overrides[1] = logical_w_shape
        else:
            N = w.shape[0]
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        attrs = {"tile_count": total_tiles} if total_tiles >= 0 else {}
        return CaptureResult(
            inputs=[x, w, x_scale, w_scale],
            outputs=[out],
            options={
                "op_name": "matmulA5_w4a8",
                "input_shape_overrides": input_shape_overrides,
                "attrs": attrs,
            },
        )

    def eager(self, x, w, x_scale, w_scale, total_tiles: int = -1):
        raise NotImplementedError("batchmatmul: eager mode not available — use DAG capture.")
