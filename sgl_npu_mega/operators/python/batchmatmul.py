"""``batchmatmul`` — Quantized matrix multiply (stub).

Maps to AscendC ``QuantBatchMatmulV3`` / ``QuantBatchMatmulV4``::

    V3 (FP8×FP8): x[M,K] × w[N,K] → [M,N]  (2D weight)
    V4 (FP8×FP4): x[M,K] × w[nz]   → [M,N]  (4D NZ weight)

Weight formats:
    V3: ``[N, K]`` FP8,  w_scale ``[N, ceil(K/64), 2]``
    V4 logical NZ: ``[K/32, N/16, 16, 32]`` FP4.
    V4 physical uint8 storage: ``[K/64, N/16, 16, 32]`` FP4x2 packed.
    The op receives a logical-shape override while retaining the packed tensor
    address and allocation. ``w_scale`` is ``[N, K/64, 2]``.

Under DAG capture records an ``OpNode`` carrying a kernel bundle.
Eager mode is **not** supported (stub-only until the real kernel is ready).
"""

import torch
from torch import Tensor

from blade.graph.capture import OpNode
from blade.graph.capture.kernel import KernelBundle
from blade.graph.capture.types import KernelType, OpType
from blade.graph.capture.registry import _get_capture_context

from blade.graph.constants import kernel_object_path

# ── Real kernel: reuse matmulA5_w4a8 (A8W4 MX batched matmul) ──────────────
_KERNEL_O = kernel_object_path("matmulA5_w4a8")
_KERNEL_NAME = "tiled_matmulA5_w4a8"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.BATCHMATMUL,
    kernel_type=KernelType.AscendC_MIX,
)


def _impl_batchmatmul(
    x: Tensor, w: Tensor, x_scale: Tensor, w_scale: Tensor, total_tiles: int = -1
) -> Tensor:
    """Capture-aware quantized matmul.

    Args:
        x:         FP8 activation ``[M, K]``.
        w:         Quantized weight — V3: ``[N, K]`` FP8; V4 physical
                   FP4x2 storage ``[K/64,N/16,16,32]``.
        x_scale:   E8M0 per-block activation scales.
        w_scale:   E8M0 per-block weight scales.
        total_tiles: Total tile count hint forwarded to the C++ TilingFunc via
                   ``attrs["tile_count"]``.  ``>= 1`` sends the value; ``-1``
                   (default) lets C++ compute it internally (backward compat).

    Returns:
        Output ``[M, N]`` (bfloat16).
    """
    ctx = _get_capture_context()
    if ctx is not None:
        M, K = x.shape
        input_shape_overrides = {}
        if w.ndim == 4:
            if K % 2 != 0:
                raise RuntimeError(
                    f"W4A8 requires even activation K, got K={K}"
                )

            # The Parameter is a uint8 physical-storage tensor.  Its first
            # dimension is K_blocks/2 because each byte stores two FP4 values.
            # matmulA5_w4a8's schema/tiler, like the passing standalone C++
            # test, consumes the logical NZ shape
            # [K_blocks,N_blocks,N_blk,K_blk].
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
                    f"logical_shape={tuple(logical_w_shape)}, "
                    f"activation_k={K}"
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
        opnode = OpNode.from_capture(
            op_name="matmulA5_w4a8",
            inputs=[x, w, x_scale, w_scale],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            input_shape_overrides=input_shape_overrides,
            attrs=attrs,
        )
        ctx.record(opnode)
        return out

    raise NotImplementedError(
        "batchmatmul: eager mode not available — use DAG capture."
    )
