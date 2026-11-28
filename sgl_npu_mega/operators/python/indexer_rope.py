"""indexer_rope — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

INDEXER_ROPE = OpType.register("INDEXER_ROPE")


@register("mk_ascendc", op_type=INDEXER_ROPE, kernel_type=KernelType.AscendC_VEC)
class IndexerRopeOp(AscendCOp):
    schema = "indexer_rope(Tensor position, Tensor query, Tensor key, Tensor compact_cos_sin_cache) -> (Tensor, Tensor)"
    kernel = "indexer_rope"

    def capture(self, position: Tensor, query: Tensor, key: Tensor, compact_cos_sin_cache: Tensor,):
        out_q = torch.empty_like(query)
        out_k = torch.empty_like(key)
        return CaptureResult(inputs=[position, query, key, compact_cos_sin_cache], outputs=[out_q, out_k])

    def eager(self, position: Tensor, query: Tensor, key: Tensor, compact_cos_sin_cache: Tensor,):
        return (
            _eager_interleave_rope(position, query, compact_cos_sin_cache),
            _eager_interleave_rope(position, key, compact_cos_sin_cache),
        )
