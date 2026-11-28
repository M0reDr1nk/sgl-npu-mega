"""rms_norm_rope_scatter — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

RMSNORMROPESCATTER = OpType.register("RMSNORMROPESCATTER")


@register("mk_ascendc", op_type=RMSNORMROPESCATTER, kernel_type=KernelType.AscendC_VEC)
class RmsNormRopeScatterOp(AscendCOp):
    schema = "rms_norm_rope_scatter(Tensor x, Tensor gamma, Tensor sin, Tensor cos, Tensor kvkrCache, Tensor cacheIndex, float epsilon=1e-5) -> Tensor"
    kernel = "mega_rms_norm_rope_scatter"
    kernel_object = "rms_norm_rope_scatter"

    def capture(self, X: Tensor, Gamma: Tensor, Sin: Tensor, Cos: Tensor, KvKrCache: Tensor, CacheIndex: Tensor, epsilon: float = 1e-5):
        KvKrCacheOut = KvKrCache.detach().as_strided(KvKrCache.shape, KvKrCache.stride())
        return CaptureResult(inputs=[X, Gamma, Sin, Cos, KvKrCache, CacheIndex], outputs=[KvKrCacheOut], options={"attrs": {'epsilon': epsilon}})

    def eager(self, X: Tensor, Gamma: Tensor, Sin: Tensor, Cos: Tensor, KvKrCache: Tensor, CacheIndex: Tensor, epsilon: float = 1e-5):
        return blockrt_ops.rms_norm_rope_scatter(X, Gamma, Sin, Cos, KvKrCache, CacheIndex, epsilon)
