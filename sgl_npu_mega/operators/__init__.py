"""Custom ops backed by Triton or AscendC kernels.

* ``torch.ops.mk_triton.*`` —  Triton-backed ops (element-wise add, rmsnorm,
  silu_mul_up, matmul, fused attention).
* ``torch.ops.mk_ascendc.*`` — AscendC-backed ops (allreduce, embedding,
  attention, MoE routing, etc.).

Importing this package triggers registration for both namespaces.

Triton op files live in :mod:`sgl_npu_mega.operators.triton`.
AscendC op files (plus the C++ ``blockrt_ops.so`` loading) live in
:mod:`sgl_npu_mega.operators.ascendc`.
"""
from . import triton  #  register torch.ops.mk_triton.*
from . import ascendc  #  register torch.ops.mk_ascendc.*
