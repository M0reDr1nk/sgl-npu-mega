"""Custom ops backed by Triton or AscendC kernels.

* ``torch.ops.mk_triton.*`` —  Triton-backed ops (element-wise add, rmsnorm,
  silu_mul_up, matmul, fused attention).
* ``torch.ops.mk_ascendc.*`` — AscendC-backed ops (allreduce, embedding,
  attention, MoE routing, etc.).

Importing this package triggers registration for both namespaces.

Triton kernels live in :mod:`sgl_npu_mega.operators.triton`.
Python wrappers that load ``blockrt_ops.so`` and register
``torch.ops.mk_ascendc.*`` live in :mod:`sgl_npu_mega.operators.python`.
AscendC kernel sources live in ``operators/ascendc/`` and are shipped in the
platform wheel so runtime fusion can read them without a source checkout.
Prebuilt objects live under ``operators/runtime/``
(``blockrt_ops.so``, ``kernels/*.o``, ``artifacts.json``).
"""
import os

# Default serving uses AscendC. Triton ops register torch.ops.mk_triton, and
# blockrt.ops must not register that namespace a second time.
if os.getenv("MK_TRITON_SUPPORT_ENABLE", "0") == "1":
    from . import triton  #  register torch.ops.mk_triton.*
from . import python  #  register torch.ops.mk_ascendc.*
