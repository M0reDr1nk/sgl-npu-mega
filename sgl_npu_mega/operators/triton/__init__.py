"""Triton-backed ops registered under the ``torch.ops.mk_triton`` namespace.

Each op lives in its own file.  Importing this package defines the op
signatures and registers their ``PrivateUse1`` (NPU) implementations.
"""

from torch.library import Library

# ── Define op signatures ────────────────────────────────────────────────────

triton_lib = Library("mk_triton", "DEF")
triton_lib.define(
    "qk_norm_rope_update_kvcache("
    "Tensor qkv, Tensor key_cache, Tensor value_cache, "
    "Tensor block_tables, Tensor kv_lens, "
    "Tensor q_norm_weight, Tensor k_norm_weight, "
    "Tensor cos, Tensor sin, "
    "float q_norm_eps=0.000001, float k_norm_eps=0.000001"
    ") -> Tensor"
)
triton_lib.define(
    "paged_gqa("
    "Tensor q, Tensor key_cache, Tensor value_cache, "
    "Tensor block_tables, Tensor kv_lens, "
    "float sm_scale, float soft_cap=0.0"
    ") -> Tensor"
)
triton_lib.define("add(Tensor x, Tensor y) -> Tensor")
triton_lib.define("rms_norm(Tensor x, Tensor weight, float eps) -> Tensor")
triton_lib.define("silu_mul_up(Tensor gate, Tensor up) -> Tensor")
triton_lib.define("matmul(Tensor x, Tensor weight,  Tensor? out=None) -> Tensor")
triton_lib.define("fused_swiglu(Tensor x, Tensor w_gate, Tensor w_up) -> Tensor")
triton_lib.define(
    "rope_siso("
    "Tensor qk, Tensor cos_sin_cache, Tensor position, "
    "int rope_dim=0, bool is_neox_style=True"
    ") -> Tensor"
)

triton_lib.define(
    "rope_dynamic_quant(Tensor qk, Tensor cos_sin_cache, Tensor position, "
    "int rope_dim=0, bool is_neox_style=True, bool native_c8=False) -> (Tensor, Tensor)"
)

# ── Import per-op files (triggers @impl registration below) ─────────────────
from .qk_norm_rope import _impl_qk_norm_rope_update_kvcache  # noqa: E402
from .paged_gqa import _impl_paged_gqa  # noqa: E402
from .add import _impl_add
from .rmsnorm import _impl_rmsnorm
from .silu_mul_up import _impl_silu_mul_up
from .matmul import _impl_matmul  # noqa: E402
from .fused_swiglu import _impl_fused_swiglu  # noqa: E402
from .rope_siso import _impl_rope_siso  # noqa: E402
from .rope_dynamic_quant import _impl_rope_dynamic_quant  # noqa: E402

triton_lib.impl("qk_norm_rope_update_kvcache", _impl_qk_norm_rope_update_kvcache, "PrivateUse1")
triton_lib.impl("paged_gqa", _impl_paged_gqa, "PrivateUse1")
triton_lib.impl("add", _impl_add, "PrivateUse1")
triton_lib.impl("rms_norm", _impl_rmsnorm, "PrivateUse1")
triton_lib.impl("silu_mul_up", _impl_silu_mul_up, "PrivateUse1")
triton_lib.impl("matmul", _impl_matmul, "PrivateUse1")
triton_lib.impl("fused_swiglu", _impl_fused_swiglu, "PrivateUse1")
triton_lib.impl("rope_siso", _impl_rope_siso, "PrivateUse1")
triton_lib.impl("rope_dynamic_quant", _impl_rope_dynamic_quant, "PrivateUse1")
