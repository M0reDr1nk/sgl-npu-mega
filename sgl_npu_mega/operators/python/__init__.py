"""AscendC ops — NPU kernels compiled via ccec.

The shared library (``blockrt_ops.so``) is built by CMake (ccec for kernel .o,
GCC for host code).  We load it via ``importlib`` as a pybind11 module to
expose the C++ functions directly (e.g. ``blockrt_ops.matmul``).

The ``torch.ops.mk_ascendc.*`` namespace is registered here by a Python
``Library("mk_ascendc", "DEF")`` wrapping the eager-mode pybind11 calls and the
DAG-capture-aware ``OpNode`` recording.
"""

import importlib.machinery
import importlib.util
import os

import torch
# import torch_npu
from sgl_npu_mega.paths import blockrt_ops_so, ensure_operator_home

ensure_operator_home()
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_so_path = str(blockrt_ops_so())
# Load the pybind11 module (calls PyInit_blockrt_ops)
_loader = importlib.machinery.ExtensionFileLoader("blockrt_ops", _so_path)
_spec = importlib.util.spec_from_loader("blockrt_ops", _loader)
blockrt_ops = importlib.util.module_from_spec(_spec)
_loader.exec_module(blockrt_ops)

# ── Define ``torch.ops.mk_ascendc.*`` op signatures ───────────────────────────
from torch.library import Library  # noqa: E402

ascendc_lib = Library("mk_ascendc", "DEF")
ascendc_lib.define("allreduce(Tensor x) -> Tensor")
ascendc_lib.define("add_rms_norm(Tensor x1, Tensor x2, Tensor gamma, float epsilon=1e-5) -> (Tensor, Tensor, Tensor)")
ascendc_lib.define("all_reduce_v2(Tensor x) -> Tensor")
ascendc_lib.define("moe_metadata_exchange(Tensor local_cumsum, int rank, int rank_size) -> Tensor")
ascendc_lib.define("moe_dispatch(Tensor expanded_x, Tensor expanded_scale, Tensor matrix, int rank, int rank_size) -> (Tensor, Tensor, Tensor, Tensor)")
ascendc_lib.define("moe_combine(Tensor local_output, Tensor matrix, int rank, int rank_size) -> Tensor")
ascendc_lib.define("matmul_rope(Tensor x, Tensor w, Tensor sin, Tensor cos) -> Tensor")
ascendc_lib.define("kv_quant_sparse_flash_attention(Tensor query, Tensor key, Tensor value, Tensor sparse_indices, Tensor block_table, Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_kv, float scale_value, int sparse_mode, int rope_head_dim, bool contiguous_indices=False) -> Tensor")
ascendc_lib.define("grouped_matmul_w4a8(Tensor x, Tensor w, Tensor group_list, Tensor scale_a, Tensor scale_b, Tensor active_experts, Tensor expert_depend, int num_experts, int tile_n, bool gate_up = False) -> (Tensor, Tensor)")
ascendc_lib.define("grouped_matmul_w4a8_swiglu_quant(Tensor x, Tensor w, Tensor group_list, Tensor scale_a, Tensor scale_b, Tensor active_experts, Tensor expert_depend, int num_experts, int tile_n) -> (Tensor, Tensor, Tensor, Tensor, Tensor)")
ascendc_lib.define("grouped_matmul_w4a8_finalize(Tensor x, Tensor w, Tensor group_list, Tensor scale_a, Tensor scale_b, Tensor active_experts, Tensor expert_depend, Tensor row_map, Tensor expert_ids, Tensor routing_weights, Tensor? skip, int num_experts, float routed_scale) -> (Tensor, Tensor)")
ascendc_lib.define("batchmatmul(Tensor x, Tensor w, Tensor x_scale, Tensor w_scale, int total_tiles=-1) -> Tensor")
ascendc_lib.define("matmul_f32_bf16(Tensor a, Tensor b, int total_tiles=-1) -> Tensor")
ascendc_lib.define("index(Tensor x, Tensor indices) -> (Tensor, Tensor)")
ascendc_lib.define("index_3d(Tensor x, Tensor indices) -> (Tensor, Tensor)")

# ── Import per-op impls and register them ──────────────────────────────────
from .allreduce import _impl_allreduce  # noqa: E402
from .add_rms_norm import _impl_add_rms_norm  # noqa: E402
from .moe_ep import _impl_moe_metadata_exchange, _impl_moe_dispatch, _impl_moe_combine
from .matmul_rope import _impl_matmul_rope  # noqa: E402
from .kv_quant_sparse_flash_attention import _impl_kv_quant_sparse_flash_attention  # noqa: E402
from .grouped_matmul_w4a8 import _impl_grouped_matmul_w4a8  # noqa: E402
from .grouped_matmul_w4a8_swiglu_quant import _impl_grouped_matmul_w4a8_swiglu_quant  # noqa: E402
from .grouped_matmul_w4a8_finalize import _impl_grouped_matmul_w4a8_finalize  # noqa: E402
from .batchmatmul import _impl_batchmatmul  # noqa: E402
from .matmulA5_f32_bf16 import _impl_matmul_f32_bf16
from .index import _impl_index, _impl_index_3d  # noqa: E402

ascendc_lib.impl("allreduce", _impl_allreduce, "PrivateUse1")
ascendc_lib.impl("add_rms_norm", _impl_add_rms_norm, "PrivateUse1")
ascendc_lib.impl("moe_metadata_exchange", _impl_moe_metadata_exchange, "PrivateUse1")
ascendc_lib.impl("moe_dispatch", _impl_moe_dispatch, "PrivateUse1")
ascendc_lib.impl("moe_combine", _impl_moe_combine, "PrivateUse1")
ascendc_lib.impl("matmul_rope", _impl_matmul_rope, "PrivateUse1")
ascendc_lib.impl("kv_quant_sparse_flash_attention", _impl_kv_quant_sparse_flash_attention, "PrivateUse1")
ascendc_lib.impl("grouped_matmul_w4a8", _impl_grouped_matmul_w4a8, "PrivateUse1")
ascendc_lib.impl("grouped_matmul_w4a8_swiglu_quant", _impl_grouped_matmul_w4a8_swiglu_quant, "PrivateUse1")
ascendc_lib.impl("grouped_matmul_w4a8_finalize", _impl_grouped_matmul_w4a8_finalize, "PrivateUse1")
ascendc_lib.impl("batchmatmul", _impl_batchmatmul, "PrivateUse1")
ascendc_lib.impl("matmul_f32_bf16", _impl_matmul_f32_bf16, "PrivateUse1")
ascendc_lib.impl("index", _impl_index, "PrivateUse1")
ascendc_lib.impl("index_3d", _impl_index_3d, "PrivateUse1")

__all__ = [
    "blockrt_ops",
    "add_rms_norm",
    "allreduce",
    "matmul_rope",
    "kv_quant_sparse_flash_attention",
    "grouped_matmul_w4a8",
    "grouped_matmul_w4a8_swiglu_quant",
    "grouped_matmul_w4a8_finalize",
    "add",
    "batchmatmul",
    "matmul_f32_bf16",
    "index",
    "index_3d",
    "masked_fill"
]
