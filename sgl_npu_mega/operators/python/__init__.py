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
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))

_PROJECT_ROOT = os.path.normpath(os.path.join(_PKG_DIR, "..", "..", ".."))
_MEGA_HOME = os.environ.get("MEGA_KERNEL_HOME", os.path.join(_PROJECT_ROOT, "output"))

# Locate the .so: prefer the copy placed by setup.py (installed), fall back to
# the CMake output directory (dev / editable install).
_candidates = [
    os.path.join(_PKG_DIR, "blockrt_ops.so"),                                            # installed
    os.path.join(_MEGA_HOME, "lib", "blockrt_ops.so"),  # dev
]
_so_path = None
for _p in _candidates:
    if os.path.exists(_p):
        _so_path = _p
        break
if _so_path is None:
    raise FileNotFoundError(
        "blockrt_ops.so not found.  Build blockrt-runtime with BLOCKRT_PROVIDER_ROOT and set MEGA_KERNEL_HOME."
    )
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
ascendc_lib.define("all_gather(Tensor x, int dim=0) -> Tensor")
ascendc_lib.define("all_reduce_v2(Tensor x) -> Tensor")
ascendc_lib.define("gather_v2(Tensor weight, Tensor indices) -> Tensor")
ascendc_lib.define("fai(Tensor q, Tensor k, Tensor v, Tensor block_tables, Tensor q_seqlen, Tensor kv_seqlen, Tensor? mask=None, int block_size=128, int num_heads_in_tile=16) -> Tensor")
ascendc_lib.define("grouped_matmul(Tensor x, Tensor weights, Tensor group_list) -> Tensor")
ascendc_lib.define("matmul(Tensor x, Tensor y, int total_tiles=-1) -> Tensor")
ascendc_lib.define("matmul_colmajor(Tensor x, Tensor y, int rankSize, int total_tiles=-1) -> Tensor")
ascendc_lib.define("moe_compute_expert_tokens(Tensor sorted_experts, int num_experts) -> Tensor")
ascendc_lib.define("moe_finalize_routing_v2(Tensor expanded_x, Tensor expanded_row_idx, Tensor skip1, Tensor skip2, Tensor bias, Tensor scales, Tensor expert_idx, Tensor user_ws, bool round_routed_before_skip=False) -> Tensor")
ascendc_lib.define("moe_gating_topk_softmax(Tensor gating, int k=8) -> (Tensor, Tensor, Tensor)")
ascendc_lib.define("moe_init_routing(Tensor x, Tensor expert_idx, Tensor expended_row_idx, Tensor sort_expert_and_token_count, int num_experts) -> (Tensor, Tensor)")
ascendc_lib.define("moe_sort_expertidx_and_token_count(Tensor expert_idx, int num_experts) -> (Tensor, Tensor, Tensor, Tensor)")
ascendc_lib.define("moe_metadata_exchange(Tensor local_cumsum, int rank, int rank_size) -> Tensor")
ascendc_lib.define("moe_dispatch(Tensor expanded_x, Tensor expanded_scale, Tensor matrix, int rank, int rank_size) -> (Tensor, Tensor, Tensor, Tensor)")
ascendc_lib.define("moe_combine(Tensor local_output, Tensor matrix, int rank, int rank_size) -> Tensor")
ascendc_lib.define("reshape_and_cache_nd(Tensor keyIn, Tensor valueIn, Tensor keyCache, Tensor valueCache, Tensor slotMapping, int kv_heads, int head_dim) -> (Tensor, Tensor)")
ascendc_lib.define("rms_norm(Tensor x, Tensor gamma, float epsilon=1e-5) -> Tensor")
ascendc_lib.define("rope(Tensor position, Tensor query, Tensor key, Tensor cos_sin_cache, int head_size=0, int rotary_dim=0) -> (Tensor, Tensor)")
ascendc_lib.define("indexer_rope(Tensor position, Tensor query, Tensor key, Tensor compact_cos_sin_cache) -> (Tensor, Tensor)")
ascendc_lib.define("swiglu(Tensor x, int dim=-1) -> Tensor")
ascendc_lib.define("matmul_mxfp8(Tensor a, Tensor b, Tensor dequantScaleA, Tensor dequantScaleB, int total_tiles=-1) -> Tensor")
ascendc_lib.define("matmul_rope(Tensor x, Tensor w, Tensor sin, Tensor cos) -> Tensor")
ascendc_lib.define("rms_norm_dynamic_mxfp8(Tensor x, Tensor gamma, float epsilon=1e-5) -> (Tensor, Tensor)")
ascendc_lib.define("rms_norm_rope_scatter(Tensor x, Tensor gamma, Tensor sin, Tensor cos, Tensor kvkrCache, Tensor cacheIndex, float epsilon=1e-5) -> Tensor")
ascendc_lib.define("quant_lightning_indexer(Tensor query, Tensor key, Tensor weights, Tensor query_dequant_scale, Tensor key_dequant_scale, Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_key, Tensor block_table, int sparse_count, int sparse_mode) -> Tensor")
ascendc_lib.define("kv_quant_sparse_flash_attention(Tensor query, Tensor key, Tensor value, Tensor sparse_indices, Tensor block_table, Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_kv, float scale_value, int sparse_mode, int rope_head_dim, bool contiguous_indices=False) -> Tensor")
ascendc_lib.define("dynamic_mx_quant(Tensor x) -> (Tensor, Tensor)")
ascendc_lib.define("grouped_matmul_w4a8(Tensor x, Tensor w, Tensor group_list, Tensor scale_a, Tensor scale_b, Tensor active_experts, Tensor expert_depend, int num_experts, int tile_n, bool gate_up = False) -> (Tensor, Tensor)")
ascendc_lib.define("grouped_matmul_w4a8_swiglu_quant(Tensor x, Tensor w, Tensor group_list, Tensor scale_a, Tensor scale_b, Tensor active_experts, Tensor expert_depend, int num_experts, int tile_n) -> (Tensor, Tensor, Tensor, Tensor, Tensor)")
ascendc_lib.define("grouped_matmul_w4a8_finalize(Tensor x, Tensor w, Tensor group_list, Tensor scale_a, Tensor scale_b, Tensor active_experts, Tensor expert_depend, Tensor row_map, Tensor expert_ids, Tensor routing_weights, Tensor? skip, int num_experts, float routed_scale) -> (Tensor, Tensor)")
ascendc_lib.define("batchmatmul(Tensor x, Tensor w, Tensor x_scale, Tensor w_scale, int total_tiles=-1) -> Tensor")
ascendc_lib.define("add(Tensor x1, Tensor x2) -> Tensor")
ascendc_lib.define("moe_gating_topk(Tensor x, Tensor bias, Tensor workspace, int k=8) -> (Tensor, Tensor, Tensor)")
ascendc_lib.define("swiglu_group_quant(Tensor x, Tensor group_list, Tensor expert_depend, int dim=-1, int expert_num=256, int block_in=32) -> (Tensor, Tensor,Tensor,Tensor)")
ascendc_lib.define("cumsum(Tensor x) -> Tensor")
ascendc_lib.define("compact_active_experts(Tensor expert_counts) -> Tensor")
ascendc_lib.define("matmul_w4a8(Tensor a, Tensor b, Tensor dequantScaleA, Tensor dequantScaleB, bool upGate=False) -> Tensor")
ascendc_lib.define("abs(Tensor x) -> Tensor")
ascendc_lib.define("dynamic_quant_v2(Tensor x) -> (Tensor, Tensor, Tensor)")
ascendc_lib.define("layer_norm_v4(Tensor x, Tensor normalized_shape, Tensor gamma, Tensor beta, float epsilon=1e-5) -> (Tensor, Tensor, Tensor)")
ascendc_lib.define("scatter_update(Tensor data, Tensor indices, Tensor updates, int tile_num=-1) -> (Tensor)")
ascendc_lib.define("matmul_transpose(Tensor a, Tensor b) -> Tensor")
ascendc_lib.define("matmul_mxfp8_colmajor(Tensor a, Tensor b, Tensor dequantScaleA, Tensor dequantScaleB, int total_tiles=-1) -> Tensor")
ascendc_lib.define("matmul_f32_bf16(Tensor a, Tensor b, int total_tiles=-1) -> Tensor")
ascendc_lib.define("scatter_update_scalar(Tensor data, int index, Tensor updates) -> (Tensor)")
ascendc_lib.define("argmax_v2(Tensor x, int dim=-1, int keepdim=0) -> Tensor")
ascendc_lib.define("zeros_like(Tensor x) -> Tensor")
ascendc_lib.define("index(Tensor x, Tensor indices) -> (Tensor, Tensor)")
ascendc_lib.define("index_3d(Tensor x, Tensor indices) -> (Tensor, Tensor)")
ascendc_lib.define("select_v2(Tensor cond, Tensor true_val, Tensor false_val) -> Tensor")
ascendc_lib.define("equal(Tensor x, int scalar) -> Tensor")
ascendc_lib.define("concat_D(Tensor x1, Tensor x2) -> Tensor")
ascendc_lib.define("mask_embedding(Tensor x, int org_vocab_start_index, int org_vocab_end_index, int num_org_vocab_padding, int added_vocab_start_index, int added_vocab_end_index) -> (Tensor, Tensor)")
ascendc_lib.define("masked_fill(Tensor x, Tensor mask, Tensor value) -> Tensor")

# ── Import per-op impls and register them ──────────────────────────────────
from .allreduce import _impl_allreduce  # noqa: E402
from .add_rms_norm import _impl_add_rms_norm  # noqa: E402
from .all_gather import _impl_all_gather  # noqa: E402
from .gather_v2 import _impl_gather_v2  # noqa: E402
from .fai import _impl_fai  # noqa: E402
from .grouped_matmul import _impl_grouped_matmul  # noqa: E402
from .matmul import _impl_matmul  # noqa: E402
from .matmul_colmajor import _impl_matmul_colmajor
from .moe_compute_expert_tokens import _impl_moe_compute_expert_tokens  # noqa: E402
from .moe_finalize_routing_v2 import _impl_moe_finalize_routing_v2  # noqa: E402
from .moe_gating_topk_softmax import _impl_moe_gating_topk_softmax  # noqa: E402
from .moe_init_routing import _impl_moe_init_routing  # noqa: E402
from .moe_sort_expertidx_and_token_count import _impl_moe_sort_expertidx_and_token_count
from .moe_ep import _impl_moe_metadata_exchange, _impl_moe_dispatch, _impl_moe_combine
from .reshape_and_cache_nd import _impl_reshape_and_cache_nd  # noqa: E402
from .rms_norm import _impl_rms_norm  # noqa: E402
from .rope import _impl_rope  # noqa: E402
from .indexer_rope import _impl_indexer_rope  # noqa: E402
from .swiglu import _impl_swiglu  # noqa: E402
from .matmul_mxfp8 import _impl_matmul_mxfp8  # noqa: E402
from .matmul_rope import _impl_matmul_rope  # noqa: E402
from .rms_norm_dynamic_mxfp8 import _impl_rms_norm_dynamic_mxfp8  # noqa: E402
from .rms_norm_rope_scatter import _impl_rms_norm_rope_scatter  # noqa: E402
from .quant_lightning_indexer import _impl_quant_lightning_indexer # noqa: E402
from .kv_quant_sparse_flash_attention import _impl_kv_quant_sparse_flash_attention  # noqa: E402
from .grouped_matmul_w4a8 import _impl_grouped_matmul_w4a8  # noqa: E402
from .grouped_matmul_w4a8_swiglu_quant import _impl_grouped_matmul_w4a8_swiglu_quant  # noqa: E402
from .grouped_matmul_w4a8_finalize import _impl_grouped_matmul_w4a8_finalize  # noqa: E402
from .dynamic_mx_quant import _impl_dynamic_mx_quant  # noqa: E402
from .add import _impl_add
from .moe_gating_topk import _impl_moe_gating_topk  # noqa: E402
from .batchmatmul import _impl_batchmatmul  # noqa: E402
from .swiglu_group_quant import _impl_swiglu_group_quant  #   # noqa: E402
from .cumsum import _impl_cumsum  #   # noqa: E402
from .compact_active_experts import _impl_compact_active_experts # noqa: E402
from .matmul_w4a8 import _impl_matmul_w4a8  #   # noqa: E402
from .abs import _impl_abs  #   # noqa: E402
from .dynamic_quant_v2 import _impl_dynamic_quant_v2  # noqa: E402
from .layer_norm_v4 import _impl_layer_norm_v4  # noqa: E402
from .scatter_update import _impl_scatter_update  # noqa: E402
from .matmul_transpose import _impl_matmul_transpose  # noqa: E402
from .matmul_mxfp8_colmajor import _impl_matmul_mxfp8_colmajor  # noqa: E402
from .matmulA5_f32_bf16 import _impl_matmul_f32_bf16
from .scatter_update_scalar import _impl_scatter_update_scalar  # noqa: E402
from .argmax_v2 import _impl_argmax_v2  # noqa: E402
from .zeros_like import _impl_zeros_like  # noqa: E402
from .index import _impl_index, _impl_index_3d  # noqa: E402
from .select_v2 import _impl_select_v2  # noqa: E402
from .equal import _impl_equal  # noqa: E402
from .concat_D import _impl_concat_D  # noqa: E402
from .mask_embedding import _impl_mask_embedding  # noqa: E402
from .masked_fill import _impl_masked_fill  # noqa: E402

ascendc_lib.impl("allreduce", _impl_allreduce, "PrivateUse1")
ascendc_lib.impl("add_rms_norm", _impl_add_rms_norm, "PrivateUse1")
ascendc_lib.impl("all_gather", _impl_all_gather, "PrivateUse1")
ascendc_lib.impl("gather_v2", _impl_gather_v2, "PrivateUse1")
ascendc_lib.impl("fai", _impl_fai, "PrivateUse1")
ascendc_lib.impl("grouped_matmul", _impl_grouped_matmul, "PrivateUse1")
ascendc_lib.impl("matmul", _impl_matmul, "PrivateUse1")
ascendc_lib.impl("matmul_colmajor", _impl_matmul_colmajor, "PrivateUse1")
ascendc_lib.impl("moe_compute_expert_tokens", _impl_moe_compute_expert_tokens, "PrivateUse1")
ascendc_lib.impl("moe_finalize_routing_v2", _impl_moe_finalize_routing_v2, "PrivateUse1")
ascendc_lib.impl("moe_gating_topk_softmax", _impl_moe_gating_topk_softmax, "PrivateUse1")
ascendc_lib.impl("moe_init_routing", _impl_moe_init_routing, "PrivateUse1")
ascendc_lib.impl("moe_sort_expertidx_and_token_count", _impl_moe_sort_expertidx_and_token_count, "PrivateUse1")
ascendc_lib.impl("moe_metadata_exchange", _impl_moe_metadata_exchange, "PrivateUse1")
ascendc_lib.impl("moe_dispatch", _impl_moe_dispatch, "PrivateUse1")
ascendc_lib.impl("moe_combine", _impl_moe_combine, "PrivateUse1")
ascendc_lib.impl("reshape_and_cache_nd", _impl_reshape_and_cache_nd, "PrivateUse1")
ascendc_lib.impl("rms_norm", _impl_rms_norm, "PrivateUse1")
ascendc_lib.impl("rope", _impl_rope, "PrivateUse1")
ascendc_lib.impl("indexer_rope", _impl_indexer_rope, "PrivateUse1")
ascendc_lib.impl("swiglu", _impl_swiglu, "PrivateUse1")
ascendc_lib.impl("matmul_mxfp8", _impl_matmul_mxfp8, "PrivateUse1")
ascendc_lib.impl("matmul_rope", _impl_matmul_rope, "PrivateUse1")
ascendc_lib.impl("rms_norm_dynamic_mxfp8", _impl_rms_norm_dynamic_mxfp8, "PrivateUse1")
ascendc_lib.impl("rms_norm_rope_scatter", _impl_rms_norm_rope_scatter, "PrivateUse1")
ascendc_lib.impl("quant_lightning_indexer", _impl_quant_lightning_indexer, "PrivateUse1")
ascendc_lib.impl("kv_quant_sparse_flash_attention", _impl_kv_quant_sparse_flash_attention, "PrivateUse1")
ascendc_lib.impl("dynamic_mx_quant", _impl_dynamic_mx_quant, "PrivateUse1")
ascendc_lib.impl("grouped_matmul_w4a8", _impl_grouped_matmul_w4a8, "PrivateUse1")
ascendc_lib.impl("grouped_matmul_w4a8_swiglu_quant", _impl_grouped_matmul_w4a8_swiglu_quant, "PrivateUse1")
ascendc_lib.impl("grouped_matmul_w4a8_finalize", _impl_grouped_matmul_w4a8_finalize, "PrivateUse1")
ascendc_lib.impl("add", _impl_add, "PrivateUse1")
ascendc_lib.impl("moe_gating_topk", _impl_moe_gating_topk, "PrivateUse1")
ascendc_lib.impl("swiglu_group_quant", _impl_swiglu_group_quant, "PrivateUse1")
ascendc_lib.impl("batchmatmul", _impl_batchmatmul, "PrivateUse1")
ascendc_lib.impl("cumsum", _impl_cumsum, "PrivateUse1")
ascendc_lib.impl("compact_active_experts", _impl_compact_active_experts, "PrivateUse1")
ascendc_lib.impl("matmul_w4a8", _impl_matmul_w4a8, "PrivateUse1")
ascendc_lib.impl("abs", _impl_abs, "PrivateUse1")
ascendc_lib.impl("dynamic_quant_v2", _impl_dynamic_quant_v2, "PrivateUse1")
ascendc_lib.impl("layer_norm_v4", _impl_layer_norm_v4, "PrivateUse1")
ascendc_lib.impl("scatter_update", _impl_scatter_update, "PrivateUse1")
ascendc_lib.impl("matmul_transpose", _impl_matmul_transpose, "PrivateUse1")
ascendc_lib.impl("matmul_mxfp8_colmajor", _impl_matmul_mxfp8_colmajor, "PrivateUse1")
ascendc_lib.impl("matmul_f32_bf16", _impl_matmul_f32_bf16, "PrivateUse1")
ascendc_lib.impl("scatter_update_scalar", _impl_scatter_update_scalar, "PrivateUse1")
ascendc_lib.impl("argmax_v2", _impl_argmax_v2, "PrivateUse1")
ascendc_lib.impl("zeros_like", _impl_zeros_like, "PrivateUse1")
ascendc_lib.impl("index", _impl_index, "PrivateUse1")
ascendc_lib.impl("index_3d", _impl_index_3d, "PrivateUse1")
ascendc_lib.impl("select_v2", _impl_select_v2, "PrivateUse1")
ascendc_lib.impl("equal", _impl_equal, "PrivateUse1")
ascendc_lib.impl("concat_D", _impl_concat_D, "PrivateUse1")
ascendc_lib.impl("mask_embedding", _impl_mask_embedding, "PrivateUse1")
ascendc_lib.impl("masked_fill", _impl_masked_fill, "PrivateUse1")

__all__ = [
    "blockrt_ops",
    "add_rms_norm",
    "all_gather",
    "allreduce",
    "gather_v2",
    "fai",
    "grouped_matmul",
    "matmul",
    "matmul_colmajor",
    "moe_compute_expert_tokens",
    "moe_finalize_routing_v2",
    "moe_gating_topk_softmax",
    "moe_init_routing",
    "moe_sort_expertidx_and_token_count",
    "reshape_and_cache_nd",
    "rms_norm",
    "rope",
    "indexer_rope",
    "swiglu",
    "matmul_mxfp8",
    "matmul_rope",
    "rms_norm_dynamic_mxfp8",
    "rms_norm_rope_scatter",
    "quant_lightning_indexer",
    "kv_quant_sparse_flash_attention",
    "grouped_matmul_w4a8",
    "grouped_matmul_w4a8_swiglu_quant",
    "grouped_matmul_w4a8_finalize",
    "dynamic_mx_quant",
    "add",
    "moe_gating_topk",
    "swiglu_group_quant",
    "batchmatmul",
    "cumsum",
    "compact_active_experts",
    "matmul_w4a8",
    "abs",
    "dynamic_quant_v2",
    "layer_norm_v4",
    "scatter_update",
    "matmul_transpose",
    "matmul_mxfp8_colmajor",
    "matmul_f32_bf16",
    "scatter_update_scalar",
    "argmax_v2",
    "zeros_like",
    "index",
    "index_3d",
    "select_v2",
    "equal",
    "concat_D",
    "mask_embedding",
    "masked_fill"
]
