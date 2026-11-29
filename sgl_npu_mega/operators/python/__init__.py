"""AscendC operators and their ``torch.ops.mk_ascendc`` registrations.

The shared ``blockrt_ops.so`` is loaded first so each module can use both the
pybind11 eager entry points and the operator payload. Importing a module then
runs its ``@register`` decorator; there is no central define/impl table.
"""

import importlib.machinery
import importlib.util
import os

import torch

from sgl_npu_mega.paths import blockrt_ops_so, ensure_operator_home

ensure_operator_home()
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_so_path = str(blockrt_ops_so())
_loader = importlib.machinery.ExtensionFileLoader("blockrt_ops", _so_path)
_spec = importlib.util.spec_from_loader("blockrt_ops", _loader)
blockrt_ops = importlib.util.module_from_spec(_spec)
_loader.exec_module(blockrt_ops)

# ``all_reduce_v2`` intentionally has no implementation yet. Use the same
# process-lifetime Library as @register so the declaration is not GC-unregistered
# and does not collide with the modules' registrations.
from blade.graph.ops.base import _get_library  # noqa: E402

_get_library("mk_ascendc").define("all_reduce_v2(Tensor x) -> Tensor")

# Registration side effects. Keep these after blockrt_ops is assigned: modules
# import it from this package during their own initialization.
from . import abs as _abs  # noqa: E402,F401
from . import add as _add  # noqa: E402,F401
from . import add_rms_norm as _add_rms_norm  # noqa: E402,F401
from . import all_gather as _all_gather  # noqa: E402,F401
from . import allreduce as _allreduce  # noqa: E402,F401
from . import argmax_v2 as _argmax_v2  # noqa: E402,F401
from . import batchmatmul as _batchmatmul  # noqa: E402,F401
from . import compact_active_experts as _compact_active_experts  # noqa: E402,F401
from . import concat_D as _concat_D  # noqa: E402,F401
from . import cumsum as _cumsum  # noqa: E402,F401
from . import dynamic_mx_quant as _dynamic_mx_quant  # noqa: E402,F401
from . import dynamic_quant_v2 as _dynamic_quant_v2  # noqa: E402,F401
from . import equal as _equal  # noqa: E402,F401
from . import fai as _fai  # noqa: E402,F401
from . import gather_v2 as _gather_v2  # noqa: E402,F401
from . import grouped_matmul as _grouped_matmul  # noqa: E402,F401
from . import grouped_matmul_w4a8 as _grouped_matmul_w4a8  # noqa: E402,F401
from . import grouped_matmul_w4a8_finalize as _grouped_matmul_w4a8_finalize  # noqa: E402,F401
from . import grouped_matmul_w4a8_swiglu_quant as _grouped_matmul_w4a8_swiglu_quant  # noqa: E402,F401
from . import index as _index  # noqa: E402,F401
from . import indexer_rope as _indexer_rope  # noqa: E402,F401
from . import kv_quant_sparse_flash_attention as _kv_quant_sparse_flash_attention  # noqa: E402,F401
from . import layer_norm_v4 as _layer_norm_v4  # noqa: E402,F401
from . import mask_embedding as _mask_embedding  # noqa: E402,F401
from . import masked_fill as _masked_fill  # noqa: E402,F401
from . import matmul as _matmul  # noqa: E402,F401
from . import matmulA5_f32_bf16 as _matmulA5_f32_bf16  # noqa: E402,F401
from . import matmul_colmajor as _matmul_colmajor  # noqa: E402,F401
from . import matmul_mxfp8 as _matmul_mxfp8  # noqa: E402,F401
from . import matmul_mxfp8_colmajor as _matmul_mxfp8_colmajor  # noqa: E402,F401
from . import matmul_rope as _matmul_rope  # noqa: E402,F401
from . import matmul_transpose as _matmul_transpose  # noqa: E402,F401
from . import matmul_w4a8 as _matmul_w4a8  # noqa: E402,F401
from . import moe_compute_expert_tokens as _moe_compute_expert_tokens  # noqa: E402,F401
from . import moe_ep as _moe_ep  # noqa: E402,F401
from . import moe_finalize_routing_v2 as _moe_finalize_routing_v2  # noqa: E402,F401
from . import moe_gating_topk as _moe_gating_topk  # noqa: E402,F401
from . import moe_gating_topk_softmax as _moe_gating_topk_softmax  # noqa: E402,F401
from . import moe_init_routing as _moe_init_routing  # noqa: E402,F401
from . import moe_sort_expertidx_and_token_count as _moe_sort_expertidx_and_token_count  # noqa: E402,F401
from . import quant_lightning_indexer as _quant_lightning_indexer  # noqa: E402,F401
from . import reshape_and_cache_nd as _reshape_and_cache_nd  # noqa: E402,F401
from . import rms_norm as _rms_norm  # noqa: E402,F401
from . import rms_norm_dynamic_mxfp8 as _rms_norm_dynamic_mxfp8  # noqa: E402,F401
from . import rms_norm_rope_scatter as _rms_norm_rope_scatter  # noqa: E402,F401
from . import rope as _rope  # noqa: E402,F401
from . import scatter_update as _scatter_update  # noqa: E402,F401
from . import scatter_update_scalar as _scatter_update_scalar  # noqa: E402,F401
from . import select_v2 as _select_v2  # noqa: E402,F401
from . import swiglu as _swiglu  # noqa: E402,F401
from . import swiglu_group_quant as _swiglu_group_quant  # noqa: E402,F401
from . import zeros_like as _zeros_like  # noqa: E402,F401

__all__ = ["blockrt_ops"]
