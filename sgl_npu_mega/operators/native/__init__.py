"""Native fine-grained operator contracts for Torch dispatch.

Importing this package loads every operator module, each of which registers its
Torch overloads into ``TORCH_CAPTURE`` via ``_helpers.register``.
"""

from ._helpers import TORCH_CAPTURE, register
from . import (  # noqa: F401
    abs as _abs,
    add as _add,
    add_rms_norm as _add_rms_norm,
    add_rms_norm_dynamic_mx_quant as _add_rms_norm_dynamic_mx_quant,
    apply_rotary_pos_emb as _apply_rotary_pos_emb,
    argmax_v2 as _argmax_v2,
    cast as _cast,
    concat as _concat,
    dynamic_mx_quant as _dynamic_mx_quant,
    dynamic_quant_v2 as _dynamic_quant_v2,
    equal as _equal,
    gather_elements as _gather_elements,
    gather_v2 as _gather_v2,
    grouped_matmul as _grouped_matmul,
    grouped_matmul_swiglu_quant_v2 as _grouped_matmul_swiglu_quant_v2,
    kv_quant_sparse_flash_attention as _kv_quant_sparse_flash_attention,
    layer_norm_v4 as _layer_norm_v4,
    matmul_v3 as _matmul_v3,
    mla_prolog_v3 as _mla_prolog_v3,
    moe_finalize_routing_v2 as _moe_finalize_routing_v2,
    moe_gating_topk as _moe_gating_topk,
    moe_init_routing_v3 as _moe_init_routing_v3,
    muls as _muls,
    quant_batch_matmul_v3 as _quant_batch_matmul_v3,
    quant_lightning_indexer as _quant_lightning_indexer,
    rms_norm as _rms_norm,
    rms_norm_dynamic_mx_quant as _rms_norm_dynamic_mx_quant,
    scatter_nd_update as _scatter_nd_update,
    select_v2 as _select_v2,
    swiglu as _swiglu,
    transpose as _transpose,
    transpose_batch_matmul as _transpose_batch_matmul,
)
from .. import collectives as _collectives  # noqa: F401

# Backward-compatible alias
_TORCH_CAPTURE = TORCH_CAPTURE
__all__ = ["TORCH_CAPTURE", "register"]
