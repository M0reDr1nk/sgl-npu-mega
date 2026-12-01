"""Native fine-grained operator contracts for Torch dispatch."""

from .abs import Abs
from .add import Add, AddIndex
from .add_rms_norm import AddRmsNorm
from .apply_rotary_pos_emb import ApplyRotaryPosEmb
from .argmax_v2 import ArgMaxV2, ArgMaxWithValue
from .cast import Cast
from .concat import ConcatD, ConcatDKVBytes
from .dynamic_mx_quant import DynamicMxQuant
from .dynamic_quant_v2 import DynamicQuant, DynamicQuantV2
from .equal import Equal
from .gather_elements import GatherElements
from .gather_v2 import GatherColumns, GatherRows, GatherV2
from .grouped_matmul import GroupedMatmul
from .grouped_matmul_swiglu_quant_v2 import GroupedMatmulSwigluQuantV2
from .layer_norm_v4 import LayerNormV4
from .matmul_v3 import MatMulV3
from .mla_prolog_v3 import MlaPrologV3
from .moe_finalize_routing_v2 import MoeFinalizeRoutingV2
from .moe_init_routing_v3 import MoeInitRoutingV3
from .moe_gating_topk import MoeGatingTopK
from .muls import Muls
from .quant_batch_matmul_v3 import QuantBatchMatmulV3
from .quant_lightning_indexer import QuantLightningIndexer
from .rms_norm import RmsNorm
from .rms_norm_dynamic_mx_quant import RmsNormDynamicMxQuant
from .scatter_nd_update import ScatterNdUpdate
from .select_v2 import SelectV2
from .kv_quant_sparse_flash_attention import KvQuantSparseFlashAttention
from .swiglu import SwiGlu, SwigluMxQuant
from .transpose import Transpose
from .transpose_batch_matmul import TransposeBatchMatMul

TORCH_CAPTURE = {
    'aten::abs': Abs,
    'aten::add.Tensor': (0, {'bfloat16': Add, **AddIndex}),
    'aten::argmax': ArgMaxV2,
    'aten::cat': (0, {2: ConcatD, 3: ConcatDKVBytes}),
    'aten::embedding': (1, GatherV2),
    'aten::eq.Tensor': (0, Equal),
    'aten::gather': GatherElements,
    'aten::index.Tensor': (0, GatherRows),
    'aten::index_select': GatherColumns,
    'aten::linear': MatMulV3,
    'aten::matmul': MatMulV3,
    'aten::mm': MatMulV3,
    'aten::mm.dtype': MatMulV3,
    'aten::max.dim': ArgMaxWithValue,
    'aten::mul.Scalar': Muls,
    'aten::mul.Tensor': Muls,
    'aten::native_layer_norm': LayerNormV4,
    'aten::permute_copy': Transpose,
    'aten::where.self': SelectV2,
    'npu::npu_add_rms_norm': AddRmsNorm,
    'npu::npu_apply_rotary_pos_emb': ApplyRotaryPosEmb,
    'npu::npu_dtype_cast': (0, Cast),
    'npu::npu_dynamic_mx_quant': DynamicMxQuant,
    'npu::npu_dynamic_quant': DynamicQuant,
    'npu::npu_dynamic_quant_asymmetric': DynamicQuantV2,
    'npu::npu_grouped_matmul': GroupedMatmul,
    'npu::npu_grouped_matmul_swiglu_quant_v2': GroupedMatmulSwigluQuantV2,
    'npu::npu_kv_quant_sparse_flash_attention': ("layout_query", KvQuantSparseFlashAttention),
    'npu::npu_mla_prolog_v3': ('query_norm_flag', MlaPrologV3),
    'npu::npu_moe_init_routing_v2': MoeInitRoutingV3,
    'npu::npu_moe_finalize_routing': MoeFinalizeRoutingV2,
    'npu::npu_moe_gating_top_k': MoeGatingTopK,
    'npu::npu_quant_matmul': QuantBatchMatmulV3,
    'npu::npu_quant_lightning_indexer': ("layout_query", QuantLightningIndexer),
    'npu::npu_rms_norm': RmsNorm,
    'npu::npu_rms_norm_dynamic_mx_quant': RmsNormDynamicMxQuant,
    'npu::npu_scatter_nd_update_': (0, ScatterNdUpdate),
    'npu::npu_swiglu': SwiGlu,
    'npu::npu_swiglu_mx_quant': SwigluMxQuant,
    'npu::npu_transpose_batchmatmul': TransposeBatchMatMul,
}

# Backward-compatible alias
_TORCH_CAPTURE = TORCH_CAPTURE
__all__ = ["TORCH_CAPTURE"]
