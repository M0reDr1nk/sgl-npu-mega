"""GLM-5.3-Flash variants of shared A5 native contracts."""

from sgl_npu_mega.operators.native._helpers import a5_op, derive_op
from sgl_npu_mega.operators.native.argmax_v2 import ArgMaxV2, ArgMaxWithValue
from sgl_npu_mega.operators.native.grouped_matmul import GroupedMatmul, _GROUPED_MATMUL_MXFP8
from sgl_npu_mega.operators.native.matmul_v3 import _COLMAJOR_BASE, _ROUTER
from sgl_npu_mega.operators.native.moe_finalize_routing_v2 import MoeFinalizeRoutingV2
from sgl_npu_mega.operators.native.moe_gating_topk import MoeGatingTopK
from sgl_npu_mega.operators.native.moe_init_routing_v3 import _ROUTE_COUNTS
from sgl_npu_mega.operators.native.quant_batch_matmul_v3 import (
    _COLUMN_MATMUL, _ND_MATMUL, _NZ_MATMUL, _NZ_MATMUL_BF16, _SHARED_GATE_UP,
)
from sgl_npu_mega.operators.native.transpose_batch_matmul import TransposeBatchMatMul, _ATTRIBUTES, _TENSORS

# Preserve the Flash vocabulary and shared-expert scheduling windows.
_SMALL_ARGMAX = derive_op(ArgMaxV2, {"dimension_maximums": {"rows": 128, "width": 16}}, core_num=None)
_FLASH_ARGMAX = derive_op(ArgMaxV2, variants=(({"rows": range(1, 129), "width": (2, 4, 8)}, _SMALL_ARGMAX),))
_MAX_SHARD = derive_op(ArgMaxWithValue, {"dimension_maximums": {"rows": 128, "width": 19360}}, variants=())
_FLASH_MAX = derive_op(_MAX_SHARD, variants=(
    ({"rows": range(1, 65), "width": 19360}, derive_op(_MAX_SHARD, core_num="rows")),
    ({"rows": range(65, 129), "width": 19360}, derive_op(_MAX_SHARD, core_num=None)),
))
_FLASH_ND_MATMUL = derive_op(_ND_MATMUL, variants=(
    *_ND_MATMUL.variants,
    ({"row": range(1, 49), "inner": 256, "column": 4096}, _COLUMN_MATMUL),
    ({"row": range(1, 49), "inner": 4096, "column": 512}, _SHARED_GATE_UP),
))
Glm53FlashQuantBatchMatmulV3 = [_FLASH_ND_MATMUL, _NZ_MATMUL, _NZ_MATMUL_BF16]


def glm53_flash_default_native_ops():
    return {"aten::argmax": _FLASH_ARGMAX, "aten::max.dim": _FLASH_MAX, "npu::npu_quant_matmul": Glm53FlashQuantBatchMatmulV3}


# KPool and MLA both update a single vector per INT64 physical slot.
Glm53FlashKVScatter = a5_op("ScatterNdUpdate", {
    "dimension_maximums": {"rows": 128}, "workspace_count": 1,
    "fixed_attributes": {"use_locking": False}, "torch_parameter_aliases": {"input": "var"},
    "torch_output_aliases": {0: 0}, "input_layouts": {"var": ("ND", ("slots", 1, "width"))},
    "inputs": [["var", "bfloat16", ("slots", 1, "width")], ["indices", "int64", ("rows", 1)],
               ["updates", "bfloat16", ("rows", 1, "width")]],
    "outputs": [["var_out", "bfloat16", ("slots", 1, "width")]],
}, coarse={"vector": "*"}, torch_attributes=("use_locking",))

_ABSORB_K = a5_op("TransposeBatchMatMul", {
    **_TENSORS, "dimension_maximums": {"row": 128},
    "attribute_values": dict(_TENSORS["attribute_values"], perm_x2=([0, 2, 1],)),
    "inputs": [_TENSORS["inputs"][0], ["x2", "bfloat16", ["head", "column", "inner"]]],
}, coarse={"cube": "*"}, torch_attributes=_ATTRIBUTES)
Glm53FlashHeadMatMul = [TransposeBatchMatMul, _ABSORB_K]


def _projection(inner, columns, *, dtype="bfloat16", max_rows=128, cores=None, mix=False, mix_cores=None):
    # Try independent Cube before a workspace-backed MIX kernel.
    cube = derive_op(_COLMAJOR_BASE, {
        "inputs": [["x1", dtype, ["row", inner]], ["x2", dtype, [columns, inner]]],
        "outputs": [["y", dtype, ["row", columns]]],
        "dimension_maximums": {"row": max_rows}, "workspace_count": 0,
    }, core_num=cores)
    if not mix:
        return cube
    mixed = derive_op(cube, {
        "coarse_keys": {"mix": "*"}, "independent_cube": False, "allow_sync_all": True, "workspace_count": 1,
    }, core_num=mix_cores)
    variants = (({}, cube),) if mix_cores is None else (({}, cube), ({"row": range(1, 129)}, derive_op(mixed, core_num=None)))
    return derive_op(mixed, variants=variants)


Glm53FlashDraftPrefixMatMul = _projection(8192, 4096, max_rows=16, cores=28, mix=True)
Glm53FlashDraftBF16MatMul = [
    _projection(4096, c, max_rows=16, cores=cores, mix=True)
    for c, cores in ((2048, 28), (1536, 24), (512, 16), (4096, None))
]
Glm53FlashDraftVocabMatMul = [_projection(4096, col, cores=32) for col in (19360, 38720, 77440, 154880)]
_FLASH_ROUTER = derive_op(_ROUTER, {
    "inputs": [["x1", "bfloat16", ["row", 4096]], ["x2", "bfloat16", [288, 4096]]],
    "outputs": [["y", "float32", ["row", 288]]],
    "dimension_maximums": {"row": 128},
})
_ROUTER_CUBE = derive_op(_FLASH_ROUTER, {
    "coarse_keys": {"cube": "*"}, "workspace_count": 0, "allow_sync_all": False,
}, core_num=18)
Glm53FlashRouterMatMul = [
    derive_op(_FLASH_ROUTER, variants=(({}, _ROUTER_CUBE),)),
    _projection(4096, 288, cores=18, mix=True),
    _projection(4096, 288, dtype="float32", cores=18, mix=True),
]
Glm53FlashDraftIndexerQueryMatMul = _projection(1536, 4096)
Glm53FlashDraftIndexerSmallMatMul = (
    _projection(4096, 128, cores=8, mix=True, mix_cores=32),
    _projection(4096, 256, cores=16, mix=True, mix_cores=32),
    _projection(4096, 32, dtype="float32", cores=16, mix=True, mix_cores=32),
)

# Keep logical NZ layout separate from the packed SDK weight dimensions.
_NZ_EXPERTS = derive_op(_GROUPED_MATMUL_MXFP8, {
    "dimension_divisors": {"k64": ("inner", 64), "k32": ("inner", 32), "n16": ("columns", 16)},
    "attribute_values": dict(_GROUPED_MATMUL_MXFP8.contract["attribute_values"], group_list_type=(1,)),
    "input_layouts": {**_GROUPED_MATMUL_MXFP8.contract["input_layouts"], "weight": ("FRACTAL_NZ", ["experts", "columns", "inner"])},
    "inputs": [_GROUPED_MATMUL_MXFP8.contract["inputs"][0],
               ["weight", "float8_e4m3fn", ["experts", "k32", "n16", 16, 32]],
               *_GROUPED_MATMUL_MXFP8.contract["inputs"][2:]],
})
Glm53FlashGroupedMatmul = [_NZ_EXPERTS, *GroupedMatmul]

_FINALIZE = MoeFinalizeRoutingV2[0]
Glm53FlashFinalize = [*MoeFinalizeRoutingV2, derive_op(_FINALIZE, {
    "attribute_values": dict(_FINALIZE.contract["attribute_values"], drop_pad_mode=(2,)),
    "tail_by_key": {"30022": "rowOfTailBlock", "40022": "rowOfTailBlock"},
})]

# Both grouped (one group) and ungrouped routing use the same row partition.
# Group selection and renorm are Torch attributes, not additional tiling fields.
Glm53FlashMoeGatingTopK = derive_op(MoeGatingTopK, {
    "dimension_maximums": {"rows": 128},
    "attribute_values": dict(MoeGatingTopK.contract["attribute_values"], group_select_mode=(0, 1), renorm=(0,)),
    "tiling_checks": dict(MoeGatingTopK.contract["tiling_checks"], expertCount=288),
    "inputs": [["x", "float32", ["rows", 288]], ["bias", "float32", [288]]],
    "outputs": [*MoeGatingTopK.contract["outputs"][:2], ["out", "float32", ["rows", 288]]],
})

# The caller passes active_num=topk_ids.numel(). The shared contract binds routes=tokens*8.
Glm53FlashRoute = derive_op(_ROUTE_COUNTS, {
    "coarse_keys": {"vector": "*"}, "dimension_maximums": {"tokens": 128},
    "attribute_values": dict(_ROUTE_COUNTS.contract["attribute_values"], expert_num=(288,), active_expert_range=([0, 288],)),
    "inputs": [["x", "bfloat16", ["tokens", 4096]], ["expert_idx", "int32", ["tokens", 8]]],
    "outputs": [["expanded_x", "float8_e4m3fn", ["routes", 4096]], ["expanded_row_idx", "int32", ["routes"]],
                ["expert_tokens_count_or_cumsum", "int64", [288]], ["expanded_scale", "float8_e8m0", ["routes", 128]]],
}, reuse_workspace=True)

# Torch passes ScalarType::Float8_e4m3fn as an int and E8M0 in packed byte storage.
Glm53FlashPreQuantRoute = derive_op(Glm53FlashRoute, {
    "attribute_values": dict(Glm53FlashRoute.contract["attribute_values"], quant_mode=(-1,)),
    "torch_defaults": {"x_dtype": 24}, "omitted_optional_inputs": ("offset",),
    "input_storage_dtypes": {"scale": "uint8"},
    "inputs": [["x", "float8_e4m3fn", ["tokens", 4096]], Glm53FlashRoute.contract["inputs"][1],
               ["scale", "float8_e8m0", ["tokens", 64, 2]]],
    "outputs": [*Glm53FlashRoute.contract["outputs"][:3], ["expanded_scale", "float8_e8m0", ["routes", 64, 2]]],
})
