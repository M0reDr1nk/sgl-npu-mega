"""GLM-5.3-Flash CANN capture contracts for projections, routing, KDA and KPool."""

import re
import struct
from functools import cache
from importlib.util import find_spec
from pathlib import Path

import torch
from bladert.graph.capture import UnsupportedNativeCapture

from sgl_npu_mega.operators.native._helpers import a5_op, derive_op
from sgl_npu_mega.operators.native.add import Add, AddIndex
from sgl_npu_mega.operators.native.argmax_v2 import ArgMaxV2, ArgMaxWithValue
from sgl_npu_mega.operators.native.gather_v2 import GatherV2
from sgl_npu_mega.operators.native.grouped_matmul import _GROUPED_MATMUL_MXFP8, GroupedMatmul
from sgl_npu_mega.operators.native.matmul_v3 import _COLMAJOR, _COLMAJOR_BASE, _ROUTER
from sgl_npu_mega.operators.native.moe_finalize_routing_v2 import MoeFinalizeRoutingV2
from sgl_npu_mega.operators.native.moe_gating_topk import MoeGatingTopK
from sgl_npu_mega.operators.native.moe_init_routing_v3 import _ROUTE_COUNTS
from sgl_npu_mega.operators.native.pool_key_indexer import pool_key_indexer
from sgl_npu_mega.operators.native.quant_batch_matmul_v3 import (
    _COLUMN_MATMUL,
    _ND_MATMUL,
    _NZ_MATMUL,
    _NZ_MATMUL_BF16,
    _SHARED_GATE_UP,
)
from sgl_npu_mega.operators.native.rms_norm import RmsNorm
from sgl_npu_mega.operators.native.toolkit import active_toolkit_root as _active_toolkit_root
from sgl_npu_mega.operators.native.toolkit import toolkit_op_supports
from sgl_npu_mega.operators.native.transpose_batch_matmul import _ATTRIBUTES, _TENSORS, TransposeBatchMatMul

from .glm53_flash_cache import cast_tensor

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

Glm53FlashFinalize = [derive_op(op, {"dimension_maximums": {"rows": 128}}) for op in MoeFinalizeRoutingV2]
_FINALIZE = Glm53FlashFinalize[0]
Glm53FlashFinalize.append(derive_op(_FINALIZE, {
    "attribute_values": dict(_FINALIZE.contract["attribute_values"], drop_pad_mode=(2,)),
    "tail_by_key": {"30022": "rowOfTailBlock", "40022": "rowOfTailBlock"},
}))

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


Glm53FlashRepeatStreams = a5_op("Tile", {
    "input_constants": {"multiples": [1, 4]}, "torch_parameter_aliases": {"repeats": "multiples"},
    "inputs": [["x", "bfloat16", ("rows", 4096)], ["multiples", "int64", (2,)]],
    "outputs": [["y", "bfloat16", ("rows", 16384)]],
}, coarse={"vector": "*"}, torch_attributes=())

_MeanStreams = a5_op("ReduceMean", {
    "input_constants": {"axes": [1]}, "torch_constant_inputs": ("axes",), "fixed_attributes": {"keep_dims": False},
    "inputs": [["x", "bfloat16", ("rows", 4, 4096)], ["axes", "int64", (1,)]],
    "outputs": [["y", "bfloat16", ("rows", 4096)]],
}, coarse={"vector": "*"}, torch_attributes=())


class Glm53FlashMeanStreams:
    def capture_torch(self, capture, function, args, kwargs):
        value = args[0] if args else kwargs["self"]
        dims = args[1] if len(args) > 1 else kwargs.get("dim")
        keepdim = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
        if dims is None or tuple(dims) not in ((1,), (-2,)) or keepdim or kwargs.get("dtype") is not None:
            raise UnsupportedNativeCapture(f"{function} does not match GLM-5.3-Flash's stream contraction")
        return _MeanStreams.capture_inputs(capture, (value,))[0]


# Keep the proven Cube limits and allow MIX only for fused KDA input projections.
_KDA_CUBE = derive_op(_COLMAJOR_BASE, {"dimension_maximums": {"row": 128}, "workspace_count": 0})
_KDA_MIX = derive_op(_KDA_CUBE, {
    "independent_cube": False, "allow_sync_all": True, "workspace_count": 1, "coarse_keys": {"mix": "*"},
})
_KDA_WIDTHS = (1024, 2048, 4096, 8192)
Glm53FlashVerifyMatMul = derive_op(_COLMAJOR, variants=(
    ({"inner": 4096, "column": 3336}, derive_op(_KDA_CUBE, core_num=27)),
    ({"inner": 4096, "column": (6416, 12576, 24896)}, derive_op(_KDA_CUBE, core_num=32)),
    ({"inner": 4096, "column": (3336, 6416, 12576, 24896)}, _KDA_MIX),
    ({"inner": 128, "column": _KDA_WIDTHS}, derive_op(_KDA_CUBE, core_num=36)),
    ({"inner": _KDA_WIDTHS, "column": 4096}, derive_op(_KDA_CUBE, core_num=36)),
    *_COLMAJOR.variants,
))


_BIAS_MATRIX = ("rows", "columns")
_BIAS = {
    dt: a5_op("Add", {
        "torch_parameter_aliases": {"self": "x1", "other": "x2"}, "torch_defaults": {"alpha": 1},
        "inputs": [["x1", dt, _BIAS_MATRIX], ["x2", dt, ("columns",)]], "outputs": [["y", dt, _BIAS_MATRIX]],
    }, coarse={"vector": "*"}, torch_attributes=())
    for dt in ("bfloat16", "float32")
}
_NATIVE_ADD = {"bfloat16": Add, **{dt: derive_op(op, {"dimension_maximums": {"row": 128}}) for dt, op in AddIndex.items()}}


class Glm53FlashVerifyAdd:
    """Record row-broadcast bias Add in Verify static graphs."""

    def capture_torch(self, capture, function, args, kwargs):
        value = args[0] if args else kwargs["self"]
        bias = args[1] if len(args) > 1 else kwargs["other"]
        dtype = str(value.dtype).split(".")[-1]
        if (
            (value.ndim == 2 or (value.ndim == 3 and value.shape[1] == 1)) and bias.ndim == 1
            and value.shape[-1] == bias.shape[0] and value.device.type == "npu" and bias.device == value.device
            and value.is_contiguous() and bias.is_contiguous() and kwargs.get("alpha", 1) == 1
            and value.dtype == bias.dtype and value.dtype in (torch.bfloat16, torch.float32)
        ):
            orig = value.shape if value.ndim == 3 else None
            if orig is not None:
                value = value.view(orig[0], orig[-1])
            res = _BIAS[dtype].capture_torch(capture, function, (value, bias), {})
            return res.view(orig) if orig is not None else res
        if (native := _NATIVE_ADD.get(dtype)) is None:
            raise UnsupportedNativeCapture(f"GLM-5.3-Flash Verify cannot record {function} for {tuple(value.shape)}/{value.dtype} + {tuple(bias.shape)}/{bias.dtype}")
        return native.capture_torch(capture, function, args, kwargs)


_VEC72 = tuple(range(1, 73))
_SUPPORTED_SPLITS = {
    256: (128, 128), 2048: (1536, 512), 3072: (1024, 1024, 1024), 3336: (3072, 8, 128, 128),
    6144: (2048, 2048, 2048), 6416: (6144, 16, 128, 128), 12288: (4096, 4096, 4096),
    12576: (12288, 32, 128, 128), 24576: (8192, 8192, 8192), 24896: (24576, 64, 128, 128),
}


class Glm53FlashVerifySplit:
    """Record independent CANN Slice outputs with zero storage offsets."""

    def __init__(self):
        self._operators = {}

    def _slice_operator(self, rows, offset, width, total_width):
        key = rows, total_width, offset, width
        if key not in self._operators:
            self._operators[key] = a5_op("Slice", {
                "coarse_keys": {"vector": {k: _VEC72 for k in ("101", "150", "400")}},
                "input_constants": {"offsets": [0, offset], "size": [rows, width]},
                "inputs": [["x", "bfloat16", (rows, total_width)], ["offsets", "int64", (2,)], ["size", "int64", (2,)]],
                "outputs": [["y", "bfloat16", (rows, width)]],
            }, torch_attributes=())
        return self._operators[key]

    def split_slices(self, capture, value, split_sizes):
        total = value.shape[1] if value.ndim == 2 else None
        expected = _SUPPORTED_SPLITS.get(total)
        if (
            expected is None or value.device.type != "npu" or value.dtype != torch.bfloat16
            or not (1 <= value.shape[0] <= 128) or not value.is_contiguous() or tuple(split_sizes) != expected
        ):
            return None
        return self._cann_slices(capture, value, expected)

    def _cann_slices(self, capture, value, expected):
        rows, total = value.shape
        outputs, offset = [], 0
        for width in expected:
            outputs.append(self._slice_operator(rows, offset, width, total).capture_inputs(capture, (value,))[0])
            offset += width
        return tuple(outputs)

    def capture_torch(self, capture, function, args, kwargs):
        value = args[0] if args else kwargs["self"]
        split_sizes = args[1] if len(args) > 1 else kwargs["split_size"]
        dim = args[2] if len(args) > 2 else kwargs.get("dim", 0)
        if dim in (-1, 1) and (parts := self.split_slices(capture, value, split_sizes)) is not None:
            return tuple(part.detach() for part in parts)
        return function(*args, **kwargs)


_SHARED_SPLITTER = Glm53FlashVerifySplit()

# The default tiled ConcatD assumes equal widths. Draft packs unequal widths.
_Top1Concat = a5_op("ConcatD", {
    "fixed_attributes": {"concat_dim": 1}, "dimension_sums": {"total": ("values", "words")},
    "input_tensor_list": "x", "input_tensor_list_count": "N", "workspace_count": 1,
    "inputs": [["left", "bfloat16", (1, "values")], ["right", "bfloat16", (1, "words")]],
    "outputs": [["y", "bfloat16", (1, "total")]],
}, coarse={"vector": "*"}, torch_attributes=("concat_dim", "N"))


def record_draft_top1_gather(capture, values, indices, gather, tp_size):
    """Unpack rank-major BF16 words into independent zero-offset outputs."""
    widths = (values.shape[1], indices.shape[1])
    packed, = _Top1Concat.capture_inputs(capture, (values, indices))
    gathered = gather(packed).view(tp_size, sum(widths))
    return _SHARED_SPLITTER._cann_slices(capture, gathered, widths)


def record_glm53_flash_verify_split(capture, value, split_sizes):
    """Record independent split outputs so each output has _base=None."""
    if capture is not None and (parts := _SHARED_SPLITTER.split_slices(capture, value, split_sizes)) is not None:
        return parts
    total = sum(split_sizes)
    source = value[:, :total] if value.ndim == 2 and total < value.shape[1] else value
    return tuple(part.contiguous() for part in torch.split(source, split_sizes, dim=-1))


_CHANNELS = ("rows", 128)
_SIGMOID_BF16 = a5_op("Sigmoid", {
    "inputs": [["x", "bfloat16", _CHANNELS]], "outputs": [["y", "bfloat16", _CHANNELS]],
}, coarse={"vector": "*"}, torch_attributes=())
_MUL_BF16 = a5_op("Mul", {
    "inputs": [["x1", "bfloat16", _CHANNELS], ["x2", "bfloat16", _CHANNELS]],
    "outputs": [["y", "bfloat16", _CHANNELS]],
}, coarse={"vector": "*"}, torch_attributes=())


def try_record_glm53_flash_kda_chain(capture, qkv, beta, gate, g, weight, norm, params, metadata, conv, state, *, temporal=None):
    """Lazy registration keeps native-only installs and other graphs independent of the payload."""
    from sgl_npu_mega.operators.ascendc.kda_conv_recurrent_onorm import try_kda_conv_recurrent_onorm

    return try_kda_conv_recurrent_onorm(
        capture, qkv, beta, gate, g, weight, norm, params[0], params[1], metadata.conv_slots,
        metadata.accepted, metadata.bounds, metadata.indices, metadata.invalid, conv, state,
        source=None if temporal is None else (temporal, metadata.source),
    )


def record_glm53_flash_kda_onorm(capture, x, gate, weight):
    """Record BF16 3-node KDA o_norm (RmsNorm -> Sigmoid -> Mul) during whole-graph capture."""
    if weight.dtype != torch.bfloat16:
        raise UnsupportedNativeCapture("GLM-5.3-Flash KDA o_norm requires BF16 weight")
    normed = RmsNorm.capture_inputs(capture, (x.reshape(-1, 128), weight), attributes={"epsilon": 1e-5})[0]
    activated = _SIGMOID_BF16.capture_inputs(capture, (gate.reshape(-1, 128),))[0]
    return _MUL_BF16.capture_inputs(capture, (normed, activated))[0].view_as(x)


_WRAPPER = re.compile(
    r'(?m)^#undef __global__\n#define __global__ inline\n'
    r'#include "([^\n"]+)/causal_conv1d\.cpp"\n#include "kernel_common\.h"\n'
    r'#undef __global__\n#if ASCENDC_CPU_DEBUG\n#define __global__\n#else\n'
    r'#define __global__ __attribute__\(\(cce_kernel\)\)\n#endif\n'
)
_GM_ARGUMENTS = ("x_in__", "weight_in__", "conv_states_in__", "query_start_loc_in__", "cache_indices_in__", "num_accepted_tokens_in__", "y_out_", "conv_states_out_", "workspace")
_TILING_SIZES = (2248, 2256)


def adapt_gm_tiling_call(request, _sources, sdk_source, helper, parameters, args, *, engine, mixed, system, workspace):
    """Validate the SglCausalConv1d static adapter ABI and emit an explicit GM tiling template call."""
    if (
        request["op_type"] != "SglCausalConv1d" or engine != "vec" or mixed or system
        or request.get("resident_vector_sync") or len(workspace) != 1
        or request.get("argument_indices") != [0, 1, 2, 3, 4, 5, 7, 8] or request.get("workspace_start") != 9
    ):
        raise NotImplementedError("Unsupported SglCausalConv1d static adapter ABI")
    wrapper = _WRAPPER.search(sdk_source)
    if wrapper is None or helper != "ascendc_auto_gen_sgl_causal_conv1d_kernel" or tuple(p.split()[-1] for p in parameters) != _GM_ARGUMENTS or len(args) != len(_GM_ARGUMENTS):
        raise NotImplementedError("Unsupported SglCausalConv1d SDK entry layout")
    x, weight, _state, query, indices, accepted, y, state_ref, _ws = args
    tiling = "reinterpret_cast<const __gm__ CausalConv1dTilingData *>(args[6])"
    operands = (x, weight, "nullptr", state_ref, query, indices, "nullptr", accepted, y, "nullptr", tiling)
    return wrapper[0].replace('/causal_conv1d.cpp"', '/causal_conv1d_update.h"'), f"NsCausalConv1d::RunCausalConv1dUpdate<bfloat16_t>({', '.join(operands)});"


def extract_gm_tiling_bytes(header, request, _blocks=None):
    """Extract and validate the SglCausalConv1d BF16 update tiling payload (2248B or 2256B)."""
    x, weight, state, bias, query, indices, initial, accepted = request["inputs"]
    output, state_ref = request["outputs"]
    if (
        request["op_type"] != "SglCausalConv1d" or request["attributes"] != dict(activation_mode=1, pad_slot_id=-1, run_mode=1)
        or bias is not None or initial is not None
        or [t["dtype"] for t in (x, weight, state, query, indices, accepted)] != ["bfloat16", "bfloat16", "bfloat16", "int64", "int64", "int32"]
    ):
        raise NotImplementedError("SglCausalConv1d requires packed BF16 Verify update")
    (tokens, channels), (slots, history, state_ch), (batch,) = x["shape"], state["shape"], indices["shape"]
    if (
        tokens <= 0 or batch <= 0 or tokens % batch or history != tokens // batch + 2
        or weight["shape"] != [4, channels] or state_ch != channels or query["shape"] != [batch + 1] or accepted["shape"] != [batch]
        or (output["shape"], output["dtype"]) != (x["shape"], x["dtype"]) or (state_ref["shape"], state_ref["dtype"]) != (state["shape"], state["dtype"])
    ):
        raise NotImplementedError("SglCausalConv1d requires consistent token and mutable state geometry")
    try:
        arrays = {bytes(map(int, lit.rstrip().rstrip(",").split(","))) for lit in re.findall(r'\[(?:2248|2256)\]\s*=\s*\{([\d,\s]+)\}', header)}
    except ValueError as exc:
        raise NotImplementedError("Invalid SglCausalConv1d tiling bytes") from exc
    if len(arrays) != 1 or len(raw := next(iter(arrays))) not in _TILING_SIZES:
        raise NotImplementedError("Invalid or ambiguous SglCausalConv1d tiling bytes")
    v = struct.unpack(f"<{len(raw) // 8}q", raw)
    expected = {0: channels, 1: tokens, 3: 0, 4: 4, 5: history, 6: slots, 7: batch, 8: 1, 9: -1, 10: 0, 13: 1, 14: 1, 15: 0, 276: 0, 277: 0, 278: 1, 279: 3}
    if len(v) > 281:
        expected[281] = 0
    if any(v[i] != val for i, val in expected.items()):
        raise NotImplementedError("SDK tiling does not match SglCausalConv1d BF16 update geometry")
    return raw


@cache
def _operator(channels=3072):
    if channels not in (3072, 6144, 12288, 24576):
        raise UnsupportedNativeCapture(f"Unsupported GLM-5.3-Flash causal update width {channels}")
    package = find_spec("sgl_kernel_npu")
    if package is None or package.origin is None:
        raise UnsupportedNativeCapture("GLM-5.3-Flash causal update needs the official sgl-kernel-npu wheel")
    vendor, namespace = Path(package.origin).parent / "_cann/vendors/sgl_kernel_npu", "sgl_kernel_npu_impl"
    source = vendor / f"op_impl/ai_core/tbe/{namespace}/dynamic/mamba/causal_conv1d/op_kernel"
    if not all((source / n).is_file() for n in ("causal_conv1d.cpp", "causal_conv1d_update.h", "causal_conv1d_tiling_data.h")):
        raise UnsupportedNativeCapture("GLM-5.3-Flash causal update needs complete vendor sources")
    tracked = tuple(p.relative_to(vendor).as_posix() for p in sorted(source.rglob("*")) if p.is_file())
    return a5_op("SglCausalConv1d", {
        "gm_tiling_adapter": {"module": __name__, "argument_indices": [0, 1, 2, 3, 4, 5, 7, 8], "workspace_start": 9, "drop_workspace": True},
        "workspace_count": 0,
        "dimension_maximums": {"tokens": 128, "batch": 16, "history": 10}, "omitted_optional_inputs": ("bias", "has_initial_state"),
        "input_storage_formats": {"conv_states": ("ND", "NCHW")}, "torch_output_aliases": {1: 2}, "torch_output_order": (0,),
        "attribute_values": {"activation_mode": (1,), "pad_slot_id": (-1,), "run_mode": (1,)},
        "inputs": [["x", "bfloat16", ("tokens", channels)], ["weight", "bfloat16", (4, channels)], ["conv_states", "bfloat16", ("slots", "history", channels)],
                   ["query_start_loc", "int64", ("query_boundaries",)], ["cache_indices", "int64", ("batch",)], ["num_accepted_tokens", "int32", ("batch",)]],
        "outputs": [["y", "bfloat16", ("tokens", channels)], ["conv_states_ref", "bfloat16", ("slots", "history", channels)]],
    }, coarse={"vector": "*"}, torch_attributes=("activation_mode", "pad_slot_id", "run_mode"), vendor_opp=(vendor, namespace, tracked))


def record_glm53_flash_causal_conv(capture, x, weight, conv_states, query_start, cache_indices, accepted):
    return _operator(x.shape[-1]).capture_inputs(capture, (x, weight, conv_states, query_start, cache_indices, accepted), attributes={"activation_mode": 1, "pad_slot_id": -1, "run_mode": 1})[0]


_FUSED_RECURRENT_KDA_ATTRS = ("use_qk_l2norm_in_kernel", "use_gate_in_kernel", "use_beta_sigmoid_in_kernel", "safe_gate", "lower_bound", "state_v_first")
_FUSED_RECURRENT_KDA_INPUTS = ("A_log", "dt_bias")


def _toolkit_supports_fused_recurrent_kda(toolkit_path: str) -> bool:
    return toolkit_op_supports(toolkit_path, "RecurrentKda", attrs=_FUSED_RECURRENT_KDA_ATTRS, inputs=_FUSED_RECURRENT_KDA_INPUTS)


_ACTIVATIONS, _RECURRENT_KDA_STATE_SPEC = ("tokens", "heads", 128), ("slots", "heads", 128, 128)
_RecurrentKdaFused = a5_op("RecurrentKda", {
    # Isolate to built-in CANN OPP to avoid tiling ABI mismatch with fla_npu vendor OPP's RecurrentKda.
    "builtin_opp_only": True,
    "dimension_minimums": {"heads": 8}, "dimension_maximums": {"tokens": 128, "boundaries": 17, "heads": 64}, "dimension_multiples": {"heads": ("head_groups", 8)},
    "fixed_attributes": {
        "layout": "TND", "output_final_state": False, "inplace_final_state": True,
        "use_qk_l2norm_in_kernel": True, "use_gate_in_kernel": True, "use_beta_sigmoid_in_kernel": True,
        "allow_neg_eigval": False, "safe_gate": True, "lower_bound": -5.0, "state_v_first": True,
    },
    "omitted_optional_inputs": ("num_accepted_tokens",), "empty_sdk_slots": ("final_state",),
    "torch_output_aliases": {1: 5}, "torch_output_order": (0,), "torch_unused_sdk_outputs": (2,),
    "input_layouts": {"initial_state": ("ND", _RECURRENT_KDA_STATE_SPEC)},
    "inputs": [
        ["query", "bfloat16", _ACTIVATIONS], ["key", "bfloat16", _ACTIVATIONS], ["value", "bfloat16", _ACTIVATIONS], ["gate", "bfloat16", _ACTIVATIONS],
        # Pass FP32 beta (row stride 8 floats) so betaInUb (64 floats) fits all 8 MTP rows without UB overrun.
        ["beta", "float32", ("tokens", "heads")], ["initial_state", "float32", _RECURRENT_KDA_STATE_SPEC],
        ["cu_seqlens", "int32", ("boundaries",)], ["ssm_state_indices", "int32", ("tokens",)],
        ["A_log", "float32", ("heads",)], ["dt_bias", "float32", ("bias_width",)],
    ],
    "outputs": [["attn_out", "bfloat16", _ACTIVATIONS], ["initial_state_ref", "float32", _RECURRENT_KDA_STATE_SPEC], ["final_state", "float32", (0,)]],
}, coarse={"vector": "*"}, torch_attributes=("scale",))


def record_glm53_flash_recurrent_kda_fused(capture, query, key, value, gate, beta, scratch, bounds, slots, a_log, dt_bias):
    """Run Q/K L2Norm, safe_gate, and beta Sigmoid inside built-in RecurrentKda."""
    toolkit = _active_toolkit_root()
    if not _toolkit_supports_fused_recurrent_kda(toolkit):
        raise UnsupportedNativeCapture(f"RecurrentKda in CANN toolkit ({toolkit}) does not support in-kernel fusion attributes")
    beta_fp32 = cast_tensor(beta, torch.float32)
    try:
        return _RecurrentKdaFused.capture_inputs(capture, (query, key, value, gate, beta_fp32, scratch, bounds, slots, a_log, dt_bias), attributes={"scale": 128 ** -0.5})[0]
    except RuntimeError as exc:
        if "CANN compile failed" in str(exc) or "tiling" in str(exc).lower():
            raise UnsupportedNativeCapture(f"Fused GLM-5.3-Flash RecurrentKda compilation is incompatible with the current CANN toolkit: {exc}") from exc
        raise


_INDICES, _MATRIX, _ROWS, _POOL3D = ("rows", 2051), ("pools", 128), ("rows", 128), (4, "pools", 128)


def record_glm53_flash_pool_key_indexer(capture, query, keys, weights, tails, ends, lengths, pages):
    return pool_key_indexer(query.shape[0], ends.shape[0]).capture_inputs(
        capture, (query, keys, weights, tails, ends, lengths, pages),
        attributes={"topk": 2048, "pool_size": 4, "layout_q": "TND", "layout_k": "PA_BBND", "mask_mode": 3, "quant_mode": -1, "return_value": False},
    )[0]


_ConcatSentinel = a5_op("ConcatD", {
    "fixed_attributes": {"concat_dim": 0}, "dimension_sums": {"safe_rows": ("rows", "sentinel_rows")},
    "input_tensor_list": "x", "input_tensor_list_count": "N", "dimension_maximums": {"sentinel_rows": 1},
    "inputs": [["query", "bfloat16", ("rows", "columns")], ["zero", "bfloat16", ("sentinel_rows", "columns")]],
    "outputs": [["y", "bfloat16", ("safe_rows", "columns")]],
}, coarse={"vector": "*"}, torch_attributes=("concat_dim", "N"))
_Pack = a5_op("SelectV2", {
    "inputs": [["condition", "bool", _INDICES], ["x1", "int32", _INDICES], ["x2", "int32", _INDICES]],
    "outputs": [["y", "int32", _INDICES]],
}, coarse={"vector": "*"}, torch_attributes=())


def record_glm53_flash_kpool_read(capture, query, weights, keys, state, *, query_zero, weights_zero):
    safe_q, = _ConcatSentinel.capture_inputs(capture, (query.flatten(1), query_zero))
    safe_w, = _ConcatSentinel.capture_inputs(capture, (weights, weights_zero))
    idx = record_glm53_flash_pool_key_indexer(capture, safe_q.view(-1, 32, 128), keys, safe_w, state.tails, state.ends, state.lengths, state.pages)
    return _Pack.capture_inputs(capture, (state.keep_history, idx[:query.shape[0]], state.replacement))[0]


def _fp32_op(name, inputs, out=_MATRIX, *, extra=None):
    return a5_op(name, {"inputs": inputs, "outputs": [["y", "float32", out]], **(extra or {})}, coarse={"vector": "*"}, torch_attributes=())


_BINARY = {n: _fp32_op(n, [["x1", "float32", _MATRIX], ["x2", "float32", _MATRIX]]) for n in ("Maximum", "Add", "Sub", "Mul", "Div")}
_ADD_APE = _fp32_op("Add", [["x1", "float32", _MATRIX], ["x2", "float32", (1, 128)]])
_EXP = _fp32_op("Exp", [["x", "float32", _MATRIX]])
_ADD_3D = _fp32_op("Add", [["x1", "float32", _POOL3D], ["x2", "float32", (4, 1, 128)]], out=_POOL3D)
_SOFTMAX_3D = _fp32_op("SoftmaxV2", [["x", "float32", _POOL3D]], out=_POOL3D, extra={"fixed_attributes": {"axes": [0], "half_to_float": False}})
_MUL_3D = _fp32_op("Mul", [["x1", "float32", _POOL3D], ["x2", "float32", _POOL3D]], out=_POOL3D)
_REDUCE_SUM_3D = _fp32_op("ReduceSum", [["x", "float32", _POOL3D], ["axes", "int64", (1,)]], extra={"input_constants": {"axes": [0]}, "fixed_attributes": {"keep_dims": False, "noop_with_empty_axes": True}})


def record_glm53_flash_kpool_softmax_pool(capture, keys, scores, ape_3d):
    """Record 7-node native FP32 SoftmaxV2 + ReduceSum KPool reduction for shape (4, pools, 128)."""
    pools = scores.shape[1]
    kf = record_glm53_flash_kpool_cast(capture, keys.flatten(0, 1), to_fp32=True).view(4, pools, 128)
    sf = record_glm53_flash_kpool_cast(capture, scores.flatten(0, 1), to_fp32=True).view(4, pools, 128)
    shifted, = _ADD_3D.capture_inputs(capture, (sf, ape_3d))
    weights, = _SOFTMAX_3D.capture_inputs(capture, (shifted,))
    weighted, = _MUL_3D.capture_inputs(capture, (kf, weights))
    summed, = _REDUCE_SUM_3D.capture_inputs(capture, (weighted,))
    return record_glm53_flash_kpool_cast(capture, summed, to_fp32=False)


def record_glm53_flash_kpool_binary(capture, name, left, right):
    return (_ADD_APE if name == "Add" and left.shape[0] != right.shape[0] else _BINARY[name]).capture_inputs(capture, (left, right))[0]


def record_glm53_flash_kpool_exp(capture, value):
    return _EXP.capture_inputs(capture, (value,))[0]


def record_glm53_flash_kpool_cast(capture, value, *, to_fp32):
    return cast_tensor(value, torch.float32 if to_fp32 else torch.bfloat16)


@cache
def _kpool_row_slice_op(total_rows, start, count, cols, dtype):
    return a5_op("Slice", {
        "input_constants": {"offsets": [start, 0], "size": [count, cols]},
        "inputs": [["x", dtype, (total_rows, cols)], ["offsets", "int64", (2,)], ["size", "int64", (2,)]],
        "outputs": [["y", dtype, (count, cols)]],
    }, coarse={"vector": "*"}, torch_attributes=())


def slice_glm53_flash_kpool_rows(capture, tensor, start, count):
    if capture is None:
        return tensor[start:start + count]
    if start == 0 and count == tensor.shape[0]:
        return tensor
    dtype = "bfloat16" if tensor.dtype == torch.bfloat16 else "float32"
    return _kpool_row_slice_op(tensor.shape[0], start, count, tensor.shape[1], dtype).capture_inputs(capture, (tensor,))[0]


# A dense layer view can retain its parent cache's NCHW or NCDHW storage format.
_CACHE_GATHER = derive_op(GatherV2["int64"], {"input_layouts": {"x": ("ND", ["vocab", "width"])}})
_Select = a5_op("SelectV2", {
    "inputs": [["condition", "bool", ("rows", 1)], ["x1", "bfloat16", _ROWS], ["x2", "bfloat16", _ROWS]], "outputs": [["y", "bfloat16", _ROWS]],
}, coarse={"vector": "*"}, torch_attributes=())


def gather_glm53_flash_kpool_rows(capture, table, rows):
    return table.index_select(0, rows) if capture is None else _CACHE_GATHER.capture_inputs(capture, (table, rows))[0]


def scatter_glm53_flash_kpool_rows(capture, table, rows, values):
    if capture is None:
        return table.index_copy_(0, rows, values)
    result, = Glm53FlashKVScatter.capture_inputs(capture, (table.unsqueeze(1), rows[:, None], values.unsqueeze(1)))
    return result.view_as(table)


def try_record_dsa_masked_scatter(capture, table, rows, valid, values, *, protect_zero=False):
    from .glm53_flash_compat import dsa_masked_scatter_enabled

    if capture is None or not dsa_masked_scatter_enabled():
        return None
    from sgl_npu_mega.operators.ascendc.dsa_masked_scatter import try_dsa_masked_scatter

    return try_dsa_masked_scatter(capture, table, rows, valid, values, protect_zero=protect_zero)


def update_glm53_flash_kpool_rows(capture, table, rows, valid, values, *, previous=None):
    if (written := try_record_dsa_masked_scatter(capture, table, rows, valid, values)) is not None:
        return written
    previous = gather_glm53_flash_kpool_rows(capture, table, rows) if previous is None else previous
    if capture is None:
        return table.index_copy_(0, rows, torch.where(valid, values, previous))
    updates, = _Select.capture_inputs(capture, (valid, values, previous))
    return scatter_glm53_flash_kpool_rows(capture, table, rows, updates)
