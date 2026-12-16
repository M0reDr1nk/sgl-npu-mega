"""GLM-5.3-Flash KPool and PoolKeyIndexer native operator wrappers."""

from functools import cache

import torch

from sgl_npu_mega.operators.native._helpers import a5_op, derive_op
from sgl_npu_mega.operators.native.gather_v2 import GatherV2
from sgl_npu_mega.operators.native.pool_key_indexer import pool_key_indexer
from . import cast_tensor
from .glm53_flash_native_contracts import Glm53FlashKVScatter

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


def update_glm53_flash_kpool_rows(capture, table, rows, valid, values, *, previous=None):
    previous = gather_glm53_flash_kpool_rows(capture, table, rows) if previous is None else previous
    if capture is None:
        return table.index_copy_(0, rows, torch.where(valid, values, previous))
    updates, = _Select.capture_inputs(capture, (valid, values, previous))
    return scatter_glm53_flash_kpool_rows(capture, table, rows, updates)
