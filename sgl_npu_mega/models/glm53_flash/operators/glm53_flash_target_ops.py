"""GLM-5.3-Flash Verify native operator wrappers (mHC streams, KDA projections, Add, Split)."""

import torch
from bladert.graph.capture import UnsupportedNativeCapture

from sgl_npu_mega.operators.native.add import Add, AddIndex
from sgl_npu_mega.operators.native._helpers import a5_op as _tiled, derive_op
from sgl_npu_mega.operators.native.matmul_v3 import _COLMAJOR, _COLMAJOR_BASE


Glm53FlashRepeatStreams = _tiled("Tile", {
    "input_constants": {"multiples": [1, 4]}, "torch_parameter_aliases": {"repeats": "multiples"},
    "inputs": [["x", "bfloat16", ("rows", 4096)], ["multiples", "int64", (2,)]],
    "outputs": [["y", "bfloat16", ("rows", 16384)]],
}, coarse={"vector": "*"}, torch_attributes=())

_MeanStreams = _tiled("ReduceMean", {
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


_MATRIX = ("rows", "columns")
_BIAS = {
    dt: _tiled("Add", {
        "torch_parameter_aliases": {"self": "x1", "other": "x2"}, "torch_defaults": {"alpha": 1},
        "inputs": [["x1", dt, _MATRIX], ["x2", dt, ("columns",)]], "outputs": [["y", dt, _MATRIX]],
    }, coarse={"vector": "*"}, torch_attributes=())
    for dt in ("bfloat16", "float32")
}
_NATIVE_ADD = {"bfloat16": Add, **AddIndex}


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


# Preserve the validated CANN Slice fallback for the optional DMA payload.
_VEC72 = tuple(range(1, 73))
_SUPPORTED_SPLITS = {
    256: (128, 128), 2048: (1536, 512), 3072: (1024, 1024, 1024), 3336: (3072, 8, 128, 128),
    6144: (2048, 2048, 2048), 6416: (6144, 16, 128, 128), 12288: (4096, 4096, 4096),
    12576: (12288, 32, 128, 128), 24576: (8192, 8192, 8192), 24896: (24576, 64, 128, 128),
}


class Glm53FlashVerifySplit:
    """Record a multi-output DMA split or the original zero-offset CANN slices."""

    def __init__(self):
        self._operators = {}

    def _slice_operator(self, rows, offset, width, total_width=2048):
        key = (rows, offset, width) if total_width == 2048 else (rows, total_width, offset, width)
        if (op := self._operators.get(key)) is None:
            op = self._operators[key] = _tiled("Slice", {
                "coarse_keys": {"vector": {k: _VEC72 for k in ("101", "150", "400")}},
                "input_constants": {"offsets": [0, offset], "size": [rows, width]},
                "inputs": [["x", "bfloat16", (rows, total_width)], ["offsets", "int64", (2,)], ["size", "int64", (2,)]],
                "outputs": [["y", "bfloat16", (rows, width)]],
            }, torch_attributes=())
        return op

    def split_slices(self, capture, value, split_sizes):
        total = value.shape[1] if value.ndim == 2 else None
        expected = _SUPPORTED_SPLITS.get(total)
        if (
            expected is None or value.device.type != "npu" or value.dtype != torch.bfloat16
            or not (1 <= value.shape[0] <= 128) or not value.is_contiguous() or tuple(split_sizes) != expected
        ):
            return None
        from sgl_npu_mega.operators.ascendc.split_last_dim import try_split_last_dim

        if (parts := try_split_last_dim(capture, value, expected)) is not None:
            return parts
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
_Top1Concat = _tiled("ConcatD", {
    "fixed_attributes": {"concat_dim": 1}, "dimension_sums": {"total": ("values", "words")},
    "input_tensor_list": "x", "input_tensor_list_count": "N", "workspace_count": 1,
    "inputs": [["left", "bfloat16", (1, "values")], ["right", "bfloat16", (1, "words")]],
    "outputs": [["y", "bfloat16", (1, "total")]],
}, coarse={"vector": "*"}, torch_attributes=("concat_dim", "N"))


def record_draft_top1_gather(capture, values, indices, gather, tp_size):
    """Unpack rank-major BF16 words into independent zero-offset outputs."""
    from sgl_npu_mega.operators.ascendc.split_last_dim import try_split_last_dim

    widths = (values.shape[1], indices.shape[1])
    packed, = _Top1Concat.capture_inputs(capture, (values, indices))
    gathered = gather(packed).view(tp_size, sum(widths))
    if (parts := try_split_last_dim(capture, gathered, widths)) is not None:
        return parts
    return _SHARED_SPLITTER._cann_slices(capture, gathered, widths)



def record_glm53_flash_verify_split(capture, value, split_sizes):
    """Record independent split outputs so each output has _base=None."""
    if capture is not None and (parts := _SHARED_SPLITTER.split_slices(capture, value, split_sizes)) is not None:
        return parts
    total = sum(split_sizes)
    source = value[:, :total] if value.ndim == 2 and total < value.shape[1] else value
    return tuple(part.contiguous() for part in torch.split(source, split_sizes, dim=-1))
