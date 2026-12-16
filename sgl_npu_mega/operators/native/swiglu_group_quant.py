"""Capture the same vendor SwiGLU and MX quantization used by Native routing.

Includes the SglSwigluGroupQuant-specific GM tiling adapter migrated from the
megakernel core, integrating with the Blade CANN compiler through the generic
``gm_tiling_adapter`` callback protocol to keep the core free of operator
hardcoding.
"""

from functools import cache
from importlib.util import find_spec
from pathlib import Path
import re
import struct

from ._helpers import a5_op


_NAMESPACE = "sgl_kernel_npu_impl"
_SOURCE = f"op_impl/ai_core/tbe/{_NAMESPACE}/dynamic/activation/swiglu_group_quant/op_kernel"
_FILES = (
    "swiglu_group_quant.cpp", "swiglu_group_quant_tiling_data.h", "swiglu_group_quant_base.h",
    "swiglu_group_quant_perf.h", "swiglu_fp8_quant_per_token.h", "swiglu_mx_quant_perf.h",
)
_HELPER = "ascendc_auto_gen_sgl_swiglu_group_quant_kernel"
_OPERANDS = ("x_in__", "group_index_in__", "y_out_", "scale_out_", "y_origin_out_", "workspace")
_TILING = struct.Struct("<25qfiI")


def adapt_gm_tiling_call(request, sources, sdk_source, helper, parameters, args, *,
                         engine, mixed, system, workspace):
    """Bind the packed GM tiling operand for SglSwigluGroupQuant."""
    if (
        request["op_type"] != "SglSwigluGroupQuant" or engine != "vec" or mixed or system
        or len(workspace) != 1 or request.get("argument_indices") != [0, 1, 3, 4, 5]
        or request.get("workspace_start") != 6
    ):
        raise NotImplementedError("Unsupported SglSwigluGroupQuant static adapter ABI")
    ordered = tuple(parameter.split()[-1] for parameter in parameters)
    definition = f"void {_HELPER}({', '.join(f'GM_ADDR {name}' for name in _OPERANDS)})"
    invocation = f"{_HELPER}({', '.join(_OPERANDS)});"
    trailing_null = "usrWorkspace, nullptr);"
    if (
        helper != _HELPER or ordered != _OPERANDS or sdk_source.count(definition) != 1
        or sdk_source.count(invocation) != 1 or sdk_source.count(trailing_null) != 2
        or "TEMPLATE_PARAMS_LEN 0" not in sdk_source
        or not re.search(r'#include "[^"\n]+/swiglu_group_quant\.cpp"', sdk_source)
    ):
        raise NotImplementedError("Unrecognized SDK SglSwigluGroupQuant helper")
    bound_source = (
        sdk_source.replace(definition, definition[:-1] + ", GM_ADDR mk_tiling)")
        .replace(invocation, invocation[:-2] + ", nullptr);")
        .replace(trailing_null, "usrWorkspace, mk_tiling);")
    )
    bound_header = sources / "swiglu_gm_tiling.h"
    bound_header.write_text(bound_source)
    include = f'#include "{bound_header}"\n'
    call = f"{helper}({', '.join((*args, 'reinterpret_cast<GM_ADDR>(args[2])'))});"
    return include, call


def extract_gm_tiling_bytes(header, request, blocks):
    """Extract and validate the 212-byte MXFP8 GM tiling payload for SglSwigluGroupQuant."""
    x, topk, counts = request["inputs"]
    y, scale, _ = request["outputs"]
    rows, width = x["shape"]
    attributes = {
        "quant_mode": 2, "round_scale": False, "ue8m0_scale": False, "output_origin": False,
        "group_list_type": 0, "clamp_value": 10.0, "y_e5m2": False, "has_clamp_value": True,
    }
    if (
        request["op_type"] != "SglSwigluGroupQuant" or request["attributes"] != attributes or topk is not None
        or x["dtype"] != "bfloat16" or len(counts["shape"]) != 1 or counts["shape"][0] <= 0
        or counts["dtype"] != "int64"
        or rows <= 0 or width <= 0 or width % 128
        or (y["shape"], y["dtype"]) != ([rows, width // 2], "float8_e4m3fn")
        or (scale["shape"], scale["dtype"]) != ([rows, width // 128, 2], "float8_e8m0")
    ):
        raise NotImplementedError("Unsupported SglSwigluGroupQuant BF16 MX request")
    num_experts = counts["shape"][0]
    literals = re.findall(r'__ascendc_arr_##\w+\[212\]\s*=\s*\{([\d,\s]+)\}', header)
    try:
        arrays = {bytes(map(int, literal.strip().rstrip(",").split(","))) for literal in literals}
    except ValueError as exc:
        raise NotImplementedError("Invalid SglSwigluGroupQuant tiling bytes") from exc
    if len(arrays) != 1:
        raise NotImplementedError("Expected one SglSwigluGroupQuant tiling payload")
    raw, = arrays
    if len(raw) != _TILING.size:
        raise NotImplementedError("Invalid SglSwigluGroupQuant tiling payload size")
    fields = _TILING.unpack(raw)
    expected = {
        0: rows, 1: width, 2: width // 2, 3: width // 64, 14: 0, 15: 0, 16: 0, 17: 1,
        18: num_experts, 23: 0, 24: blocks, 25: 10.0, 26: 5, 27: 2,
    }
    if any(fields[index] != value for index, value in expected.items()):
        raise NotImplementedError("SDK tiling differs from SglSwigluGroupQuant MX geometry")
    return raw


@cache
def _group_quant_op(vendor, routed_rows=8, num_experts=288):
    return a5_op("SglSwigluGroupQuant", {
        "workspace_count": 1,
        "gm_tiling_adapter": {
            "module": __name__,
            "argument_indices": [0, 1, 3, 4, 5],
            "workspace_start": 6,
            "drop_workspace": False,
        },
        "dimension_maximums": {"routed_rows": routed_rows, "width": 4096},
        "dimension_divisors": {"inner": ("width", 2), "groups": ("width", 128)},
        "omitted_optional_inputs": ("topk_weight",),
        "fixed_attributes": {"y_e5m2": False, "has_clamp_value": True},
        "torch_defaults": {"dst_type": None, "group_size": 128},
        "attribute_values": {
            "quant_mode": (2,), "round_scale": (False,), "ue8m0_scale": (False,),
            "output_origin": (False,), "group_list_type": (0,), "clamp_value": (10.0,),
        },
        "inputs": [["x", "bfloat16", ("routed_rows", "width")], ["group_index", "int64", (num_experts,)]],
        "outputs": [
            ["y", "float8_e4m3fn", ("routed_rows", "inner")],
            ["scale", "float8_e8m0", ("routed_rows", "groups", 2)],
            ["y_origin", "bfloat16", ("routed_rows", "inner")],
        ],
    }, coarse={"vector": "*"}, torch_attributes=(
        "quant_mode", "round_scale", "ue8m0_scale", "output_origin", "group_list_type", "clamp_value",
    ), vendor_opp=(vendor, _NAMESPACE, tuple(f"{_SOURCE}/{name}" for name in _FILES)))


def swiglu_group_quant(routed_rows=8, *, num_experts=288):
    from bladert.graph.capture import UnsupportedNativeCapture

    package = find_spec("sgl_kernel_npu")
    if package is None or package.origin is None:
        raise UnsupportedNativeCapture("SglSwigluGroupQuant requires the sgl-kernel-npu vendor package")
    vendor = Path(package.origin).parent / "_cann/vendors/sgl_kernel_npu"
    if not vendor.is_dir():
        raise UnsupportedNativeCapture("SglSwigluGroupQuant requires the sgl-kernel-npu vendor source")
    return _group_quant_op(vendor, routed_rows, num_experts)
