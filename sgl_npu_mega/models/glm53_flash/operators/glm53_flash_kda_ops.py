"""GLM-5.3-Flash KDA native operator wrappers (O-Norm, output mask, CausalConv, fused RecurrentKda)."""

from functools import cache
from importlib.util import find_spec
from pathlib import Path
import re
import struct

import torch
from bladert.graph.capture import UnsupportedNativeCapture

from sgl_npu_mega.operators.native._helpers import a5_op
from sgl_npu_mega.operators.native.rms_norm import RmsNorm
from sgl_npu_mega.operators.native.toolkit import active_toolkit_root as _active_toolkit_root, toolkit_op_supports
from . import cast_tensor

_CHANNELS = ("rows", 128)
_SIGMOID_BF16 = a5_op("Sigmoid", {
    "inputs": [["x", "bfloat16", _CHANNELS]], "outputs": [["y", "bfloat16", _CHANNELS]],
}, coarse={"vector": "*"}, torch_attributes=())
_MUL_BF16 = a5_op("Mul", {
    "inputs": [["x1", "bfloat16", _CHANNELS], ["x2", "bfloat16", _CHANNELS]],
    "outputs": [["y", "bfloat16", _CHANNELS]],
}, coarse={"vector": "*"}, torch_attributes=())


def mask_glm53_flash_kda(output, invalid, zero):
    return torch.where(invalid[:, None], zero, output.flatten(1)).view_as(output)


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
