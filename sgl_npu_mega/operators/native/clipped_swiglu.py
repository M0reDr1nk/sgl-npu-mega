"""CANN BF16 ClippedSwiglu operator contract (on-demand)."""

from functools import cache

from ._helpers import a5_op


_ATTRIBUTES = {
    "dim": (-1,), "alpha": (1.0,), "limit": (10.0,), "bias": (0.0,),
    "interleaved": (False,), "clamp_mode": (0,),
}


def _clipped_swiglu(attributes, omitted, max_gate_up=1024):
    sdk_only_defaults = {key: values[0] for key, values in _ATTRIBUTES.items() if key not in attributes}
    return a5_op("ClippedSwiglu", {
        # Even/power-of-two row widths hit 64/72 blocks, while odd/non-power-of-two
        # speculative step counts (e.g., rows=3/7 -> 63, rows=5/6 -> 60) require covering 1..72.
        "dimension_maximums": {"rows": 128, "gate_up": max_gate_up},
        "dimension_divisors": {"inner": ("gate_up", 2)},
        "omitted_optional_inputs": omitted,
        "fixed_attributes": sdk_only_defaults,
        "attribute_values": _ATTRIBUTES,
        "inputs": [["x", "bfloat16", ("rows", "gate_up")]],
        "outputs": [["y", "bfloat16", ("rows", "inner")]],
    }, coarse={"vector": "*"}, torch_attributes=attributes)


@cache
def _clipped_swiglu_for_schema(overload, max_gate_up=1024):
    from bladert.graph.capture import UnsupportedNativeCapture

    arguments = tuple(arg.name for arg in overload._schema.arguments)
    attributes = tuple(name for name in arguments if name in _ATTRIBUTES)
    omitted = ("group_index",) if "group_index" in arguments else ()
    if not {"alpha", "limit", "bias", "interleaved"}.issubset(attributes):
        raise UnsupportedNativeCapture("ClippedSwiglu requires native clamp attributes")
    operator = _clipped_swiglu(attributes, omitted, max_gate_up=max_gate_up)
    try:
        operator._torch_parameters(overload)
    except (ValueError, NotImplementedError) as exc:
        raise UnsupportedNativeCapture(f"ClippedSwiglu TorchNPU ABI mismatch: {exc}") from exc
    return operator


def clipped_swiglu(*, max_gate_up=1024):
    import torch
    import torch_npu

    from bladert.graph.capture import UnsupportedNativeCapture

    try:
        overload = torch.ops.npu.npu_clipped_swiglu.default
    except AttributeError as exc:
        raise UnsupportedNativeCapture("TorchNPU ClippedSwiglu is unavailable") from exc
    return _clipped_swiglu_for_schema(overload, max_gate_up=max_gate_up)


class LazyClippedSwiglu:
    """Bind the native npu_clipped_swiglu overload lazily during graph capture."""

    def __init__(self, *, max_gate_up=6144):
        self.max_gate_up = max_gate_up

    def capture_torch(self, capture, function, args, kwargs):
        return _clipped_swiglu_for_schema(function, max_gate_up=self.max_gate_up).capture_torch(
            capture, function, args, kwargs,
        )
