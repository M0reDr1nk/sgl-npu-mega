"""Ascend 950 CANN BF16 RoPE0 sparse MLA graph contract (on-demand)."""

from functools import cache

from ._helpers import a5_op


_SDK = (
    "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/"
    "sparse_flash_attention/op_kernel/"
)
_CACHE = ("cache_pages", "page_size", 1, 512)
_QUERY = ("tokens", "heads", 512)


def _make_contract(omitted):
    return a5_op(
        "SparseFlashAttention",
        {
            # Both sgl_kernel_npu and experimental vendor OPPs provide custom
            # SparseFlashAttention tilers; mixing them with the built-in CANN 9.2.0/9.2.1
            # front end can return PAGE_ATTENTION=0 (tiling_key=1158) and misread page 0.
            "builtin_opp_only": True,
            "allow_sync_all": True,
            "workspace_count": 1,
            "omitted_optional_inputs": omitted,
            "attribute_values": {
                "layout_query": ("TND",), "layout_kv": ("PA_BSND",),
                "sparse_mode": (3,), "attention_mode": (2,),
                "sparse_block_size": (1,), "return_softmax_lse": (False,),
            },
            "required_sdk_source": {
                # The entry point selects the MIX template and is part of its cache identity.
                _SDK + "sparse_flash_attention.cpp": ("TEMPLATE_MODE", "IS_SPLIT_G"),
                _SDK + "arch35/sparse_flash_attention_kernel_mla_arch35.h": (
                    "FreeEvent();", "cubeBlock.UninitLocalBuffer();", "vecBlock.UninitLocalBuffer();",
                ),
                _SDK + "arch35/sparse_flash_attention_service_cube_mla_arch35.h": (
                    "l1QBuffers.Get().UnInit();", "mmL0ABuffers.Get().UnInit();",
                ),
            },
            "inputs": [
                ["query", "bfloat16", _QUERY],
                ["key", "bfloat16", _CACHE],
                ["value", "bfloat16", _CACHE],
                ["sparse_indices", "int32", ("tokens", 1, "sparse_size")],
                ["block_table", "int32", ("batch", "page_slots")],
                ["actual_seq_lengths_query", "int32", ("batch",)],
                ["actual_seq_lengths_kv", "int32", ("batch",)],
                ["query_rope", "bfloat16", ("tokens", "heads", 64)],
                ["key_rope", "bfloat16", ("cache_pages", "page_size", 1, 64)],
            ],
            "input_layouts": {"query": ("ND", _QUERY), "key": ("ND", _CACHE), "value": ("ND", _CACHE), "key_rope": ("ND", ("cache_pages", "page_size", 1, 64))},
            "outputs": [
                ["attention_out", "bfloat16", _QUERY],
                ["softmax_max", "float32", (0,)],
                ["softmax_sum", "float32", (0,)],
            ],
            "empty_sdk_slots": ("softmax_max", "softmax_sum"),
            "empty_torch_outputs": (1, 2),
        },
        coarse={"mix": "*"},
        torch_attributes=(
            "scale_value", "sparse_block_size", "layout_query", "layout_kv", "sparse_mode",
            "pre_tokens", "next_tokens", "attention_mode", "return_softmax_lse",
        ),
    )


@cache
def rope0_contract_for_schema(overload):
    from bladert.graph.capture import UnsupportedNativeCapture

    # Older TorchNPU schemas predate sinks. Later SDK metadata may still have
    # this pointer, which Blade's named binding omits for this model.
    omitted_names = {"sinks", "cu_seq_lengths_query", "cu_seq_lengths_kv"}
    omitted = tuple(arg.name for arg in overload._schema.arguments if arg.name in omitted_names)
    contract = _make_contract(omitted)
    try:
        contract._torch_parameters(overload)
    except (NotImplementedError, ValueError) as exc:
        raise UnsupportedNativeCapture(f"SparseFlashAttention RoPE0 TorchNPU ABI mismatch: {exc}") from exc
    return contract


def sparse_flash_attention_rope0():
    import torch
    import torch_npu

    from bladert.graph.capture import UnsupportedNativeCapture

    try:
        overload = torch.ops.npu.npu_sparse_flash_attention.default
    except AttributeError as exc:
        raise UnsupportedNativeCapture("TorchNPU BF16 sparse attention is unavailable") from exc
    return rope0_contract_for_schema(overload)
