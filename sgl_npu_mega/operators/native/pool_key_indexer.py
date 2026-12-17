"""Built-in CANN PoolKeyIndexer contract for paged BF16 keys."""

from functools import cache

from ._helpers import a5_op, derive_op

_PKI_ARCH35_REL = (
    "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/"
    "pool_key_indexer/op_kernel/arch35/pool_key_indexer_kernel_arch35.h"
)


@cache
def pool_key_indexer(query_count, request_count):
    contract = {
        "inputs": [
            ["query", "bfloat16", (query_count, 32, 128)],
            ["pool_key", "bfloat16", ("pool_pages", 128, 1, 128)],
            ["weights", "bfloat16", (query_count, 32)],
            ["pool_tail_k", "int64", (request_count,)],
            ["actual_seq_q", "int64", (request_count,)],
            ["actual_seq_k", "int64", (request_count,)],
            ["block_table", "int32", (request_count, "page_slots")],
        ],
        "outputs": [
            ["sparse_indices", "int32", (query_count, 2051)],
            ["sparse_values", "float32", (0,)],
        ],
        "tiling_input_values": {
            "pool_tail_k": (1,) * (request_count - 1) + (0,),
            "actual_seq_q": tuple(range(query_count - request_count + 1, query_count + 1)),
            "actual_seq_k": (8,) * (request_count - 1) + (1,),
        },
        # SGLang allocates a dense five-dimensional cache and borrows a layer slice.
        "input_storage_formats": {"pool_key": ("ND", "NCHW", "NCDHW")},
        "allow_sync_all": True,
        "workspace_count": 1,
        "fixed_attributes": {"key_stride0": 16384, "k_descale_stride0": -1},
        "omitted_optional_inputs": ("q_descale", "k_descale"),
        "empty_sdk_slots": ("sparse_values",),
        "empty_torch_outputs": (1,),
        "required_sdk_source": {
            _PKI_ARCH35_REL: (
                "actualSeqLengthsGmQ.SetGlobalBuffer", "actualSeqLengthsGmKv.SetGlobalBuffer",
                "actualSeqLengthsGmKv.GetValue",
            ),
        },
    }
    torch_attrs = ("topk", "pool_size", "layout_q", "layout_k", "mask_mode", "quant_mode", "return_value")
    # CANN 9.2.1 adds global SyncAll to the MIX kernel. Keep the 9.2.0 variant as well.
    base = a5_op("PoolKeyIndexer", contract, coarse={"mix": "*"}, torch_attributes=torch_attrs)
    return derive_op(base, variants=(({}, derive_op(base, {"allow_sync_all": False})),))
