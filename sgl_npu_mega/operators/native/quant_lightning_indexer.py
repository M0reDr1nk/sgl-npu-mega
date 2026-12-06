"""Capture the SDK FP8 paged LightningIndexer with whole-output dependencies."""

from blade.graph.ops import TiledOperator


_KEY = ["pages", 128, 1, 128]
_KEY_SCALE = ["pages", 128, 1]
QuantLightningIndexer = {
    layout: TiledOperator("QuantLightningIndexer", {
        "coarse_keys": {"mix": keys},
        "allow_sync_all": False,
        "workspace_count": 1,
        "torch_interleaves_attributes": True,
        "torch_defaults": {"query_dtype": None, "key_dtype": None},
        "fixed_attributes": {"key_stride0": 128 * 128, "key_dequant_scale_stride0": 128},
        "attribute_values": {
            "query_quant_mode": (0,), "key_quant_mode": (0,),
            "layout_query": (layout,), "layout_key": ("PA_BSND",),
            "sparse_count": (2048,), "sparse_mode": (3,),
            "key_stride0": (-1, 128 * 128), "key_dequant_scale_stride0": (-1, 128),
        },
        # Both engines release events so the next MIX child can reuse them.
        # 两类核均释放事件后，下一个 MIX 子函数才能复用。
        "required_sdk_source": {
            "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/quant_lightning_indexer/"
            "op_kernel/arch35/quant_lightning_indexer_kernel_arch35.h": (
                "vectorService.FreeEventID();", "matmulService.FreeEventID();",
            ),
        },
        "inputs": [
            ["query", "float8_e4m3fn", [*axes, "heads", 128]], ["key", "float8_e4m3fn", _KEY],
            ["weights", "bfloat16", [*axes, "heads"]],
            ["query_dequant_scale", "float32", [*axes, "heads"]],
            ["key_dequant_scale", "float32", _KEY_SCALE],
            ["actual_seq_lengths_query", "int32", ["batch"]],
            ["actual_seq_lengths_key", "int32", ["batch"]],
            ["block_table", "int32", ["batch", "page_slots"]],
        ],
        "input_layouts": {"query": ("ND", [*axes, "heads", 128]), "key": ("ND", _KEY),
                          "key_dequant_scale": ("ND", _KEY_SCALE)},
        "outputs": [["sparse_indices", "int32", [*axes, 1, 2048]]],
    }, architecture="dav-c310", torch_attributes=(
        "query_quant_mode", "key_quant_mode", "layout_query", "layout_key",
        "sparse_count", "sparse_mode",
        "pre_tokens", "next_tokens", "key_stride0", "key_dequant_scale_stride0",
    ))
    # TND packs query rows and CANN reads cumulative offsets from the length tensor.
    # TND 打包查询行，由 CANN 读取长度张量中的累计偏移。
    for layout, axes, keys in (
        ("BSND", ("batch", "tokens"), {"1090724900": (1, 28, 32)}),
        ("TND", ("tokens",), {"1124279332": (28, 32)}),
    )
}
