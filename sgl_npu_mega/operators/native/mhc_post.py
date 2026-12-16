"""CANN MhcPost residual update operator contract (on-demand)."""

from ._helpers import a5_op


MHC_POST_SCHEMA = "cann_ops_transformer::mhc_post"
MhcPost = a5_op(
    "MhcPost",
    {
        # A vendor OPP also registers MhcPost, but its tiling keys do not
        # describe the implementation selected by the built-in front end.
        "builtin_opp_only": True,
        # tokens <= 16 hits key 5; tokens=32/64 switches to key 6 (neither uses sync_all).
        "dimension_maximums": {"tokens": 128},
        "torch_parameter_aliases": {"hRes": "h_res", "hOut": "h_out", "hPost": "h_post"},
        "inputs": [
            ["x", "bfloat16", ("tokens", 4, 4096)],
            ["h_res", "float32", ("tokens", 4, 4)],
            ["h_out", "bfloat16", ("tokens", 4096)],
            ["h_post", "float32", ("tokens", 4)],
        ],
        "outputs": [["y", "bfloat16", ("tokens", 4, 4096)]],
    },
    coarse={"vector": "*"},
    torch_attributes=(),
)
