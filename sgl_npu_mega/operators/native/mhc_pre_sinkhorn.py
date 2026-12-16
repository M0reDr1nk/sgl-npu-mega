"""Built-in CANN fused MhcPreSinkhorn operator contract.

Replaces the separate MhcPre + MhcSinkhorn pair, which leaks Flag 9 credits.
CANN 9.2.0/9.2.1 MhcPreSinkhorn explicitly drains AIC->AIV cross-core sync flag
credits before MIX exit, making it safe to invoke across arbitrary layer counts
(4L/40L/45L) inside a persistent-kernel graph while fusing MhcPre and
MhcSinkhorn into a single MIX operator.
"""

from ._helpers import a5_op


MhcPreSinkhorn = a5_op(
    "MhcPreSinkhorn",
    {
        # vendor_sgl_ops_transformer_transformer also registers MhcPreSinkhorn;
        # isolate to the built-in CANN OPP so the host tiler matches the built-in front-end ABI.
        "builtin_opp_only": True,
        # Ascend950DT_9572 (28 AIC), 9582 (32 AIC), and 950PR (36 AIC) all hit key=1000, sync_all=True, workspace=1.
        "allow_sync_all": True,
        "workspace_count": 1,
        "dimension_maximums": {"tokens": 128},
        "attribute_values": {"hc_mult": (4,), "num_iters": (20,), "need_backward": (False,)},
        "inputs": [
            ["x", "bfloat16", ("tokens", 4, 4096)],
            ["phi", "float32", (24, 16384)],
            ["alpha", "float32", (3,)],
            ["bias", "float32", (24,)],
        ],
        "outputs": [
            ["hin", "bfloat16", ("tokens", 4096)],
            ["hPost", "float32", ("tokens", 4)],
            ["hRes", "float32", ("tokens", 4, 4)],
            ["hPre", "float32", ("tokens", 4)],
            ["hcBeforeNorm", "float32", ("tokens", 24)],
            ["invRms", "float32", ("tokens",)],
            ["sumOut", "float32", ("tokens", 20, 4)],
            ["normOut", "float32", ("tokens", 20, 4, 4)],
        ],
    },
    coarse={"mix": "*"},
    torch_attributes=("hc_mult", "num_iters", "hc_eps", "norm_eps", "need_backward"),
)
