"""GLM-5.3-Flash model hyperparameters and host checkpoint admission validation."""

from typing import List, Optional

# Align with GLM-5.3 serving limits (BS=1..16, M=1..128).
MAX_SERVING_BATCH_SIZE: int = 16
MAX_VERIFY_TOKENS: int = 128

_NATIVE_FIELDS = (
    "num_hidden_layers", "hidden_size", "vocab_size", "n_routed_experts",
    "n_shared_experts", "num_experts_per_tok", "first_k_dense_replace",
    "moe_intermediate_size", "intermediate_size", "rms_norm_eps", "swiglu_limit",
    "num_attention_heads", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
    "qk_rope_head_dim", "v_head_dim", "mhc", "hc_mult", "hc_sinkhorn_iters",
    "hc_eps", "routed_scaling_factor", "scoring_func", "norm_topk_prob",
    "index_head_dim", "index_n_heads", "index_topk", "index_kpool",
    "index_kpool_compress",
)


class ModelArgsGLM5_3Flash:
    """Core GLM-5.3-Flash text-backbone architecture hyperparameters (matching config.json ``text_config``)."""

    num_hidden_layers: int = 45
    hidden_size: int = 4096
    vocab_size: int = 154880
    n_routed_experts: int = 288
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 3
    moe_intermediate_size: int = 2048
    intermediate_size: int = 12288
    rms_norm_eps: float = 1e-05
    swiglu_limit: float = 10.0
    num_attention_heads: int = 64
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 256
    qk_rope_head_dim: int = 0
    v_head_dim: int = 256
    mhc: bool = True
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-06
    routed_scaling_factor: float = 2.5
    scoring_func: str = "sigmoid"
    norm_topk_prob: bool = True
    index_head_dim: int = 128
    index_n_heads: int = 32
    index_topk: int = 2048
    index_kpool: int = 4
    index_kpool_compress: bool = True
    linear_num_heads: int = 64
    linear_head_dim: int = 128
    linear_conv_kernel_size: int = 4

    def __init__(self, *, num_hidden_layers: Optional[int] = None):
        if num_hidden_layers is not None:
            self.num_hidden_layers = num_hidden_layers
        n = self.num_hidden_layers
        self.layer_types: List[str] = [
            "deepseek_sparse_attention" if i % 4 == 3 else "linear_attention" for i in range(n)
        ]
        self.mlp_layer_types: List[str] = [
            "dense" if i < self.first_k_dense_replace else "sparse" for i in range(n)
        ]

    @property
    def linear_layer_ids(self) -> List[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def full_attention_layer_ids(self) -> List[int]:
        return [i for i, t in enumerate(self.layer_types) if t != "linear_attention"]


def validate_native_config(native, mk):
    """Validate that the host model configuration strictly matches the GLM-5.3-Flash MK contract."""
    def equal(field, actual, expected):
        if actual != expected:
            raise ValueError(f"Native/MK configuration mismatch: {field}: {actual!r}, expected {expected!r}")

    for name in _NATIVE_FIELDS:
        equal(name, getattr(native, name, None), getattr(mk, name))
    equal("KDA layer ids", list(getattr(native, "linear_layer_ids", ())), mk.linear_layer_ids)
    equal("MLA layer ids", list(getattr(native, "full_attention_layer_ids", ())), mk.full_attention_layer_ids)
    linear = getattr(native, "linear_attn_config", None) or {}
    equal("linear_attn_config.num_heads", linear.get("num_heads"), mk.linear_num_heads)
    equal("linear_attn_config.head_dim", linear.get("head_dim"), mk.linear_head_dim)
    equal("linear_attn_config.short_conv_kernel_size", linear.get("short_conv_kernel_size"), mk.linear_conv_kernel_size)
    for name in ("layer_types", "mlp_layer_types"):
        value = getattr(native, name, None)
        if value is not None:
            if name == "layer_types":
                value = ["deepseek_sparse_attention" if kind == "indexed_attention" else kind for kind in value]
            equal(name, list(value), getattr(mk, name))


def native_serving_config(native):
    depth = native.num_hidden_layers
    if not 4 <= depth <= 45:
        raise ValueError("shared GLM-5.3-Flash requires a 4- to 45-layer checkpoint")
    config = ModelArgsGLM5_3Flash(num_hidden_layers=depth)
    validate_native_config(native, config)
    # Legacy checkpoint metadata. Validate the schema without advertising runtime switches.
    for field in ("indexer_native_weight_rounding", "mxfp8_native_swiglu_rounding"):
        value = getattr(native, field, False)
        if not isinstance(value, bool):
            raise ValueError(f"{field} must be a boolean")
    return config
