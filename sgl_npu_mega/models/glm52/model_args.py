"""Model arguments and hyperparameters."""
from dataclasses import dataclass, field, fields
from typing import Dict, Literal, Optional

import torch


__all__ = [
    "ModelArgsGLM5",
]


@dataclass(eq=False)
class ModelArgsGLM5:
    """GLM-5.2 model hyperparameters and architecture defaults."""

    architectures: list[str] = field(default_factory=lambda: ["GlmMoeDsaForCausalLM"])
    attention_bias: bool = False
    attention_dropout: float = 0.0
    dtype: str = "bfloat16"
    eos_token_id: list[int] = field(default_factory=lambda: [154820, 154827, 154829])
    ep_size: int = 1
    first_k_dense_replace: int = 3
    hidden_act: str = "silu"
    head_dim: int = 64
    hidden_size: int = 6144
    index_head_dim: int = 128
    index_n_heads: int = 32
    index_topk: int = 2048
    index_topk_freq: int = 4
    index_skip_topk_offset: int = 3
    indexer_rope_interleave: bool = True
    initializer_range: float = 0.02
    intermediate_size: int = 12288
    kv_lora_rank: int = 512
    max_position_embeddings: int = 202752
    moe_intermediate_size: int = 2048
    moe_layer_freq: int = 1
    model_type: str = "glm_moe_dsa"
    n_group: int = 1
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    norm_topk_prob: bool = True
    num_attention_heads: int = 64
    num_experts_per_tok: int = 8
    num_hidden_layers: int = 78
    num_key_value_heads: int = 64
    num_nextn_predict_layers: int = 1
    pad_token_id: int = 154820
    pretraining_tp: int = 1
    q_lora_rank: int = 2048
    qk_head_dim: int = 256
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    rms_norm_eps: float = 1e-05
    rope_interleave: bool = True
    rope_parameters: dict = field(
        default_factory=lambda: {"rope_theta": 1000000, "rope_type": "default"}
    )
    routed_scaling_factor: float = 2.5
    scoring_func: str = "sigmoid"
    tie_word_embeddings: bool = False
    topk_group: int = 1
    topk_method: str = "noaux_tc"
    transformers_version: str = "5.0.2.dev0"
    use_cache: bool = True
    v_head_dim: int = 256
    vocab_size: int = 154880
    quantized: bool = True
    routed_expert_quantization: Literal["auto", "w4a8_mxfp", "w8a8_mxfp8"] = "auto"

    @classmethod
    def from_config(cls, config):
        """Apply non-null host values and keep independent mutable defaults."""
        args = cls()
        for item in fields(cls):
            value = getattr(config, item.name, None)
            if value is not None:
                if isinstance(value, (list, dict)):
                    value = value.copy()
                setattr(args, item.name, value)
        return args


@dataclass
class ForwardBatchInfo:
    """Per-step tensors and accuracy overrides handed into the native graph."""

    sin_cos_cache:torch.Tensor
    k_cache:list[torch.Tensor]
    v_cache:list[torch.Tensor]
    num_blocks:int
    block_tables:torch.Tensor
    slot_mapping:torch.Tensor
    kv_seq_len:torch.Tensor
    q_seq_len:torch.Tensor
    num_tokens:int
    mask:torch.Tensor
    mask_type:int = 1
    index_cos_sin_cache:torch.Tensor = None
    index_rope_positions:torch.Tensor = None
    index_k_buffer:torch.Tensor = None
    index_k_scale_buffer:torch.Tensor = None
    mla_cos_cache: torch.Tensor = None
    mla_sin_cache: torch.Tensor = None
    # Accuracy-debug hook.  A supplied layer output replaces only the value
    # handed from self-attention to post_attention_layernorm; attention is
    # still captured and executed so the original graph topology is kept.
    attention_output_overrides: Optional[Dict[int, torch.Tensor]] = None
    # Optional stage-by-stage accuracy hook.  The computed post-attention norm
    # is still retained for comparison; this tensor drives only the MLP input.
    mlp_input_overrides: Optional[Dict[int, torch.Tensor]] = None
    gate_up_output_overrides: Optional[Dict[int, torch.Tensor]] = None
    swiglu_output_overrides: Optional[Dict[int, torch.Tensor]] = None
    # MoE alignment hooks.  They keep the original graph stages captured but
    # let a trusted Native boundary drive the next stage independently.
    decoder_input_overrides: Optional[Dict[int, torch.Tensor]] = None
    decoder_residual_overrides: Optional[Dict[int, torch.Tensor]] = None
    moe_router_logits_overrides: Optional[Dict[int, torch.Tensor]] = None
    moe_topk_ids_overrides: Optional[Dict[int, torch.Tensor]] = None
    moe_topk_weights_overrides: Optional[Dict[int, torch.Tensor]] = None
    moe_routed_output_overrides: Optional[Dict[int, torch.Tensor]] = None
    moe_shared_output_overrides: Optional[Dict[int, torch.Tensor]] = None
    moe_shared_gate_up_output_overrides: Optional[Dict[int, torch.Tensor]] = None
    moe_shared_swiglu_output_overrides: Optional[Dict[int, torch.Tensor]] = None
    indexer_cos_cache: torch.Tensor | None = None
    indexer_sin_cache: torch.Tensor | None = None
    short_context_indices: torch.Tensor | None = None
    seed_topk_indices: torch.Tensor | None = None
    packed_rope_split_half: bool = False
    kv_pool: object | None = None


_TOKEN_SCALED_FIELDS = frozenset({
    "indexer_cos_cache",
    "indexer_sin_cache",
    "mla_cos_cache",
    "mla_sin_cache",
    "slot_mapping",
    "index_rope_positions",
})

_REQUEST_FIELDS = frozenset({
    "q_seq_len",
    "kv_seq_len",
    "block_tables",
    "seed_topk_indices",
})

_IGNORED_FIELDS = frozenset({
    "mask",
})

_PERSISTENT_FIELDS = frozenset({
    "sin_cos_cache",
    "index_cos_sin_cache",
    "k_cache",
    "v_cache",
    "index_k_buffer",
    "index_k_scale_buffer",
})

_OVERRIDE_FIELDS = frozenset({
    "attention_output_overrides",
    "mlp_input_overrides",
    "gate_up_output_overrides",
    "swiglu_output_overrides",
    "decoder_input_overrides",
    "decoder_residual_overrides",
    "moe_router_logits_overrides",
    "moe_topk_ids_overrides",
    "moe_topk_weights_overrides",
    "moe_routed_output_overrides",
    "moe_shared_output_overrides",
    "moe_shared_gate_up_output_overrides",
    "moe_shared_swiglu_output_overrides",
})


def classify_tensor_field(name: str, dim0: int, n0: int, bs0: int) -> str:
    """Classify one ``ForwardBatchInfo`` tensor field as token/request/persistent."""
    if name in _PERSISTENT_FIELDS:
        return "persistent"
    if name in _TOKEN_SCALED_FIELDS:
        return "token"
    if name in _REQUEST_FIELDS:
        return "request"
    if n0 != bs0:
        if dim0 == n0:
            return "token"
        if dim0 == bs0:
            return "request"
        return "persistent"
    if dim0 != n0:
        return "persistent"
    return "token"


def bind_captured_update(bound_info, bound_ids, bound_positions):
    """Copy a later step into the tensors this graph was captured on."""
    from sgl_npu_mega.integration.tensor_bind import (
        FieldBinder,
        copy_into,
        fast_pool_snapshot,
    )

    binder = FieldBinder.bind_inplace(
        bound_info,
        ignored_fields=_IGNORED_FIELDS | _OVERRIDE_FIELDS,
        persistent_fields=_PERSISTENT_FIELDS,
        copy_prefix="tensor_bind",
        snapshot_fn=fast_pool_snapshot,
    )

    def update(forward_batch_info, input_ids, positions):
        binder.sync(
            forward_batch_info,
            check_persistent=True,
            skip_missing_dynamic=True,
        )
        copy_into(bound_ids, input_ids, "input_ids", prefix="tensor_bind")
        copy_into(bound_positions, positions, "positions", prefix="tensor_bind")
        return True

    update.persistent_refs = binder.persistent_refs
    return update
