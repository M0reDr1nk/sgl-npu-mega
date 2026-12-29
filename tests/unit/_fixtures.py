"""Shared ServerArgs-like config fixture for unit tests."""

from types import SimpleNamespace as NS


def make_server_cfg(**overrides):
    base = dict(
        device="npu",
        enable_npu_megakernel=True,
        max_running_requests=1,
        page_size=128,
        kv_cache_dtype="fp8_e4m3",
        disaggregation_mode="null",
        disable_overlap_schedule=False,
        attn_dp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        attn_cp_size=1,
        moe_dp_size=1,
        dcp_size=1,
        tp_size=8,
        enable_return_routed_experts=False,
        enable_return_indexer_topk=False,
        enable_hisparse=False,
        enable_hierarchical_cache=False,
        enable_lora=False,
        enable_two_batch_overlap=False,
        speculative_adaptive=False,
        enable_multi_layer_eagle=False,
        speculative_use_rejection_sampling=False,
        return_hidden_states_mode=None,
        speculative_algorithm=None,
        speculative_eagle_topk=None,
        speculative_num_steps=None,
        speculative_num_draft_tokens=None,
        cuda_graph_config=NS(decode=NS(backend="full")),
        _model_config=NS(hf_config=NS(architectures=["GlmMoeDsaForCausalLM"])),
    )
    base.update(overrides)
    return NS(**base)


# The resolved fields the admission gate reads, as an admitted GLM-5.2
# configuration. Tests pass the fields their own subject reads as overrides.
_SERVING_ARGS = dict(
    page_size=128,
    kv_cache_dtype="fp8_e4m3",
    disaggregation_mode="null",
    attn_dp_size=1,
    pp_size=1,
    dp_size=1,
    ep_size=1,
    attn_cp_size=1,
    moe_dp_size=1,
    dcp_size=1,
    tp_size=8,
    enable_return_routed_experts=False,
    enable_return_indexer_topk=False,
    enable_hisparse=False,
    enable_hierarchical_cache=False,
    enable_lora=False,
    enable_two_batch_overlap=False,
    speculative_adaptive=False,
    enable_multi_layer_eagle=False,
    speculative_use_rejection_sampling=False,
    return_hidden_states_mode=None,
    speculative_algorithm=None,
    speculative_eagle_topk=None,
    speculative_num_steps=None,
    speculative_num_draft_tokens=None,
)


def serving_args(**overrides):
    """Return an admitted serving configuration with *overrides* applied."""
    return NS(**{**_SERVING_ARGS, **overrides})
