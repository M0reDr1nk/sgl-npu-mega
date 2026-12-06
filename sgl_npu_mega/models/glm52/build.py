"""Bind the rank-local model after quantization and weight postprocessing."""

from functools import cache


@cache
def _init_shmem(rank, size):
    from blade.graph.compile.shmem import init_shmem

    init_shmem(rank=rank, world_size=size)


def _rank_local_weights(model):
    """Return ``(weights, host_owned)`` for the zero-copy weight handover.

    ``host_owned`` holds the storage pointers the SGLang model still owns.
    The runtime shares those addresses, so its weight preprocessing must not
    free or resize them; only the tensors built below belong to BlockRT.
    """
    import torch

    weights = {
        name: tensor.detach()
        for name, tensor in model.state_dict(keep_vars=True).items()
    }
    host_owned = {
        tensor.untyped_storage().data_ptr()
        for tensor in weights.values()
        if tensor.untyped_storage().nbytes()
    }
    # Some loaders release KV-B after producing the two MLA absorption tensors.
    for name, attention in model.named_modules():
        if not name.endswith(".self_attn") or not hasattr(attention, "kv_b_proj"):
            continue
        key = name + ".kv_b_proj.weight"
        raw = weights.get(key)
        if raw is not None and raw.numel() and raw.untyped_storage().nbytes():
            continue
        k, v = getattr(attention, "w_kc", None), getattr(attention, "w_vc", None)
        cfg = model.config
        if (
            k is None
            or v is None
            or k.dtype != torch.bfloat16
            or v.dtype != k.dtype
            or not k.untyped_storage().nbytes()
            or not v.untyped_storage().nbytes()
            or k.ndim != 3
            or k.shape[1:] != (cfg.qk_nope_head_dim, cfg.kv_lora_rank)
            or v.shape != (k.shape[0], cfg.kv_lora_rank, cfg.v_head_dim)
        ):
            raise ValueError(f"Unsupported postprocessed KV-B layout for {name}")
        # Rebuilt here from the host's absorption tensors, so this storage is
        # BlockRT's own and preprocess_weights may release it.
        weights[key] = torch.cat(
            (k.detach(), v.detach().transpose(1, 2)), dim=1
        ).flatten(0, 1)
    return weights, host_owned


def build_runtime(model, *, draft):
    """Load native operators and build the Target or NextN runtime for ``model``."""
    from blade.graph.native import load_native
    from sglang.srt.runtime_context import get_parallel

    from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5
    from sgl_npu_mega.paths import ensure_operator_home

    ensure_operator_home()
    load_native()

    from sgl_npu_mega.models.glm52.adapter import NextN, Target

    factory = NextN if draft else Target
    parallel = get_parallel()
    if getattr(model.config, "ep_size", 1) > 1:
        _init_shmem(parallel.tp_rank, parallel.tp_size)
    aliases = {
        "ffn_hidden_size": "intermediate_size",
        "max_seq_len": "max_position_embeddings",
        "moe_ffn_hidden_size": "moe_intermediate_size",
        "n_layers": "num_hidden_layers",
        "num_experts": "n_routed_experts",
        "num_heads": "num_attention_heads",
        "num_kv_heads": "num_key_value_heads",
        "num_layers": "num_hidden_layers",
        "top_k": "num_experts_per_tok",
    }
    args = ModelArgsGLM5()
    for name in type(args).__annotations__:
        if name == "index_share_for_mtp_iteration":
            continue
        value = getattr(model.config, aliases.get(name, name), None)
        if value is not None:
            setattr(args, name, value)
    if not draft:
        args.num_nextn_predict_layers = 0
    weights, host_owned = _rank_local_weights(model)
    if draft and getattr(model.model, "rot_weight", None) is not None:
        rotation = model.model.rot_weight.detach()
        weights["rot.weight"] = rotation
        if rotation.untyped_storage().nbytes():
            host_owned.add(rotation.untyped_storage().data_ptr())
    runtime = factory(args, weights, tp_size=parallel.tp_size, tp_rank=parallel.tp_rank)
    inner = runtime.model if draft else runtime.model.model
    if (
        inner.embed_tokens.weight.data_ptr()
        != model.model.embed_tokens.weight.data_ptr()
    ):
        raise RuntimeError("BlockRT duplicated the shared GLM embedding")
    # Release temporary state-dict references before finalizing the per-layer layouts.
    runtime.weight_dict = None
    del weights
    runtime.mark_host_owned_storages(host_owned)
    if draft:
        runtime.model.mtp_model.layers[0].mtp_block.self_attn.preprocess_weights(
            host_owned
        )
        runtime.param_dict = dict(runtime.model.named_parameters())
    else:
        runtime._prepare_runtime_weights()
    return runtime
