"""Bind the rank-local model after quantization and weight postprocessing."""

import logging


logger = logging.getLogger(__name__)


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


def _offer_host_projection(model, runtime_model, host_owned, field):
    import torch

    host_buffers = {}
    for name, attention in model.named_modules():
        if not name.endswith(".self_attn"):
            continue
        weight = getattr(attention, field, None)
        layer_id = getattr(attention, "layer_id", None)
        if (
            layer_id is not None
            and isinstance(weight, torch.Tensor)
            and weight.device.type == "npu"
            and weight.dtype == torch.bfloat16
            and weight.untyped_storage().nbytes()
        ):
            host_buffers[layer_id] = weight.detach()

    offered = []
    for name, attention in runtime_model.named_modules():
        if not name.endswith(".self_attn"):
            continue
        weight = host_buffers.get(getattr(attention, "layer_id", None))
        if weight is not None:
            setattr(attention, "_host_" + field, weight)
            host_owned.add(weight.untyped_storage().data_ptr())
            offered.append((attention, weight))
    return offered


def build_runtime(model, *, draft):
    """Load native operators and build the Target or NextN runtime for ``model``."""
    from bladert.graph.native import load_native
    from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
        is_mla_preprocess_enabled,
    )
    from sglang.srt.runtime_context import get_parallel

    from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5
    from sgl_npu_mega.paths import ensure_operator_home

    ensure_operator_home()
    load_native()

    from sgl_npu_mega.models.glm52.adapter import NextN, Target

    factory = NextN if draft else Target
    parallel = get_parallel()
    args = ModelArgsGLM5.from_config(model.config)
    if not draft:
        args.num_nextn_predict_layers = 0
    weights, host_owned = _rank_local_weights(model)
    if draft and getattr(model.model, "rot_weight", None) is not None:
        rotation = model.model.rot_weight.detach()
        weights["rot.weight"] = rotation
        if rotation.untyped_storage().nbytes():
            host_owned.add(rotation.untyped_storage().data_ptr())
    # MLAProlog requires the original packed NZ operands for both projections
    # and a contiguous [heads, nope, rank] w_kc (not SGLang's transposed view).
    share_q_a = not is_mla_preprocess_enabled()
    runtime = factory(
        args, weights, tp_size=parallel.tp_size, tp_rank=parallel.tp_rank,
        share_host_q_a=share_q_a,
    )
    inner = runtime.model if draft else runtime.model.model
    if (
        inner.embed_tokens.weight.data_ptr()
        != model.model.embed_tokens.weight.data_ptr()
    ):
        raise RuntimeError("BlockRT duplicated the shared GLM embedding")
    # Release temporary state-dict references before finalizing the per-layer layouts.
    del weights
    if share_q_a:
        _offer_host_projection(model, runtime.model, host_owned, "w_kc")
    offered = _offer_host_projection(model, runtime.model, host_owned, "w_vc")
    runtime.mark_host_owned_storages(host_owned)
    if not draft:
        runtime._serving_outputs = True
    runtime._prepare_runtime_weights()
    if share_q_a:
        shared = [
            projection for name, projection in runtime.model.named_modules()
            if name.endswith(".self_attn.q_a_proj") and projection.trans_b
        ]
        storages = {
            param.untyped_storage().data_ptr(): param.numel() * param.element_size()
            for projection in shared for param in projection.parameters()
        }
        if storages.keys() - host_owned:
            raise RuntimeError("MK copied the host Q-A weight or scale")
        logger.info(
            "MK weight share q_a role=%s rank=%d shared_layers=%d shared_bytes=%d",
            "draft" if draft else "main", parallel.tp_rank, len(shared), sum(storages.values()),
        )
    if offered:
        shared = {
            weight.untyped_storage().data_ptr(): weight.untyped_storage().nbytes()
            for attention, weight in offered
            if attention.w_vc is not None and attention.w_vc.data_ptr() == weight.data_ptr()
        }
        logger.info(
            "MK weight share w_vc role=%s rank=%d offered_layers=%d shared_storages=%d shared_bytes=%d",
            "draft" if draft else "main", parallel.tp_rank, len(offered), len(shared), sum(shared.values()),
        )
    return runtime
