"""Target runtime adapter for GLM-5.3-Flash MegaModel (mirrors ``models/glm52/adapter.py``)."""

from __future__ import annotations

import torch

from sgl_npu_mega.layers.quant_linear import native_mx_linear_weights


def has_compatible_mx_projection(layers, scheme_type) -> bool:
    """Return whether ``layers`` contains at least one MXFP8 linear projection compatible with MegaModel."""
    for layer in layers.modules():
        if not isinstance(getattr(layer, "scheme", None), scheme_type) or getattr(layer, "mxfp8_tp_padding", None):
            continue
        try:
            native_mx_linear_weights(layer)
        except (AttributeError, ValueError):
            continue
        return True
    return False


def target_head_weight(model):
    weight = model.lm_head.weight
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("GLM-5.3-Flash MegaModel requires contiguous BF16 lm_head.weight")
    return weight.detach()


def validate_target_weights(model, config):
    """Check all layers without constructing the runtime or preparing fused copies."""
    if target_head_weight(model).shape[1] != config.hidden_size:
        raise ValueError("incompatible lm_head width")
    layers = model.model.layers
    if len(layers) != config.num_hidden_layers:
        raise ValueError("incomplete target decoder")
    from .glm53_flash_layer import Glm53FlashDenseMLP, Glm53FlashKDA, Glm53FlashMLA, Glm53FlashMhc
    from .glm53_flash_moe import Glm53FlashLocalMoE

    for i, layer in enumerate(layers):
        Glm53FlashMhc._extract_stage_weights(layer, "attn")
        Glm53FlashMhc._extract_stage_weights(layer, "ffn")
        if layer.is_linear_attn != (i in config.linear_layer_ids):
            raise ValueError(f"incompatible attention type at layer {i}")
        attention = Glm53FlashKDA if layer.is_linear_attn else Glm53FlashMLA
        attention.validate_weights(layer.self_attn, i)
        if layer.is_layer_sparse:
            Glm53FlashLocalMoE.validate_weights(layer.mlp)
        else:
            Glm53FlashDenseMLP(layer.mlp, layer_id=i)


class _HostWeights:
    """Keep the host storage set separate from runtime-owned fused weights."""

    def mark_host_owned_storages(self, pointers):
        self._host_owned_storages = frozenset(pointers)

    def bind_embedding(self, model):
        from .glm53_flash_embedding import ReplicatedEmbedding

        host = model.model.embed_tokens
        self.embedding = ReplicatedEmbedding(host)
        weight = self.embedding.weight
        if weight.data_ptr() != host.weight.data_ptr() or weight.untyped_storage().data_ptr() not in self._host_owned_storages:
            raise RuntimeError("GLM-5.3-Flash must borrow the host embedding")


class TargetBinding(_HostWeights):
    """GLM-5.3-Flash Target MegaModel runtime adapter (read-only host handover, zero host hooks)."""

    role = "target"

    def __init__(self, *, decode_mode: bool = False):
        self.decode_mode = decode_mode
        self.mega_model = None

    def build(self, model):
        from .glm53_flash_model import Glm53FlashMegaModel

        # Build the standalone MegaModel read-only; host weights, buffers, and methods remain untouched.
        self.mega_model = Glm53FlashMegaModel.from_sglang_model(
            model,
            decode_mode=self.decode_mode,
        )


class NextNBinding(_HostWeights):
    """The bridge owns Draft projections. Binding.draft_runtime installs PD handoff."""

    role = "nextn"


def build_runtime(model, *, draft: bool, decode_mode: bool):
    from bladert.graph.native import load_native
    from sgl_npu_mega.paths import ensure_operator_home

    ensure_operator_home()
    load_native()
    runtime = NextNBinding() if draft else TargetBinding(decode_mode=decode_mode)
    runtime.mark_host_owned_storages(
        storage.data_ptr() for tensor in (*model.parameters(), *model.buffers())
        if (storage := tensor.untyped_storage()).nbytes()
    )
    runtime.bind_embedding(model)
    if not draft:
        runtime.build(model)
    return runtime


__all__ = ["NextNBinding", "TargetBinding", "build_runtime", "has_compatible_mx_projection"]
