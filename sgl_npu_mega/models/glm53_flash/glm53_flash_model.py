"""Top-level 45-layer Target MegaModel for GLM-5.3-Flash (read-only host weight borrowing, zero host mutation)."""

from __future__ import annotations

from functools import partial

import torch
import torch.nn.functional as F

from .operators import cast_tensor
from .glm53_flash_layer import Glm53FlashDecoderLayer, Glm53FlashMhc, _effective_norm_bias, _rms_norm


class Glm53FlashMegaModel:
    """45-layer Target MegaModel captured and replayed directly by ``Glm53FlashVerifyGraphStrategy``."""

    def __init__(
        self, *, layers: tuple[Glm53FlashDecoderLayer, ...], final_norm_weight: torch.Tensor,
        final_norm_eps: float, final_norm_bias: torch.Tensor | None, lm_head_weight: torch.Tensor,
        tp_sum, tp_size: int, tp_group_name: str | None, decode_mode: bool = False, vocab_shard=None,
    ):
        self.layers, self.final_norm_weight, self.final_norm_eps, self.final_norm_bias = layers, final_norm_weight, final_norm_eps, final_norm_bias
        self.lm_head_weight, self.tp_sum, self.tp_size, self.tp_group_name = lm_head_weight, tp_sum, tp_size, tp_group_name
        self.decode_mode, self.vocab_shard = decode_mode, vocab_shard
        seen, borrowed = set(), []
        for tensor in (*(t for layer in layers for t in layer.borrowed_tensors), final_norm_weight, final_norm_bias, lm_head_weight):
            if isinstance(tensor, torch.Tensor) and id(tensor) not in seen:
                seen.add(id(tensor)); borrowed.append(tensor)
        self.borrowed_tensors = tuple(borrowed)

    @classmethod
    def from_sglang_model(cls, model, *, decode_mode: bool = False) -> Glm53FlashMegaModel:
        inner = getattr(model, "model", None)
        if inner is None or not (raw_layers := getattr(inner, "layers", None)):
            raise ValueError("GLM-5.3-Flash MegaModel requires non-empty model.model.layers")
        decoder_layers = tuple(Glm53FlashDecoderLayer(layer, layer_id=int(getattr(layer, "layer_id", idx))) for idx, layer in enumerate(raw_layers))
        from .glm53_flash_adapter import target_head_weight

        final_norm, lm_head_weight = inner.norm, target_head_weight(model)

        from sglang.srt.runtime_context import get_parallel
        from .glm53_flash_session import flash_tp_device_group, tp_sum as functional_tp_sum
        from .glm53_flash_target_logits import build_verify_vocab_shard

        parallel = get_parallel()
        tp_group = parallel.tp_group
        tp_size = int(tp_group.world_size)
        tp_group_name = None if tp_size <= 1 else flash_tp_device_group(tp_group).group_name
        tp_sum_fn = (lambda v: v) if tp_size <= 1 else partial(functional_tp_sum, group_name=tp_group_name)
        vocab_shard = None if decode_mode else build_verify_vocab_shard(model)
        return cls(
            layers=decoder_layers, final_norm_weight=final_norm.weight.detach(), final_norm_eps=float(final_norm.variance_epsilon),
            final_norm_bias=_effective_norm_bias(final_norm), lm_head_weight=lm_head_weight,
            tp_sum=tp_sum_fn, tp_size=tp_size, tp_group_name=tp_group_name, decode_mode=decode_mode, vocab_shard=vocab_shard,
        )

    def _embed(self, capture, bindings, input_ids: torch.Tensor) -> torch.Tensor:
        if (embedding := bindings.embedding) is None:
            raise RuntimeError("GLM-5.3-Flash MegaModel requires bindings.embedding")
        return embedding(input_ids)

    def supports_vocab_shard(self) -> bool:
        return not self.decode_mode and self.vocab_shard is not None and self.tp_size > 1

    def _lm_head(self, capture, bindings, final_hidden: torch.Tensor, *, use_vocab_shard: bool = False):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from .glm53_flash_target_logits import pack_vocab_shards, vocab_gather

        del bindings
        retain_hidden = None if self.decode_mode else final_hidden
        if retain_hidden is not None and hasattr(capture, "retain_output"):
            capture.retain_output(retain_hidden)
        local_logits = F.linear(final_hidden, self.lm_head_weight)
        if use_vocab_shard and self.supports_vocab_shard():
            return LogitsProcessorOutput(
                next_token_logits=local_logits,
                next_token_logits_vocab_shard=self.vocab_shard,
                hidden_states=retain_hidden,
            )
        full_logits = pack_vocab_shards(local_logits, vocab_gather(local_logits, size=self.tp_size, group_name=self.tp_group_name), self.tp_size) if (self.tp_size > 1 and self.tp_group_name is not None) else local_logits
        full_logits_fp32 = cast_tensor(full_logits, torch.float32)
        return LogitsProcessorOutput(next_token_logits=full_logits_fp32, hidden_states=retain_hidden)

    def forward(self, bindings, *, use_vocab_shard: bool = False):
        """Run the complete 45-layer forward pass inside an active Blade capture."""
        from bladert.graph.capture import UnsupportedNativeCapture, current_capture, layer_scope

        if (capture := current_capture()) is None:
            raise UnsupportedNativeCapture("GLM-5.3-Flash MegaModel forward requires an active Blade capture")
        with layer_scope("embed"):
            hidden = self._embed(capture, bindings, bindings._runner_slot("input_ids"))
        residual = Glm53FlashMhc.expand_streams(hidden)
        with layer_scope(f"layer_{self.layers[0].layer_id}"):
            attn_in, h_res_a, h_post_a = self.layers[0].mhc.attn_pre(capture, residual)
        last_idx = len(self.layers) - 1
        for idx, layer in enumerate(self.layers):
            with layer_scope(f"layer_{layer.layer_id}"):
                attn_out = layer.attention.forward(capture, attn_in, bindings, self.tp_sum)
                ffn_in, residual, h_res_f, h_post_f, dense_pre_quant = layer.mhc.attn_post_to_ffn_pre(
                    capture, attn_out, residual, h_res_a, h_post_a, allow_dense_mxfp8=not layer.is_sparse_mlp,
                )
                ffn_out = layer.mlp.forward(capture, ffn_in, self.tp_sum) if layer.is_sparse_mlp else layer.mlp.forward(capture, ffn_in, self.tp_sum, pre_quant=dense_pre_quant)
                if idx < last_idx:
                    attn_in, residual, h_res_a, h_post_a = layer.mhc.ffn_post_to_next_attn_pre(capture, ffn_out, residual, h_res_f, h_post_f, self.layers[idx + 1].mhc)
                else:
                    residual = layer.mhc.apply_post(capture, ffn_out, residual, h_res_f, h_post_f)
        with layer_scope("final_norm"):
            final_hidden = _rms_norm(Glm53FlashMhc.contract_streams(residual), self.final_norm_weight, self.final_norm_eps, bias=self.final_norm_bias)
        with layer_scope("lm_head"):
            return self._lm_head(capture, bindings, final_hidden, use_vocab_shard=use_vocab_shard)


__all__ = ["Glm53FlashMegaModel"]
