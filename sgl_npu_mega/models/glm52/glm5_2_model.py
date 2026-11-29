"""GLM5.2 model — top-level transformer composed of decoder layers.

Parameter naming follows the HuggingFace / vLLM convention exactly::

    model.embed_tokens.weight
    model.layers.{i}.self_attn.q_a_proj.weight
    model.layers.{i}.mlp.w13_weight          # MoE routed experts (stacked)
    model.layers.{i}.mlp.w2_weight
    model.norm.weight
    lm_head.weight                            # NOT under ``model.``

This is achieved by wrapping the transformer body (embed / layers / norm)
in an inner ``_Glm52ModelCore`` submodule assigned to ``self.model`` —
mirroring vLLM's ``DeepseekV2ForCausalLM.model = DeepseekV2Model(...)``.

Each leaf module accepts a ``prefix`` parameter matching its full HF
checkpoint key path (including the ``model.`` prefix) and implements
``load_weights(hf_dict)`` for self-contained weight loading.

Usage::

    model = Glm52MegaModel(model_args, weights_dict=weight_dict)
    logits = model.forward(forward_batch_info, input_ids, positions)

Reference: vLLM ``DeepseekV2ForCausalLM`` / ``DeepseekV2Model``.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from sgl_npu_mega.models.glm52.glm5_2_layer import Glm52DecoderLayer
from sgl_npu_mega.layers.layernorm import RMSNorm
from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo, ModelArgsGLM5
from sgl_npu_mega.layers.linear import ParallelLinear
from sgl_npu_mega.layers.communicator import AllReduce
from blade.graph.capture.registry import _set_layer_id, _reset_layer_id


# ============================================================================
#  Embedding
# ============================================================================

class Embedding(nn.Module):
    """Token embedding via gather."""

    def __init__(self, vocab_size: int, hidden_size: int, tp_size=1, tp_rank=0):
        super().__init__()
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.global_vocab_size = vocab_size
        self.local_vocab_size = vocab_size // tp_size

        self.vocab_start = (
            tp_rank * self.local_vocab_size
        )

        self.vocab_end = (
            self.vocab_start
            + self.local_vocab_size
        )

        self.weight = nn.Parameter(
            torch.empty(self.local_vocab_size, hidden_size, dtype=torch.bfloat16),
        )

        if tp_size > 1:
            self.all_reduce = AllReduce(tp_size)

    def forward(self, indices: Tensor) -> Tensor:
        # Keep the TP=1 path as a single capture-aware operator.  Applying
        # ordinary PyTorch masking to gather_v2's capture-time placeholder
        # would evaluate outside the Mega graph and disconnect the embedding
        # tensor (also retained as the layer-0 residual) from its producer.
        if self.tp_size == 1:
            return torch.ops.mk_ascendc.gather_v2(self.weight, indices)

        if indices.dtype != torch.int64:
            raise ValueError("TP embedding requires int64 token IDs")
        local_indices, mask = torch.ops.mk_ascendc.mask_embedding(
            indices.reshape(-1, 1), self.vocab_start, self.vocab_end,
            0, self.global_vocab_size, self.global_vocab_size,
        )
        output = torch.ops.mk_ascendc.gather_v2(self.weight, local_indices.reshape(-1))
        output = output.reshape(-1, self.weight.shape[-1])
        zero = torch.zeros(1, dtype=self.weight.dtype, device=self.weight.device)
        output = torch.ops.mk_ascendc.masked_fill(output, mask, zero)
        return self.all_reduce(output).reshape(*indices.shape, self.weight.shape[-1])


# ============================================================================
#  Inner transformer body — corresponds to vLLM's DeepseekV2Model.
#  Wrapped so that ``named_parameters()`` produces the ``model.`` prefix.
# ============================================================================

class _Glm52ModelCore(nn.Module):
    """Inner transformer: embed_tokens → [decoder layers] → norm.

    Holds the parameters that in HF / vLLM checkpoints live under the
    ``model.`` prefix (everything except ``lm_head``).
    """

    def __init__(self, model_args: ModelArgsGLM5,
                 tp_size: int = 1, tp_rank: int = 0,
                 ep_size: int = 1, ep_rank: int = 0,
                 vllm_ascend_weights: bool = False):
        super().__init__()
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.embed_tokens = Embedding(
            model_args.vocab_size, model_args.hidden_size,
            tp_size if vllm_ascend_weights else 1,
            tp_rank if vllm_ascend_weights else 0,
        )  # vLLM supplies vocabulary shards; SGLang supplies a replicated table.
        self.norm = RMSNorm(
            model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16,
        )

        layers = []
        for i in range(model_args.num_hidden_layers):
            is_moe = i >= model_args.first_k_dense_replace
            layers.append(Glm52DecoderLayer(
                model_args, is_moe_layer=is_moe, layer_id=i,
                prefix=f"model.layers.{i}",
                tp_size=self.tp_size, tp_rank=self.tp_rank,
                ep_size=self.ep_size, ep_rank=self.ep_rank,
            ))
        self.layers = nn.ModuleList(layers)

    def forward(
        self,
        forward_batch_info: ForwardBatchInfo,
        input_ids: Optional[Tensor] = None,
        positions: Optional[Tensor] = None,
        intermediate_tensors: Optional[Dict[str, Tensor]] = None,
        inputs_embeds: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if intermediate_tensors is not None:
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        else:
            # Tag the embedding lookup so its captured op is grouped under the
            # "embed" stage for dumping (not a decoder layer).
            _embed_token = _set_layer_id("embed")
            try:
                hidden_states = (
                    inputs_embeds if inputs_embeds is not None
                    else self.embed_tokens(input_ids)
                )
            finally:
                _reset_layer_id(_embed_token)
            residual = None

        topk_indices = None
        for layer in self.layers:
            hidden_states, residual, topk_indices = layer.forward(
                forward_batch_info, positions, hidden_states, residual, topk_indices
            )

        # Tag the final RMSNorm under the "final_norm" stage.
        _norm_token = _set_layer_id("final_norm")
        try:
            hidden_states, _ = self.norm(hidden_states, residual)
        finally:
            _reset_layer_id(_norm_token)
        return hidden_states


# ============================================================================
#  Top-level model — corresponds to vLLM's DeepseekV2ForCausalLM.
# ============================================================================

class Glm52MegaModel(nn.Module):
    """GLM5.2 MegaKernel model.

    Structure mirrors vLLM's ``DeepseekV2ForCausalLM``::

        self.model   →  _Glm52ModelCore  (embed_tokens / layers / norm)
        self.lm_head →  ParallelLinear

    So ``named_parameters()`` yields keys like ``model.layers.0.self_attn
    .q_a_proj.weight`` and ``lm_head.weight`` — matching HF / vLLM
    checkpoint keys directly, no name remapping needed at load time.

    Args:
        model_args: Model configuration.
        weights_dict: Optional ``{hf_key: tensor}`` dict from :class:`WeightLoader`.
            If provided, ``load_weights()`` is called at the end of ``__init__``.

    Module ``prefix`` convention (matching HF checkpoint keys verbatim):
    ========================  =====================================
    Module                    ``prefix``
    ========================  =====================================
    ``Glm52DecoderLayer``     ``model.layers.{i}``
    ``Glm52Attention``        ``model.layers.{i}.self_attn``
    ``Glm52DenseMLP``         ``model.layers.{i}.mlp``
    ``Glm52MoE``              ``model.layers.{i}.mlp``
    ========================  =====================================
    """

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        weights_dict: Optional[Dict[str, Tensor]] = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int = 1,
        ep_rank: int = 0,
        vllm_ascend_weights: bool = False,
    ):
        super().__init__()
        self.tp_rank = tp_rank
        self.model_args = model_args

        # Transformer body — produces the ``model.`` prefix in param names.
        self.model = _Glm52ModelCore(
            model_args, tp_size=tp_size, tp_rank=tp_rank,
            ep_size=ep_size, ep_rank=ep_rank,
            vllm_ascend_weights=vllm_ascend_weights,
        )
        # LM head stays at top level (HF stores it as ``lm_head.weight``).
        self.lm_head = ParallelLinear(
            model_args.hidden_size, model_args.vocab_size, "col",
            tp_size=tp_size, tp_rank=tp_rank,
        )

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(
        self,
        forward_batch_info: ForwardBatchInfo,
        input_ids: Optional[Tensor] = None,
        positions: Optional[Tensor] = None,
        intermediate_tensors: Optional[Dict[str, Tensor]] = None,
        inputs_embeds: Optional[Tensor] = None,
    ) -> Tensor:
        hidden_states = self.model(
            forward_batch_info, input_ids, positions,
            intermediate_tensors, inputs_embeds,
        )
        # Tag the LM head under the "lm_head" stage for dumping.
        _lm_token = _set_layer_id("lm_head")
        try:
            return self.lm_head(hidden_states)
        finally:
            _reset_layer_id(_lm_token)
