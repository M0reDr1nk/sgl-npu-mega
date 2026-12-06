"""MTP runtime classes for the GLM-5.2 MegaKernel.

Kept separate from ``glm5_2_kernel`` so the target kernel does not import the
MTP graph/model stack. ``glm5_2`` re-exports the public classes as a facade.
"""

from dataclasses import dataclass

import torch
from torch import nn

from sgl_npu_mega.models.glm52 import glm5_2_state_dict
from sgl_npu_mega.models.glm52 import glm5_2_weights
from sgl_npu_mega.models.glm52.glm5_2_kernel import Glm52MegaKernel
from sgl_npu_mega.models.glm52.glm5_2_model import Embedding
from sgl_npu_mega.models.glm52.glm5_2_mtp import (
    Glm52MTPDraftOutput,
    Glm52MTPModel,
    Glm52MTPProposer,
)
from sgl_npu_mega.models.glm52.glm5_2_mtp_graph import Glm52MTPGraphRunner
from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo, ModelArgsGLM5

class _Glm52MTPRuntimeModel(nn.Module):
    """Only the modules needed by the SGLang NextN worker."""

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        tp_size: int,
        tp_rank: int,
    ) -> None:
        super().__init__()
        # Keep the embedding lookup inside the MegaKernel MTP DAG.  SGLang
        # passes the target-shared embedding Parameter through the MTP weight
        # dictionary; load_state_dict(assign=True) below binds this module to
        # that exact storage instead of allocating a second table.
        self.embed_tokens = Embedding(
            model_args.vocab_size,
            model_args.hidden_size,
            1,
            0,
        )
        self.mtp_model = Glm52MTPModel(
            model_args,
            tp_size=tp_size,
            tp_rank=tp_rank,
        )

    def forward(self, *args, **kwargs) -> None:
        """Reject direct calls: this module only groups the MTP submodules."""
        del args, kwargs
        raise NotImplementedError(
            "_Glm52MTPRuntimeModel is a container; call embed_tokens or "
            "mtp_model instead."
        )


class _Glm52SGLangMTPProposer(Glm52MTPProposer):
    """One-step proposer that leaves logits and sampling to SGLang.

    The upstream proposer used by ``test_glm52_mtp.py`` owns an autoregressive loop,
    executes the MTP vocabulary head and samples with argmax.  SGLang already
    performs that loop and must preserve its logits processor and sampler, so
    this adapter stops after the selected recurrent hidden states.  It keeps
    the upstream call signature so ``Glm52MTPGraphRunner`` can be reused
    without changing the reorganized MTP modules.
    """

    # forward_mtp_sequence supplies one row per request at every recurrent
    # step. Rows are already in batch order and decode positions are strictly
    # positive, so the generic gather and position-zero masking are redundant.
    identity_recurrent_sampling = True
    skip_position_zero_mask = True
    # final_positions for num_spec_steps > 1 aliases the upstream per-step
    # metadata (next_batch_infos[*].index_rope_positions), which is NOT
    # produced by this DAG and therefore must not enter retainedOutputIndices.
    # Mirror the fused proposer's contract: keep graph-external positions out
    # of the retained output set (fixes "Retained output is not present in
    # the captured graph" on the first sequence-stream capture).
    positions_are_metadata = True

    def forward(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        *,
        next_batch_infos=None,
        draft_token_ids_tensor: torch.Tensor | None = None,
        later_sample_indices: torch.Tensor | None = None,
        position_zero: torch.Tensor | None = None,
        return_step_logits: bool = False,
    ) -> Glm52MTPDraftOutput:
        if num_spec_steps > 1:
            # The fused SGLang path is restricted to a linear top-k=1 chain,
            # so its recurrent sampling is exactly the native proposer's
            # argmax loop.  Keep the one-step phase adapter below for the
            # ordinary path where SGLang owns logits processing.
            return super().forward(
                first_batch_info=first_batch_info,
                input_ids=input_ids,
                positions=positions,
                target_hidden_states=target_hidden_states,
                token_indices_to_sample=token_indices_to_sample,
                num_spec_steps=num_spec_steps,
                next_batch_infos=next_batch_infos,
                draft_token_ids_tensor=draft_token_ids_tensor,
                later_sample_indices=later_sample_indices,
                position_zero=position_zero,
                return_step_logits=return_step_logits,
            )
        if num_spec_steps != 1:
            raise ValueError(f"num_spec_steps must be positive, got {num_spec_steps}.")
        if return_step_logits:
            raise ValueError("SGLang owns MTP logits processing.")
        if draft_token_ids_tensor is None:
            raise ValueError("draft_token_ids_tensor must be preallocated.")
        if draft_token_ids_tensor.shape != (
            num_spec_steps,
            token_indices_to_sample.numel(),
        ):
            raise ValueError(
                "Invalid draft token buffer shape: "
                f"got={tuple(draft_token_ids_tensor.shape)}, expected="
                f"{(num_spec_steps, token_indices_to_sample.numel())}."
            )

        token_hidden = self.token_embedder(input_ids)
        _, recurrent_hidden_states, _ = self.mtp_model(
            first_batch_info,
            positions,
            token_hidden,
            target_hidden_states,
            position_zero=position_zero,
            spec_step_idx=0,
            prev_topk_indices=None,
            force_reuse_topk=False,
        )
        selected_hidden_states = self._select_rows(
            recurrent_hidden_states,
            token_indices_to_sample,
        )
        selected_positions = self._select_rows(positions, token_indices_to_sample)
        return Glm52MTPDraftOutput(
            # The buffer is part of the upstream output contract but is not
            # consumed by the SGLang phase API.
            token_ids=draft_token_ids_tensor.swapaxes(0, 1),
            final_hidden_states=selected_hidden_states,
            final_positions=selected_positions.reshape(-1),
            first_topk_indices=None,
            step_logits=None,
        )


@dataclass
class Glm52MTPPhaseOutput:
    """Hidden states and DSA top-k indices produced by one MTP phase."""

    hidden_states: torch.Tensor
    dsa_topk_indices: torch.Tensor | None


def map_sglang_mtp_weight_name(name, mtp_start_layer_idx, num_mtp_layers):
    """Map post-processed SGLang NextN names to this runtime's names."""
    if name.startswith(("mtp_model.", "embed_tokens.")):
        return name

    # Prefix rewrites shared by every non-layer MTP tensor.
    prefix_map = {
        "model.embed_tokens.": "embed_tokens.",
        "lm_head.": "mtp_model.layers.0.shared_head.head.",
        "model.shared_head.": "mtp_model.layers.0.shared_head.",
        "model.enorm.": "mtp_model.layers.0.enorm.",
        "model.hnorm.": "mtp_model.layers.0.hnorm.",
        "model.eh_proj.": "mtp_model.layers.0.eh_proj.",
        "model.decoder.": "mtp_model.layers.0.mtp_block.",
    }
    for prefix, target_prefix in prefix_map.items():
        if name.startswith(prefix):
            return target_prefix + name[len(prefix):]

    layer_prefix = "model.layers."
    if not name.startswith(layer_prefix):
        return None
    layer_text, relative_name = name[len(layer_prefix):].split(".", 1)
    layer_offset = int(layer_text) - mtp_start_layer_idx
    if not 0 <= layer_offset < num_mtp_layers:
        return None
    if relative_name.startswith("embed_tokens."):
        return None
    local_prefix = f"mtp_model.layers.{layer_offset}."
    if not relative_name.startswith(
        ("enorm.", "hnorm.", "eh_proj.", "shared_head.")
    ):
        relative_name = "mtp_block." + relative_name
    return local_prefix + relative_name


class Glm52MTPMegaKernel(Glm52MegaKernel):
    """Standalone MegaKernel runtime for an SGLang GLM-5.2 NextN worker.

    Unlike ``Glm52MegaKernel``, this class never constructs the target model's
    body/final norm/LM head. It owns the MTP layers plus a lightweight BlockRT
    embedding module whose Parameter aliases the target MegaKernel embedding
    storage. The lookup therefore executes inside the MTP DAG without a second
    embedding allocation.
    """

    # Deliberately skip Glm52MegaKernel.__init__: it builds the target
    # body/final norm/LM head and its weight plan, which this runtime must
    # never construct. The MTP state below is initialized independently.
    def __init__(  # pylint: disable=super-init-not-called
        self,
        model_args: ModelArgsGLM5,
        weight_dict,
        tp_size: int = 1,
        tp_rank: int = 0,
    ) -> None:
        if int(model_args.num_nextn_predict_layers) <= 0:
            raise ValueError(
                "Glm52MTPMegaKernel requires num_nextn_predict_layers > 0"
            )
        self.weight_dict = weight_dict
        self.device_id = torch.npu.current_device()
        self.model_args = model_args
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        with torch.device("meta"):
            self.model = _Glm52MTPRuntimeModel(
                model_args,
                tp_size=tp_size,
                tp_rank=tp_rank,
            )
        device = torch.npu.current_stream().device
        with torch.device(device):
            self.load_weights(weight_dict)
            rotation = weight_dict.get("rot.weight")
            if rotation is not None:
                expected = (model_args.hidden_size, model_args.hidden_size)
                if tuple(rotation.shape) != expected or rotation.dtype != torch.bfloat16:
                    raise ValueError(f"Expected draft rotation {expected}/bfloat16")
                rotation = rotation.to(device).contiguous()
                for layer in self.model.mtp_model.layers:
                    layer.hidden_rotation = rotation

        self.param_dict = dict(self.model.named_parameters())
        self._mtp_proposer = getattr(self, "suffix_proposer", _Glm52SGLangMTPProposer)(
            self.model.mtp_model,
            token_embedder=self.model.embed_tokens,
        )
        num_experts = int(getattr(model_args, "n_routed_experts", 0))
        self._mtp_graph_runner = Glm52MTPGraphRunner(
            proposer=self._mtp_proposer,
            device_id=self.device_id,
            num_experts=num_experts,
            skip_steps=2 if num_experts else 0,
            cache_capacity=16,
        )
        self._all_token_indices = {}

    def map_sglang_mtp_weight_name(self, name: str) -> str | None:
        """Map post-processed SGLang NextN names to this runtime's names."""
        return map_sglang_mtp_weight_name(
            name,
            int(self.model.mtp_model.mtp_start_layer_idx),
            int(self.model.mtp_model.num_mtp_layers),
        )

    def load_weights(self, weights_dict) -> None:
        mapped_weights = {}
        for source_name, tensor in dict(weights_dict).items():
            target_name = self.map_sglang_mtp_weight_name(source_name)
            if target_name is None:
                continue
            if target_name in mapped_weights:
                raise RuntimeError(
                    "Multiple SGLang MTP tensors map to the same MegaKernel "
                    f"parameter: {target_name!r}."
                )
            mapped_weights[target_name] = tensor

        print(
            "[Glm52MTPMegaKernel] mapped "
            f"{len(mapped_weights)}/{len(weights_dict)} SGLang state tensors",
            flush=True,
        )

        fix_fused_q_b_layout = getattr(self, "sglang_postprocessed_layout", False)
        sglang_postprocessed_weight_keys = (
            {
                key[: -len("weight_scale_inv")] + "weight"
                for key in mapped_weights
                if key.endswith("weight_scale_inv")
            }
            if fix_fused_q_b_layout else set()
        )

        target_sd = self.model.state_dict()
        glm5_2_weights.expand_sglang_fused_qkv_a_weights(mapped_weights, target_sd)

        q_b_hook = None
        if fix_fused_q_b_layout:
            def fix_q_b(key, source_weight, meta_t):
                if source_weight.dtype != torch.float8_e4m3fn:
                    return source_weight
                return glm5_2_state_dict.fix_q_b_square_orientation(
                    key,
                    source_weight,
                    meta_t,
                    sglang_postprocessed_weight_keys,
                    log_label="MTP q_b TP square fix",
                )
            q_b_hook = fix_q_b

        glm5_2_state_dict.install_state_dict(
            self.model,
            mapped_weights,
            target_sd,
            style="mtp",
            q_b_hook=q_b_hook,
        )

    def run_mtp_sequence(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        next_batch_infos: tuple[ForwardBatchInfo, ...] | None = None,
        return_step_logits: bool = False,
    ) -> Glm52MTPDraftOutput:
        """Run all MTP steps eagerly and return the draft output."""
        if num_spec_steps <= 0:
            raise ValueError(
                f"num_spec_steps must be positive, got {num_spec_steps}."
            )
        if num_spec_steps > 1 and (
            next_batch_infos is None
            or len(next_batch_infos) < num_spec_steps - 1
        ):
            raise ValueError(
                "A recurrent MTP sequence requires one ForwardBatchInfo for "
                "every step after the first: "
                f"num_spec_steps={num_spec_steps}, "
                f"next_batch_infos={len(next_batch_infos or ())}."
            )
        self._mtp_graph_runner._in_sequence_call = True
        try:
            output = self._mtp_graph_runner(
                first_batch_info=first_batch_info,
                input_ids=input_ids,
                positions=positions,
                target_hidden_states=target_hidden_states,
                token_indices_to_sample=token_indices_to_sample,
                num_spec_steps=num_spec_steps,
                next_batch_infos=next_batch_infos,
                return_step_logits=return_step_logits,
            )
        finally:
            self._mtp_graph_runner._in_sequence_call = False
        return output

    sglang_fused_extend_abi = 2

    def forward_mtp_sequence(
        self,
        phase: str,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        num_forward_steps: int,
        next_batch_infos: tuple[ForwardBatchInfo, ...] | None = None,
    ) -> Glm52MTPDraftOutput:
        """Run SGLang's greedy recurrent draft suffix in one MegaKernel DAG."""

        if phase != "mtp_decode":
            raise ValueError(
                "Recurrent MegaKernel MTP only supports mtp_decode, got "
                f"{phase!r}."
            )
        if previous_hidden_states.ndim != 2:
            raise ValueError(
                "previous_hidden_states must be two-dimensional, got "
                f"shape={tuple(previous_hidden_states.shape)}."
            )
        batch_size = int(input_ids.numel())
        if previous_hidden_states.shape[0] != batch_size:
            raise ValueError(
                "previous_hidden_states must match the recurrent MTP input: "
                f"rows={previous_hidden_states.shape[0]}, tokens={batch_size}."
            )

        index_key = (batch_size, input_ids.device)
        token_indices_to_sample = self._all_token_indices.get(index_key)
        if token_indices_to_sample is None:
            token_indices_to_sample = torch.arange(
                batch_size,
                device=input_ids.device,
                dtype=torch.int64,
            )
            self._all_token_indices[index_key] = token_indices_to_sample

        return self.run_mtp_sequence(
            first_batch_info=first_batch_info,
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=previous_hidden_states,
            token_indices_to_sample=token_indices_to_sample,
            num_spec_steps=num_forward_steps,
            next_batch_infos=next_batch_infos,
            return_step_logits=False,
        )

    def forward_mtp_phase(
        self,
        phase: str,
        batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        prev_dsa_topk_indices: torch.Tensor | None = None,
        capture_dsa_topk_indices: bool = False,
    ) -> Glm52MTPPhaseOutput:
        """Run one MTP phase and return hidden states plus optional DSA top-k indices."""
        del phase, prev_dsa_topk_indices
        if (
            previous_hidden_states.ndim != 2
            or previous_hidden_states.shape[0] != input_ids.numel()
        ):
            raise ValueError(
                "previous_hidden_states must match the flattened MTP token "
                "layout, got "
                f"shape={tuple(previous_hidden_states.shape)}, "
                f"num_tokens={input_ids.numel()}."
            )
        if capture_dsa_topk_indices:
            raise ValueError(
                "The SGLang one-step MTP phase does not export DSA top-k "
                "indices; the current integration recomputes them per step."
            )
        # SGLang performs logits processing and sampling after this call.  Ask
        # the existing one-step runner for every input row so the returned
        # normalized hidden states retain the flattened SGLang token layout.
        index_key = (int(input_ids.numel()), input_ids.device)
        token_indices_to_sample = self._all_token_indices.get(index_key)
        if token_indices_to_sample is None:
            token_indices_to_sample = torch.arange(
                input_ids.numel(),
                device=input_ids.device,
                dtype=torch.int64,
            )
            self._all_token_indices[index_key] = token_indices_to_sample
        output = self.run_mtp_sequence(
            first_batch_info=batch_info,
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=previous_hidden_states,
            token_indices_to_sample=token_indices_to_sample,
            num_spec_steps=1,
            next_batch_infos=None,
            return_step_logits=False,
        )
        return Glm52MTPPhaseOutput(
            hidden_states=output.final_hidden_states[: input_ids.numel()],
            dsa_topk_indices=None,
        )

    def clear_graph_cache(self) -> None:
        self._mtp_graph_runner.clear()
        fused = getattr(self, "_fused_extend_graph_runner", None)
        if fused is not None:
            fused.graph_cache.clear()
            self._fused_extend_graph_runner = None
            self._fused_extend_bindings = {}

    def close(self) -> None:
        """Release graph caches and MTP helpers."""
        self.clear_graph_cache()
        self._all_token_indices.clear()
        self._mtp_proposer = None
        self._mtp_graph_runner = None
