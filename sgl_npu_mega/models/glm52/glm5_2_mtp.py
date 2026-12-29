"""GLM-5.2 multi-token prediction (MTP) proposer and draft head."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import torch
from torch import nn
import torch_npu

from bladert.graph.capture import current_capture

from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5, ForwardBatchInfo
from sgl_npu_mega.layers.layernorm import RMSNorm
from sgl_npu_mega.models.glm52.glm5_2_layer import Glm52DecoderLayer
from sgl_npu_mega.layers.linear import Linear, ParallelLinear
from sgl_npu_mega.models.glm52.constraints import MAX_SERVING_BATCH_SIZE

_DRAFT_SEGMENTS = {
    1: 8,
    2: 8,
    3: 16,
    4: 16,
    **{bs: 8 for bs in range(5, MAX_SERVING_BATCH_SIZE + 1)},
}
_DRAFT_VOCAB = 154880


def _draft_argmax(logits):
    """Select the first maximum in each Draft vocabulary row as an INT32 token."""
    capture = current_capture() if logits.device.type == 'npu' else None
    if capture is None:
        return logits.argmax(dim=-1).to(torch.int32)

    from bladert.graph.compile.scheduling import SCHEDULING_MODE

    segments = _DRAFT_SEGMENTS.get(logits.shape[0]) if logits.ndim == 2 else None
    if (SCHEDULING_MODE in ('static', 'dynamic') and segments is not None
            and logits.shape[1] == _DRAFT_VOCAB and logits.dtype == torch.bfloat16
            and logits.is_contiguous()
            and torch.npu.get_device_name(logits.device).startswith('Ascend950')):
        batch, width = logits.shape
        segment_width = width // segments
        offsets = torch.arange(0, width, segment_width, dtype=torch.int64, device=logits.device)
        values, indices = torch.max(logits.reshape(batch * segments, segment_width), dim=1)
        absolute = (
            indices.reshape(-1, 1) + offsets.repeat(batch).reshape(-1, 1)
        ).reshape(batch, segments)
        # Select the first winning segment to preserve Torch's tie behavior.
        winner = values.reshape(batch, segments).argmax(dim=1).reshape(batch, 1)
        selected = torch.gather(absolute, 1, winner).reshape(batch)
        return torch_npu.npu_dtype_cast(selected, torch.int32)

    return torch_npu.npu_dtype_cast(logits.argmax(dim=1), torch.int32)


def _write_draft_token(buffer, step, token):
    index = torch.full((1, 1), step, dtype=torch.int64, device=buffer.device)
    token = token.reshape(-1)
    if token.dtype != buffer.dtype:
        token = torch_npu.npu_dtype_cast(token, buffer.dtype)
    return torch_npu.npu_scatter_nd_update_(buffer, index, token.reshape(1, -1))


def _draft_token_rows(buffer, capture):
    if capture is None or (buffer.dtype == torch.int32 and 1 <= buffer.shape[1] <= 4):
        return []
    return None


def _record_draft_token(buffer, rows, step, token, capture):
    if rows is None:
        return _write_draft_token(buffer, step, token)
    token = token.reshape(-1)
    if token.dtype != buffer.dtype:
        token = torch_npu.npu_dtype_cast(token, buffer.dtype)
    if capture is not None:
        # The next embedding reads this token before the final output is bound.
        capture.retain_output(token)
    rows.append(token)
    return buffer


def _finish_draft_tokens(buffer, rows, capture, *, start=0):
    if rows is None:
        return buffer
    if capture is None:
        return torch.stack(rows, out=buffer)
    if not capture.try_bind_output_rows(rows, buffer[start:] if start else buffer):
        for step, token in enumerate(rows, start):
            buffer = _write_draft_token(buffer, step, token)
    return buffer


@dataclass
class Glm52MTPDraftOutput:
    """Outputs of an autoregressive multi-step MTP proposal.

    ``token_ids`` is laid out as ``[batch, num_spec_steps]``.  The recurrent
    hidden state and positions are ready to seed a following MTP invocation.
    ``first_topk_indices`` is the index result computed by step 0 and reused by
    every later step.
    """

    token_ids: torch.Tensor
    final_hidden_states: torch.Tensor
    final_positions: torch.Tensor
    first_topk_indices: torch.Tensor | None
    step_logits: tuple[torch.Tensor, ...] | None = None # [bs, vocab_size]


class Glm52MTPSharedHead(nn.Module):
    """Per-MTP-layer final norm and vocabulary head.

    GLM MTP checkpoints store these parameters below
    ``model.layers.{mtp_layer}.shared_head``.  The vocabulary head is kept
    separate from the target model LM head because some checkpoints provide
    a dedicated tensor for it.
    """

    def __init__(self, model_args: ModelArgsGLM5, tp_size: int = 1, tp_rank: int = 0):
        super().__init__()
        self.norm = RMSNorm(
            model_args.hidden_size,
            model_args.rms_norm_eps,
            dtype=torch.bfloat16,
        )
        self.head = ParallelLinear(
            model_args.hidden_size,
            model_args.vocab_size,
            "col",
            tp_size=tp_size,
            tp_rank=tp_rank,
        )

    def normalize(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the shared final norm."""
        normalized, _ = self.norm(hidden_states)
        return normalized

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize hidden states and project them to logits."""
        return self.head(self.normalize(hidden_states))


class Glm52MTPDecoderLayer(nn.Module):
    """One MTP decoder layer with attention, MoE and a shared output head."""

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        layer_id: int,
        tp_size: int = 1,
        tp_rank: int = 0,
    ):
        super().__init__()
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.register_buffer("hidden_rotation", None, persistent=False)
        self.enorm = RMSNorm(model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16)
        self.hnorm = RMSNorm(model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16)
        self.eh_proj = Linear(2 * model_args.hidden_size, model_args.hidden_size)

        self.mtp_block = Glm52DecoderLayer(
            # SGLang numbers Draft cache layers locally; checkpoint names stay global.
            model_args, is_moe_layer=True, layer_id=layer_id - model_args.num_hidden_layers,
            prefix=f"model.layers.{layer_id}",
            tp_size=tp_size, tp_rank=tp_rank,
        )

        self.shared_head = Glm52MTPSharedHead(
            model_args, tp_size=tp_size, tp_rank=tp_rank,
        )

    def forward(
        self,
        forward_batch_info: ForwardBatchInfo,
        positions: torch.Tensor,
        token_hidden: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        prev_topk_indices: torch.Tensor | None = None,
        force_reuse_topk: bool | None = None,
        mask_position_zero: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run one MTP layer and return hidden states, recurrent hidden and top-k."""
        if token_hidden.shape != previous_hidden_states.shape:
            raise ValueError(
                "token_hidden and previous_hidden_states must have the same "
                f"shape, got {token_hidden.shape} and "
                f"{previous_hidden_states.shape}"
            )

        if mask_position_zero:
            mask = torch.eq(positions.reshape(-1, 1), positions.new_zeros((1,)))
            token_hidden = torch.where(mask, token_hidden.new_zeros((1,)), token_hidden)

        token_hidden, _ = self.enorm(token_hidden)
        if self.hidden_rotation is not None:
            # Match SGLang NextN: apply checkpoint QuaRot before hnorm.
            previous_hidden_states = torch.mm(previous_hidden_states, self.hidden_rotation)
        previous_hidden_states, _ = self.hnorm(previous_hidden_states)

        xx = torch.cat((token_hidden, previous_hidden_states), dim=-1)

        hidden_states = self.eh_proj(
            xx
        )

        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]

        hidden_states, residual, topk_indices = self.mtp_block(
            forward_batch_info,
            positions,
            hidden_states,
            None,
            prev_topk_indices,
            force_reuse_topk=force_reuse_topk,
        )
        hidden_states = torch.add(residual, hidden_states)
        recurrent_hidden_states = self.shared_head.normalize(hidden_states)

        # Keep the pre-final-norm value for LM-head computation and recycle the
        # post-final-norm value into the next speculative step.
        return hidden_states, recurrent_hidden_states, topk_indices


class Glm52MTPModel(nn.Module):
    """MTP model holding the NextN layers and their shared final norm."""

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        tp_size: int = 1,
        tp_rank: int = 0,
    ):
        super().__init__()
        self.num_mtp_layers = model_args.num_nextn_predict_layers
        self.mtp_start_layer_idx = model_args.num_hidden_layers
        self.index_share_for_mtp_iteration = bool(
            model_args.index_share_for_mtp_iteration
        )
        if self.num_mtp_layers <= 0:
            raise ValueError("num_nextn_predict_layers must be greater than zero")
        self.tp_rank = tp_rank
        # MTP layer ids continue after the target model's layers.
        self.layers = nn.ModuleList([
            Glm52MTPDecoderLayer(
                model_args,
                layer_id=self.mtp_start_layer_idx + offset,
                tp_size=tp_size,
                tp_rank=tp_rank,
            )
            for offset in range(self.num_mtp_layers)
        ])

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
        *,
        normalized: bool = False,
    ) -> torch.Tensor:
        """Project hidden states with the selected MTP layer's shared head."""
        current_step_idx = spec_step_idx % self.num_mtp_layers
        shared_head = self.layers[current_step_idx].shared_head
        return shared_head.head(hidden_states) if normalized else shared_head(hidden_states)

    def forward(
        self,
        forward_batch_info: ForwardBatchInfo,
        positions: torch.Tensor,
        token_hidden: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
        prev_topk_indices: torch.Tensor | None = None,
        force_reuse_topk: bool | None = None,
        mask_position_zero: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run the MTP layer selected by ``spec_step_idx``."""
        current_step_idx = spec_step_idx % self.num_mtp_layers
        layer = self.layers[current_step_idx]
        return layer(
            forward_batch_info, positions, token_hidden,
            previous_hidden_states, prev_topk_indices,
            force_reuse_topk, mask_position_zero,
        )



class Glm52MTPProposer(nn.Module):
    """Autoregressive outer loop that generates a linear MTP draft chain.

    ``first_batch_info`` and every later metadata object must reference the
    MTP layer's own KV/index caches, not the target model's cache tensors.
    """

    def __init__(
        self,
        mtp_model: Glm52MTPModel,
        token_embedder: Callable[[torch.Tensor], torch.Tensor],
    ):
        super().__init__()
        self.mtp_model = mtp_model
        self.token_embedder = token_embedder

    @staticmethod
    def _select_rows(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        if indices.dtype == torch.int32 and indices.device.type == "npu":
            indices = torch_npu.npu_dtype_cast(indices, torch.int64)
        flattened = tensor.flatten(0, 1) if tensor.ndim >= 3 else tensor
        rows = flattened.reshape(flattened.shape[0], flattened.shape[1:].numel())[indices]
        return rows.reshape(indices.shape[0], *flattened.shape[1:])

    def _select_topk_rows(
        self,
        topk_indices: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        selected = self._select_rows(topk_indices, indices)
        return selected.unsqueeze(1)

    def forward_step_hidden(
        self,
        batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        *,
        mask_position_zero: bool = True,
    ) -> torch.Tensor:
        """Run one MTP layer and return its normalized recurrent hidden states."""
        _, hidden, _ = self.mtp_model(
            batch_info,
            positions,
            self.token_embedder(input_ids),
            previous_hidden_states,
            spec_step_idx=0,
            force_reuse_topk=False,
            mask_position_zero=mask_position_zero,
        )
        return hidden

    def forward(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        *,
        # Per-step ForwardBatchInfo: attention metadata and step state.
        next_batch_infos: Sequence[ForwardBatchInfo] | None = None,
        draft_token_ids_tensor: torch.Tensor | None = None,
        later_sample_indices: torch.Tensor | None = None,
        return_step_logits: bool = False,
    ) -> Glm52MTPDraftOutput:
        """Generate draft tokens over ``num_spec_steps`` and package the output.

        The keyword list above is an explicit data-flow contract: the graph
        and serving call sites re-expand it on purpose instead of hiding it
        behind ``**kwargs``.
        """
        if num_spec_steps < 0:
            raise ValueError("num_spec_steps must be non-negative")
        batch_size = token_indices_to_sample.numel()
        if draft_token_ids_tensor is None:
            raise ValueError("draft_token_ids_tensor must be preallocated for graph execution")
        seed_columns = int(getattr(self, "include_seed_in_output", False))
        expected = (num_spec_steps + seed_columns, batch_size)
        if draft_token_ids_tensor.shape != expected:
            raise ValueError(
                f"Expected token buffer {expected}, got {draft_token_ids_tensor.shape}"
            )
        if num_spec_steps == 0:  # No MTP step: return an empty draft.
            return Glm52MTPDraftOutput(
                token_ids=torch.empty(
                    batch_size, 0, dtype=torch.int32, device=input_ids.device
                ), # [batch_size, 0]
                final_hidden_states=self._select_rows(
                    target_hidden_states, token_indices_to_sample
                ),
                final_positions=self._select_rows(positions, token_indices_to_sample),
                first_topk_indices=None,
                step_logits=() if return_step_logits else None,
            )

        if num_spec_steps > 1:
            if later_sample_indices is None:
                raise ValueError("later_sample_indices is required!")
            if next_batch_infos is None:
                raise ValueError(
                    "next_batch_infos is required when num_spec_steps > 1"
                )
            if len(next_batch_infos) < num_spec_steps - 1:
                raise ValueError(
                    "next_batch_infos does not contain every later MTP step"
                )

        step_logits: list[torch.Tensor] = []  # Logits accumulated from earlier steps.
        current_info = first_batch_info
        current_input_ids = input_ids  # Input for the next step.
        current_positions = positions
        current_hidden = target_hidden_states  # Carried into the next step.
        sample_indices = token_indices_to_sample
        seed_topk_indices = getattr(first_batch_info, "seed_topk_indices", None)
        first_topk_indices = seed_topk_indices
        capture = current_capture()
        identity_recurrent_sampling = bool(
            getattr(self, "identity_recurrent_sampling", False)
        )
        skip_position_zero_mask = bool(
            getattr(self, "skip_position_zero_mask", False)
        )

        seed_bound = (
            seed_columns and capture is not None
            and input_ids.dtype == draft_token_ids_tensor.dtype
            and input_ids.shape == (batch_size,)
            and input_ids.is_contiguous() and draft_token_ids_tensor.is_contiguous()
            and input_ids.data_ptr() == draft_token_ids_tensor.data_ptr()
        )
        rows = _draft_token_rows(draft_token_ids_tensor, capture)
        if seed_columns and capture is not None and not seed_bound:
            rows = None
        if seed_columns and not seed_bound:
            draft_token_ids_tensor = _record_draft_token(
                draft_token_ids_tensor, rows, 0, input_ids, capture
            )

        for step in range(num_spec_steps):
            token_hidden = self.token_embedder(current_input_ids)
            reuse_topk = (
                (seed_topk_indices is not None or step > 0)
                and self.mtp_model.index_share_for_mtp_iteration
            )
            # Shared QLI indices describe the first step's KV window. Short
            # contexts instead carry per-step prefix indices and real lengths.
            attention_info = (
                replace(current_info, kv_seq_len=first_batch_info.kv_seq_len)
                if reuse_topk
                and getattr(current_info, "short_context_indices", None) is None
                else current_info
            )
            logits_hidden, recycle_hidden, topk_indices = self.mtp_model(
                attention_info,
                current_positions,
                token_hidden,
                current_hidden,
                spec_step_idx=step,
                prev_topk_indices=first_topk_indices,
                force_reuse_topk=reuse_topk,
                mask_position_zero=not skip_position_zero_mask,
            )
            selected_recycle = (
                recycle_hidden
                if identity_recurrent_sampling
                else self._select_rows(recycle_hidden, sample_indices)
            ) #[X,H] [M]-->[M,H]
            # recycle_hidden is already shared_head.normalize(logits_hidden); reuse it
            # directly so each draft step avoids running a duplicate RMSNorm.
            if step + 1 == num_spec_steps and capture is not None:
                # Retain before compute_logits consumes selected_recycle, otherwise
                # intermediate release runs before final_hidden_states is returned.
                capture.retain_output(selected_recycle)
            logits = self.mtp_model.compute_logits(selected_recycle, step, normalized=True)
            if return_step_logits and capture is not None:
                capture.retain_output(logits)

            token = _draft_argmax(logits)

            draft_token_ids_tensor = _record_draft_token(
                draft_token_ids_tensor, rows, step + seed_columns, token, capture,
            )

            if return_step_logits:
                step_logits.append(logits)

            selected_positions = (
                current_positions if identity_recurrent_sampling
                else self._select_rows(current_positions.reshape(-1), sample_indices)
            )

            if step == 0 and first_topk_indices is None and topk_indices is not None:
                #sample_indices[1,8,1,2048] [B,S,N,D]
                first_topk_indices = (
                    topk_indices
                    if identity_recurrent_sampling
                    else self._select_topk_rows(topk_indices, sample_indices)
                )  # [B, 1, N, D]; stays 4-D.

            if step + 1 == num_spec_steps:
                current_hidden = selected_recycle
                current_positions = selected_positions
                break

            if step + 1 < num_spec_steps:
                current_info = next_batch_infos[step]

            current_input_ids = token
            current_hidden = selected_recycle
            # Fused decode already supplies stable metadata for every recurrent
            # step. Reuse its exact position view instead of selecting rows and
            # materializing position + 1 inside the graph.
            if identity_recurrent_sampling:
                current_positions = current_info.index_rope_positions
            else:
                position_rows = selected_positions.reshape(-1, 1)
                current_positions = torch.add(
                    position_rows, torch.ones_like(position_rows)
                ).reshape(-1)

            # sample_indices = torch.arange(batch_size, device=token.device) is prepared outside.
            # Used from the second draft step: the current position of each request.
            sample_indices = later_sample_indices
            # The first step takes [T, H] input, and sample_indices selects only
            # the end of each request; from the second step the input is [B, H],
            # one row per request. Each batch has one draft token, so the flattened
            # storage is the same at every step: [0, 1, 2, 3, ...], B entries.

        draft_token_ids_tensor = _finish_draft_tokens(
            draft_token_ids_tensor, rows, capture, start=seed_columns if seed_bound else 0,
        )
        return Glm52MTPDraftOutput(
            token_ids=draft_token_ids_tensor.swapaxes(0, 1),# [bs,step]
            final_hidden_states=current_hidden,
            final_positions=current_positions,
            first_topk_indices=first_topk_indices,
            step_logits=tuple(step_logits) if return_step_logits else None,
        )
