"""DAG runner for the original GLM-5.2 MTP proposer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo
from sgl_npu_mega.models.glm52.glm5_2_mtp import (
    Glm52MTPDraftOutput,
    Glm52MTPProposer,
)
from blockrt.runtime.model_cache import ModelCache
from blockrt.runtime.tracer import DAGCapture

_MASK64 = 0xFFFFFFFFFFFFFFFF
_GOLDEN = 0x9E3779B97F4A7C15


def _mix(value: int, item: int) -> int:
    value ^= item + _GOLDEN + (value << 6) + (value >> 2)
    return value & _MASK64


@dataclass(frozen=True)
class Glm52MTPGraphCacheKey:
    batch_size: int
    first_num_tokens: int
    num_spec_steps: int
    num_mtp_layers: int
    first_batch_info_hash: int
    next_batch_infos_hash: int
    return_step_logits: bool

    def hash(self) -> int:
        value = 0
        for item in (
            self.batch_size,
            self.first_num_tokens,
            self.num_spec_steps,
            self.num_mtp_layers,
            self.first_batch_info_hash,
            self.next_batch_infos_hash,
            int(self.return_step_logits),
        ):
            value = _mix(value, int(item))
        return value


class Glm52MTPGraphRunner(nn.Module):
    """Run ``Glm52MTPProposer`` through DAGCapture and ModelCache."""

    def __init__(
        self,
        proposer: Glm52MTPProposer,
        *,
        device_id: int | None = None,
        num_experts: int = 256,
        skip_steps: int = 2,
        cache_capacity: int = 16,
    ) -> None:
        super().__init__()
        self.proposer = proposer
        self.device_id = (
            torch.npu.current_device() if device_id is None else device_id
        )
        self.num_experts = num_experts
        self.skip_steps = skip_steps if num_experts else 0
        self.graph_cache = ModelCache(capacity=cache_capacity)
        self._outputs: dict[int, Glm52MTPDraftOutput] = {}
        self._draft_token_buffers: dict[int, torch.Tensor] = {}
        self._later_sample_indices: dict[int, torch.Tensor] = {}

    def _capture(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        next_batch_infos: Sequence[ForwardBatchInfo] | None,
        draft_token_ids_tensor: torch.Tensor,
        later_sample_indices: torch.Tensor | None,
        return_step_logits: bool,
    ) -> tuple[Any, Glm52MTPDraftOutput]:
        position_zero = torch.tensor(0,dtype=positions.dtype,device=positions.device)
        #=========
        # with MTPDAGGapAudit():
        #==========
        with DAGCapture() as capture:
            output = self.proposer(
                first_batch_info=first_batch_info,
                input_ids=input_ids,
                positions=positions,
                target_hidden_states=target_hidden_states,
                token_indices_to_sample=token_indices_to_sample,
                num_spec_steps=num_spec_steps,
                next_batch_infos=next_batch_infos,
                draft_token_ids_tensor = draft_token_ids_tensor,
                later_sample_indices = later_sample_indices,
                position_zero = position_zero,
                return_step_logits=return_step_logits,
                )
            # These tensors cross the MegaKernel/SGLang ABI.  They are graph
            # outputs even when no later captured op consumes them, and their
            # eager storage must stay alive for SGLang's tree construction.
            capture.retain_output(output.token_ids)
            capture.retain_output(output.final_hidden_states)
            if not getattr(self.proposer, "positions_are_metadata", False):
                capture.retain_output(output.final_positions)
            # Fused extend keeps metadata alive through the cached output;
            # graph-external raw positions must NOT enter retainedOutputIndices.
        #=============

        graph = capture.build(
            device_id=self.device_id,
            callback="libskip_inactive_callback.so",
            num_experts=self.num_experts,
            skip_steps=self.skip_steps,
            enable_static_fusion=True,
        )
        return graph, output

    def forward(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        *,
        next_batch_infos: Sequence[ForwardBatchInfo] | None = None,
        return_step_logits: bool = False,
    ) -> Glm52MTPDraftOutput:
        key = Glm52MTPGraphCacheKey(
            batch_size=token_indices_to_sample.numel(),
            first_num_tokens=input_ids.numel(),
            num_spec_steps=num_spec_steps,
            num_mtp_layers=self.proposer.mtp_model.num_mtp_layers,
            first_batch_info_hash=0,
            next_batch_infos_hash=len(next_batch_infos or ()),
            return_step_logits=return_step_logits,
        )
        key_hash = key.hash()
        batch_size = token_indices_to_sample.numel()

        draft_token_ids_tensor = self._draft_token_buffers.get(key_hash)
        later_sample_indices = self._later_sample_indices.get(key_hash)

        if draft_token_ids_tensor is None:
            draft_token_ids_tensor = torch.empty(
                (num_spec_steps + int(getattr(self.proposer, "include_seed_in_output", False)), batch_size),
                dtype=torch.int,
                device=input_ids.device,
            )
            self._draft_token_buffers[key_hash] = draft_token_ids_tensor

        if num_spec_steps > 1 and later_sample_indices is None:
            later_sample_indices = torch.arange(
                batch_size,
                dtype=torch.int64,
                device=input_ids.device,
            )
            self._later_sample_indices[key_hash] = later_sample_indices

        # Cached graphs bind external tensor addresses. Reuse the same input
        # buffers and update their contents in place between calls.
        graph = self.graph_cache.get_graph(key)
        if graph is None:
            graph, output = self._capture(
                first_batch_info,
                input_ids,
                positions,
                target_hidden_states,
                token_indices_to_sample,
                num_spec_steps,
                next_batch_infos,
                draft_token_ids_tensor,
                later_sample_indices,
                return_step_logits,
            )
            self.graph_cache.insert_graph(key, graph)
            self._outputs[key_hash] = output
            torch.npu.synchronize()
            print("[forward]cached graph", flush=True)
        graph.run()
        # MegaKernel joins its private AICore stream back into the caller's
        # stream with a device-side completion event.  Consumers submitted by
        # SGLang therefore remain ordered without blocking the Python thread.
        return self._outputs[key_hash]


__all__ = [
    "Glm52MTPGraphCacheKey",
    "Glm52MTPGraphRunner",
]
