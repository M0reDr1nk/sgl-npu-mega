"""GLM-5.3-Flash KDA linear-attention metadata plans, cache view validation, and CausalConv capture."""

from dataclasses import dataclass
from typing import NamedTuple

import torch


class KdaVerifyMetadata(NamedTuple):
    query_start: torch.Tensor
    accepted: torch.Tensor
    conv_slots: torch.Tensor
    valid: torch.Tensor
    invalid: torch.Tensor | None
    lengths: torch.Tensor
    bounds: torch.Tensor | None
    source: torch.Tensor
    dest: torch.Tensor
    indices: torch.Tensor
    token_order: torch.Tensor
    inverse_order: torch.Tensor


class KdaVerifyMetadataPlan:
    """Unified KDA entry metadata plan supporting both Verify (width>1) and non-MTP Decode (width=1)."""

    def __init__(self, template, batch_size, width, working_slots, scratch_slots, *, decode_mode: bool = False):
        if not decode_mode and scratch_slots < batch_size:
            from bladert.graph.capture import UnsupportedNativeCapture

            raise UnsupportedNativeCapture("GLM-5.3-Flash Verify KDA requires at least one scratch slot per batch row")
        self.width = width
        self.working_slots = working_slots
        self.scratch_slots = scratch_slots
        self.decode_mode = decode_mode
        dev = template.device
        self.query_start = torch.arange(batch_size + 1, dtype=torch.int64, device=dev) * width
        self.accepted = torch.full((batch_size,), width, dtype=torch.int32, device=dev)
        self.prefix_zero = torch.zeros(1, dtype=torch.int32, device=dev)
        self.offsets = torch.arange(width, device=dev, dtype=torch.int32)
        self.rows = torch.arange(batch_size, device=dev)
        self.bounds_range = torch.arange(1, batch_size + 1, device=dev, dtype=torch.int32)
        self.token_order = self.rows if decode_mode else torch.arange(batch_size * width, device=dev, dtype=torch.int64)
        self.inverse_order = self.rows
        dest_slots = working_slots if decode_mode else scratch_slots
        self.slot_candidates = torch.arange(min(batch_size, dest_slots), device=dev, dtype=torch.int64)

    def _valid_rows(self, working, scratch, query):
        valid = (working >= 0) & (working < self.working_slots)
        if query is not None:
            valid = valid & (query[:1] == 0) & (query[1:] - query[:-1] == self.width)
        if not self.decode_mode:
            valid = valid & (scratch >= 0) & (scratch < self.scratch_slots)
        return valid

    def refresh_single(self, out, working, scratch, query):
        # A single request naturally satisfies SDK ordering; refresh all metadata slots in place.
        valid = self._valid_rows(working, scratch, query)
        out.valid.copy_(valid)
        torch.logical_not(valid, out=out.invalid)
        working_i64 = working.long()
        torch.clamp(working_i64, 0, self.working_slots - 1, out=out.source)
        if self.decode_mode:
            out.dest.copy_(out.source)
            out.indices.copy_(out.source.int())
        else:
            torch.clamp(scratch.long(), 0, self.scratch_slots - 1, out=out.dest)
            out.dest.mul_(self.width)
            torch.add(self.offsets, out.dest.int(), out=out.indices)
        out.conv_slots.copy_(working_i64)
        out.conv_slots.masked_fill_(out.invalid, -1)
        torch.mul(valid.int(), self.width, out=out.lengths)
        out.bounds[1:].copy_(out.lengths)

    def __call__(self, working, scratch, query, *, prefix_bounds=True):
        valid = self._valid_rows(working, scratch, query)
        conv_slots = torch.where(valid, working, -1).to(torch.int64)
        active_end = torch.where(valid, self.rows + 1, 0).max()
        run_rows = self.rows < active_end
        lengths = torch.where(run_rows, self.width, 0).to(torch.int32)
        bounds = (
            torch.cat((self.prefix_zero, torch.minimum(self.bounds_range, active_end.to(torch.int32)) * self.width))
            if prefix_bounds else None
        )
        if self.decode_mode:
            if self.rows.numel() > 1 and bool(((~valid) & run_rows).any().item()):
                from bladert.graph.capture import UnsupportedNativeCapture

                raise UnsupportedNativeCapture("GLM-5.3-Flash Decode KDA requires contiguous prefix valid rows")
            source = working.clamp(0, self.working_slots - 1).long()
            dest, indices = source.clone(), source.to(torch.int32)
        else:
            source = torch.where(valid, working.clamp(0, self.working_slots - 1), 0).long()
            cand = self.slot_candidates
            scratch_i64 = scratch.long()
            used = ((cand[:, None] == scratch_i64[None, :]) & valid[None, :]).any(dim=1)
            # With at least batch_size candidates, any invalid row leaves a free slot.
            safe_slot = torch.where(used, self.scratch_slots, cand).min().clamp(max=self.scratch_slots - 1)
            dest_slot = torch.where(valid, scratch_i64.clamp(0, self.scratch_slots - 1), safe_slot)
            start = dest_slot * self.width
            dest, indices = start.long(), (start[:, None].int() + self.offsets).flatten()
        return KdaVerifyMetadata(
            self.query_start, self.accepted, conv_slots, valid, (~valid if prefix_bounds else None),
            lengths, bounds, source, dest, indices, self.token_order, self.inverse_order,
        )


def KdaDecodeMetadataPlan(template, batch_size, working_slots):
    """KDA metadata plan for non-MTP Decode (width=1), reusing the unified implementation."""
    return KdaVerifyMetadataPlan(template, batch_size, 1, working_slots, working_slots, decode_mode=True)


def _detach_layer_view(tensor: torch.Tensor) -> torch.Tensor:
    """Detach ``_base`` view chains on multi-layer pools while preserving zero-copy offsets and tensor identity."""
    return tensor.detach() if getattr(tensor, "_base", None) is not None else tensor


def _validate_kda_base_cache(cache, role: str):
    if getattr(cache, "replayssm_rawv", None) is not None or len(cache.conv) != 1:
        raise ValueError(f"GLM-5.3-Flash Ascend {role} requires native KDA conv and SSM state")
    conv, temporal = cache.conv[0], cache.temporal
    if (
        conv.ndim != 3 or not conv.shape[0] or conv.dtype != torch.bfloat16
        or temporal.ndim != 4 or temporal.dtype != torch.float32
        or conv.shape[0] != temporal.shape[0] or temporal.shape[-1] != temporal.shape[-2]
        or conv.shape[-1] != 3 * temporal.shape[1] * temporal.shape[2] or temporal.device != conv.device
    ):
        raise ValueError(f"GLM-5.3-Flash Ascend {role} KDA cache geometry is unsupported")
    return conv, temporal


@dataclass(frozen=True)
class AscendVerifyKDALayer:
    """Bind Verify-mode conv history, FP32 recurrent states, and speculative draft scratch buffers."""

    conv: torch.Tensor
    temporal: torch.Tensor
    temporal_scratch: torch.Tensor

    @classmethod
    def from_native_cache(cls, cache):
        scratch = getattr(cache, "intermediate_ssm", None)
        if scratch is None:
            raise ValueError("GLM-5.3-Flash Ascend Verify requires full SSM scratch")
        conv, temporal = _validate_kda_base_cache(cache, "Verify")
        if (
            scratch.ndim != 5 or scratch.shape[2:] != temporal.shape[1:]
            or not scratch.shape[0] or not scratch.shape[1] or conv.shape[1] != scratch.shape[1] + 2
            or scratch.dtype != temporal.dtype or scratch.device != conv.device
        ):
            raise ValueError("GLM-5.3-Flash Ascend Verify cache geometry is unsupported")
        return cls(_detach_layer_view(conv), _detach_layer_view(temporal), _detach_layer_view(scratch))


@dataclass(frozen=True)
class AscendDecodeKDALayer:
    """Bind non-MTP Decode conv history and FP32 recurrent state pools (no scratch buffer)."""

    conv: torch.Tensor
    temporal: torch.Tensor

    @classmethod
    def from_native_cache(cls, cache):
        conv, temporal = _validate_kda_base_cache(cache, "Decode")
        if conv.shape[1] < 3:
            raise ValueError("GLM-5.3-Flash Ascend Decode KDA cache geometry is unsupported")
        return cls(_detach_layer_view(conv), _detach_layer_view(temporal))


def _causal_update(x, weight, conv_states, query_start, cache_indices, accepted):
    from bladert.graph.capture import current_capture

    capture = current_capture()
    if capture is not None:
        from sgl_npu_mega.models.glm53_flash.operators.glm53_flash_kda_ops import record_glm53_flash_causal_conv

        return record_glm53_flash_causal_conv(capture, x, weight, conv_states, query_start, cache_indices, accepted)

    from sgl_kernel_npu.operators.mamba import causal_conv1d

    return causal_conv1d(
        x, weight, conv_states=conv_states, query_start_loc=query_start, cache_indices=cache_indices,
        num_accepted_tokens=accepted, activation_mode=1, pad_slot_id=-1, run_mode=1,
    )
