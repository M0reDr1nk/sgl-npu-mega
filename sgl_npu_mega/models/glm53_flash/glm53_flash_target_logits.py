"""GLM-5.3-Flash TP vocab logits helpers, DraftLogits, native VocabShard builder, and output isolation."""

from __future__ import annotations

from copy import copy
from dataclasses import fields, is_dataclass
from functools import partial

import torch
from torch.nn import functional as F

LOCAL_TOP1_SHARD_WIDTH = 19360
_UNSET = object()


def pack_vocab_shards(local, gathered, tp_size):
    rows, partition = local.shape
    return gathered.view(1, -1) if rows == 1 else torch.permute_copy(gathered.view(tp_size, rows, partition), (1, 0, 2)).view(rows, -1)


def vocab_gather(value, *, size, group_name):
    return torch.ops._c10d_functional.wait_tensor(torch.ops._c10d_functional.all_gather_into_tensor(value, size, group_name))


def tp_local_top1(local_logits, rank_offset, gather, tp_size):
    """TP-sharded local Top1 reduction replacing full-vocab AllGather + ArgMax with bitwise tie-breaking parity."""
    rows = local_logits.shape[0]
    local_vals, local_idx = local_logits.max(dim=1)
    global_idx = (local_idx.view(rows, 1) + rank_offset[:rows]).view(rows)
    values = local_vals.view(1, rows)
    # Preserve the four BF16 words of each int64, including NaN bit patterns.
    indices = global_idx.view(torch.bfloat16).view(1, 4 * rows)
    capture = None
    if local_logits.device.type == "npu":
        from bladert.graph.capture import current_capture

        capture = current_capture()
    if capture is None:
        packed = torch.cat((values, indices), dim=1)
        gathered = gather(packed).view(tp_size, 5 * rows)
        vals, ids = (part.contiguous() for part in gathered.split((rows, 4 * rows), dim=1))
    else:
        from .operators.glm53_flash_target_ops import record_draft_top1_gather

        vals, ids = record_draft_top1_gather(capture, values, indices, gather, tp_size)
    vals_by_rank = torch.permute_copy(vals.view(tp_size, rows, 1), (1, 0, 2)).view(rows, tp_size)
    idx_by_rank = torch.permute_copy(ids.view(tp_size, rows, 4), (1, 0, 2)).view(torch.int64).view(rows, tp_size)
    return torch.gather(idx_by_rank, 1, vals_by_rank.argmax(dim=1, keepdim=False).view(rows, 1)).view(rows)


def _validate_bf16_tp_lm_head(model):
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
    from sglang.srt.runtime_context import get_parallel

    head, processor = model.lm_head, model.logits_processor
    if (
        processor.use_fp32_lm_head or processor.use_fp32_lm_head_output or processor.logit_scale is not None
        or processor.final_logit_softcapping or (head.tp_size > 1 and not processor.do_tensor_parallel_all_gather)
        or processor.do_tensor_parallel_all_gather_dp_attn or processor.use_attn_tp_group
        or getattr(head, "use_attn_tp_group", False) or hasattr(head, "apply_lora")
        or should_apply_lm_head_quant_method(head, head.quant_method)
    ):
        raise ValueError("MK logits require an unmodified Native BF16 TP LM head")
    parallel = get_parallel()
    if parallel.tp_size != head.tp_size:
        raise ValueError("LM head does not match the Native TP group")
    return head, processor, parallel


def validate_target_logits(model, config):
    """Validate full logits independently of the optional Verify shard descriptor."""
    head, processor, parallel = _validate_bf16_tp_lm_head(model)
    partition = head.num_embeddings_per_partition
    start = parallel.tp_rank * partition
    shard = head.shard_indices
    if (
        getattr(head, "bias", None) is not None or processor.vocab_size != config.vocab_size
        or partition * head.tp_size != processor.vocab_size
        or head.weight.shape != (partition, config.hidden_size)
        or (shard.org_vocab_start_index, shard.org_vocab_end_index) != (start, start + partition)
        or shard.added_vocab_start_index != shard.added_vocab_end_index
    ):
        raise ValueError("Target full logits require ordered, unpadded vocabulary partitions")


class DraftLogits:
    """NextN Draft BF16 sharded vocabulary projection and greedy token selector."""

    def __init__(self, head, *, rank: int, vocab_size: int, gather, max_rows: int = 16,
                 segmented_vocab_size: int | None = None, local_top1_enabled: bool = True,
                 local_top1_shard_width: int = LOCAL_TOP1_SHARD_WIDTH):
        weight, shard, partition = head.weight.detach(), head.shard_indices, head.num_embeddings_per_partition
        start = rank * partition
        if (
            head.tp_size not in (1, 2, 4, 8) or not 0 <= rank < head.tp_size or not 0 < vocab_size <= head.tp_size * partition
            or partition <= 0 or getattr(head, "bias", None) is not None
            or (shard.org_vocab_start_index, shard.org_vocab_end_index) != (min(start, vocab_size), min(start + partition, vocab_size))
            or shard.added_vocab_end_index != shard.added_vocab_start_index
            or weight.shape != (partition, head.embedding_dim) or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
        ):
            raise ValueError("DraftLogits requires ordered Native BF16 vocabulary shards")
        self.weight, self.vocab_size, self.tp_size = weight, vocab_size, head.tp_size
        self.rank, self.partition, self.gather, self.max_rows = rank, partition, gather, max_rows
        self.segment_offsets = (
            torch.arange(0, vocab_size, vocab_size // 8, device=weight.device).repeat(4).view(-1, 1)
            if segmented_vocab_size is not None and vocab_size == segmented_vocab_size and vocab_size % 8 == 0 else None
        )
        self.local_top1_offset = (
            torch.full((max_rows, 1), start, dtype=torch.int64, device=weight.device)
            if local_top1_enabled and head.tp_size > 1 and head.tp_size * partition == vocab_size
            and (local_top1_shard_width is None or partition == local_top1_shard_width) else None
        )

    @property
    def borrowed(self):
        return tuple(t for t in (self.weight, self.segment_offsets, self.local_top1_offset) if t is not None)

    @classmethod
    def from_native(cls, model, *, max_rows: int = 16, segmented_vocab_size: int | None = None,
                    local_top1_enabled: bool = True, local_top1_shard_width: int = LOCAL_TOP1_SHARD_WIDTH):
        from .glm53_flash_session import flash_tp_device_group

        head, processor, parallel = _validate_bf16_tp_lm_head(model)
        gather = None if head.tp_size == 1 else partial(vocab_gather, size=head.tp_size, group_name=flash_tp_device_group(parallel.tp_group).group_name)
        return cls(head, rank=parallel.tp_rank, vocab_size=processor.vocab_size, gather=gather, max_rows=max_rows,
                   segmented_vocab_size=segmented_vocab_size, local_top1_enabled=local_top1_enabled, local_top1_shard_width=local_top1_shard_width)

    def __call__(self, hidden):
        if hidden.ndim != 2 or hidden.shape[1] != self.weight.shape[1] or not 1 <= hidden.shape[0] <= self.max_rows or hidden.dtype != self.weight.dtype or hidden.device != self.weight.device:
            raise ValueError("Draft hidden rows do not match the Native LM head")
        local = F.linear(hidden, self.weight)
        return local[:, :self.vocab_size] if self.tp_size == 1 or self.gather is None else pack_vocab_shards(local, self.gather(local), self.tp_size)[:, :self.vocab_size]

    def select(self, hidden):
        if self.local_top1_offset is not None and hidden.ndim == 2 and hidden.shape[1] == self.weight.shape[1] and 4 < hidden.shape[0] <= self.max_rows and hidden.dtype == self.weight.dtype and hidden.device == self.weight.device:
            return tp_local_top1(F.linear(hidden, self.weight), self.local_top1_offset, self.gather, self.tp_size)
        logits = self(hidden)
        rows = logits.shape[0]
        if self.segment_offsets is None or rows > 4 or not logits.is_contiguous():
            return logits.argmax(dim=1)
        values, indices = logits.view(rows * 8, -1).max(dim=1)
        absolute = (indices.view(-1, 1) + self.segment_offsets[:rows * 8]).view(rows, 8)
        return torch.gather(absolute, 1, values.view(rows, 8).argmax(dim=1, keepdim=False).view(rows, 1)).view(rows)


def build_verify_vocab_shard(model):
    """Build a SGLang native ``VocabShard`` descriptor for TP-sharded Verify logits, or ``None`` if unsupported."""
    try:
        from sglang.srt.speculative.sharded_verify import VocabShard

        head, processor, parallel = _validate_bf16_tp_lm_head(model)
        tp_size, rank = int(parallel.tp_size), int(parallel.tp_rank)
        partition, vocab_size = int(head.num_embeddings_per_partition), int(processor.vocab_size)
        shard, w = head.shard_indices, head.weight
        start = rank * partition
        expected_end = min(start + partition, vocab_size)
        if not (
            tp_size in (2, 4, 8) and 0 <= rank < tp_size and partition > 0 and 0 < vocab_size <= tp_size * partition
            and getattr(head, "bias", None) is None
            and (shard.org_vocab_start_index, shard.org_vocab_end_index) == (min(start, vocab_size), expected_end)
            and shard.added_vocab_end_index == shard.added_vocab_start_index
            and getattr(shard, "num_added_elements_padded", 0) == 0
            and w.shape == (partition, head.embedding_dim) and w.dtype == torch.bfloat16 and w.is_contiguous()
        ):
            return None
        return VocabShard(
            start=int(shard.org_vocab_start_index),
            valid=int(getattr(shard, "num_org_elements", expected_end - min(start, vocab_size))),
            vocab_size=vocab_size,
        )
    except Exception:
        return None


def _clone_logits_output(output, *, next_token_logits=_UNSET, hidden_states=_UNSET):
    base_cls = type(output)
    if is_dataclass(base_cls):
        kwargs = {f.name: getattr(output, f.name) for f in fields(base_cls) if f.init}
        for k, v in (("next_token_logits", next_token_logits), ("hidden_states", hidden_states)):
            if v is not _UNSET and k in kwargs:
                kwargs[k] = v
        return base_cls(**kwargs)
    cloned = copy(output)
    for k, v in (("next_token_logits", next_token_logits), ("hidden_states", hidden_states)):
        if v is not _UNSET:
            setattr(cloned, k, v)
    return cloned


def publish_verify_output(output, batch, *, copy_output=None, shape_key=None):
    """Publish Verify/Decode graph outputs, isolating static buffers via double-buffering when provided."""
    del batch
    hidden, logits = getattr(output, "hidden_states", None), getattr(output, "next_token_logits", None)
    has_shard = getattr(output, "next_token_logits_vocab_shard", None) is not None
    if copy_output is None and not has_shard:
        return output
    isolate = lambda k, t: t if (copy_output is None or not isinstance(t, torch.Tensor)) else copy_output(("glm53_verify", shape_key, k), t)
    # Always clone when carrying ``next_token_logits_vocab_shard`` because host ``eagle_sample`` may clear it in place on gather fallback.
    return _clone_logits_output(output, next_token_logits=isolate("next_token_logits", logits), hidden_states=isolate("hidden_states", hidden))
