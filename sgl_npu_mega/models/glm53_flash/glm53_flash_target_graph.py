"""GLM-5.3-Flash logits, graph bindings, capture and replay for Target Verify and Decode."""

from __future__ import annotations

import logging
import math
import os
from copy import copy
from dataclasses import fields, is_dataclass
from functools import partial
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn import functional as F

from sgl_npu_mega.integration.tensor_bind import AddressChangedError

from .glm53_flash_cache import tensor_layout_meta
from .glm53_flash_compat import dsa_masked_scatter_enabled, kda_direct_state_enabled
from .glm53_flash_session import FlashGraphStrategy, run_static_tuning

logger = logging.getLogger(__name__)
LOCAL_TOP1_SHARD_WIDTH = 19360
_UNSET = object()


def _fuse_kda(batch_size, width, decode_mode):
    """Freeze the fusion policy when constructing a fixed-width Target Verify graph."""
    return (
        not decode_mode and batch_size >= 1 and width in (4, 6, 8)
        and os.getenv("SGLANG_GLM53_FLASH_MK_FUSE_KDA", "1") == "1"
    )


def pack_vocab_shards(local, gathered, tp_size):
    rows, partition = local.shape
    return gathered.view(1, -1) if rows == 1 else torch.permute_copy(gathered.view(tp_size, rows, partition), (1, 0, 2)).view(rows, -1)


def vocab_gather(value, *, size, group_name):
    return torch.ops._c10d_functional.wait_tensor(torch.ops._c10d_functional.all_gather_into_tensor(value, size, group_name))


def local_top1_eligible(tp_size, partition, vocab_size, shard_width):
    return tp_size in (2, 4, 8) and partition is not None and partition > 0 and tp_size * partition == vocab_size and (
        shard_width is None or partition == shard_width
    )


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
        from .glm53_flash_ops import record_draft_top1_gather

        vals, ids = record_draft_top1_gather(capture, values, indices, gather, tp_size)
    if rows == 1:
        vals_by_rank = vals.view(1, tp_size)
        idx_by_rank = ids.view(torch.int64).view(1, tp_size)
    else:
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
            if local_top1_enabled and gather is not None
            and local_top1_eligible(head.tp_size, partition, vocab_size, local_top1_shard_width) else None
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
        if self.local_top1_offset is not None and hidden.ndim == 2 and hidden.shape[1] == self.weight.shape[1] and 1 <= hidden.shape[0] <= self.max_rows and hidden.dtype == self.weight.dtype and hidden.device == self.weight.device:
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


_VERIFY_SLOTS = ("input_ids", "positions", "req_pool_indices", "seq_lens", "out_cache_loc", "mrope_positions")
_PLAN_ATTRS = ("req", "write_start", "tail_logical_start", "write_loc", "effective_n_per_batch")
_KPOOL_READ_ATTRS = ("pool_query_ends", "pool_key_lens", "pool_tail_lens", "pool_page_table")


def _match_specs(obj, specs) -> bool:
    for attr, exp in specs:
        t = getattr(obj, attr, None)
        if t is not None and not isinstance(t, torch.Tensor):
            return False
        if tensor_layout_meta(t) != exp:
            return False
    return True


def _dedup_tensors(*groups) -> tuple[torch.Tensor, ...]:
    return tuple({id(t): t for group in groups for t in group if isinstance(t, torch.Tensor)}.values())


def _kpool_scalars(md, plan):
    return (
        getattr(plan, "num_draft_tokens", None),
        getattr(md, "cp_read_metadata", None) is None,
        getattr(md, "cp_query_num_tokens", None) is None,
    )


def _refresh_npu_ready(device) -> bool:
    if device.type != "npu" or not hasattr(torch, "npu") or not hasattr(torch.npu, "NPUGraph"):
        return False
    capturing = getattr(torch.npu, "is_current_stream_capturing", None)
    return capturing is None or not capturing()


class VerifyGraphBindings:
    """Bind a linear Verify or non-MTP Decode bucket to the runner and hybrid attention backends."""

    def __init__(self, runner, batch, *, decode_mode=False, extra_borrowed=()):
        from bladert.graph.capture import UnsupportedNativeCapture

        from .glm53_flash_bridge import ReplicatedEmbedding
        from .glm53_flash_cache import KdaDecodeMetadataPlan, KdaVerifyMetadataPlan, TargetCacheGuard
        from .glm53_flash_kpool import KPoolDecodeBinding, KPoolReadBinding, KPoolVerifyBinding

        self.runner, self.decode_mode, self._has_query_start_loc = runner, decode_mode, not decode_mode
        self.batch_size, self.tokens = batch.batch_size, batch.input_ids.numel()
        host = runner.attn_backend
        self.full, self.linear = getattr(host, "full_attn_backend", None), getattr(host, "linear_attn_backend", None)
        if (
            self.full is None or self.linear is None or getattr(batch, "ragged_verify_layout", None) is not None
            or self.batch_size <= 0 or self.tokens <= 0 or self.tokens % self.batch_size or (decode_mode and self.tokens != self.batch_size)
        ):
            raise UnsupportedNativeCapture("GLM-5.3-Flash needs a linear Verify or Decode bucket with hybrid attention")

        model = runner.model_runner.model
        self.weights = (
            *model.parameters(), *model.buffers(),
            *(w for m in model.modules() for n in ("_conv_weights_t", "w_kc", "w_vc") if isinstance(w := getattr(m, n, None), torch.Tensor)),
        )
        self.extras = tuple(t for n in ("next_token_logits_buffer", "aux_hidden_states_buffer") if isinstance(t := getattr(batch, n, None), torch.Tensor))
        inputs = self.inputs()
        borrowed, self.required_writes, slot_counts, kpool_shape = self._cache_contract()
        self.cache_guard = TargetCacheGuard(self.full, self.linear, decode=decode_mode)
        embedding = getattr(getattr(model, "model", None), "embed_tokens", None)
        self.embedding = ReplicatedEmbedding(embedding) if embedding is not None else None
        if self.embedding is not None:
            borrowed = (*borrowed, *self.embedding.borrowed)

        width = self.tokens // self.batch_size
        self.fuse_kda = _fuse_kda(self.batch_size, width, decode_mode)
        self.kda_direct_state = False
        if self.fuse_kda and kda_direct_state_enabled() and inputs[0].device.type == "npu":
            from sgl_npu_mega.operators.ascendc.kda_conv_recurrent_onorm import kda_direct_payload_available

            self.kda_direct_state = kda_direct_payload_available()
        self.kda_preseed_required = not decode_mode and not self.kda_direct_state
        self.kda_plan = KdaDecodeMetadataPlan(inputs[0], self.batch_size, slot_counts[0]) if decode_mode else KdaVerifyMetadataPlan(inputs[0], self.batch_size, width, *slot_counts)
        working, query, scratch = self._kda_inputs(inputs)
        self.kda = self.kda_plan(working, scratch, query)
        if not self.decode_mode and (self.kda_preseed is not None or self.kda_preseed_pairs):
            from .glm53_flash_target_metadata import preseed_kda_states

            preseed_kda_states(self, disjoint_padding=True)

        self.kda_zero = torch.zeros(1, device=inputs[0].device, dtype=torch.bfloat16)
        self.kda_fused_params = {}
        for module in model.modules():
            a_log, bias, bound = (getattr(module, n, None) for n in ("A_log", "dt_bias", "lower_bound"))
            heads = getattr(module, "num_v_heads", None)
            if (
                isinstance(a_log, torch.Tensor) and isinstance(bias, torch.Tensor) and heads in (8, 16, 32, 64)
                and a_log.numel() == heads and bias.numel() == heads * 128 and isinstance(bound, (int, float)) and math.isfinite(bound) and bound < 0
            ):
                a_log_1d, bias_1d = a_log.detach().float().reshape(heads).clone(), bias.detach().float().reshape(heads * 128).clone()
                if a_log_1d.device.type == "npu":
                    import torch_npu

                    a_log_1d, bias_1d = torch_npu.npu_format_cast(a_log_1d, 2), torch_npu.npu_format_cast(bias_1d, 2)
                self.kda_fused_params[module.layer_id] = (a_log_1d, bias_1d, float(bound))

        self.kpool = self.kpool_read = None
        if kpool_shape is not None:
            full_md = self.full.forward_metadata
            if decode_mode:
                pool_size, req_slots, tail_size, cache_pages = kpool_shape
                self.kpool = KPoolDecodeBinding(
                    getattr(full_md, "real_page_table", None), self._runner_slot("req_pool_indices"),
                    self._runner_slot("positions"), getattr(full_md, "cache_lens_int32", None), self._output_slots(),
                    batch=self.batch_size, pool_size=pool_size, request_slots=req_slots, tail_size=tail_size, cache_pages=cache_pages,
                )
            else:
                pool_size, req_slots, cache_slots = kpool_shape
                self.kpool = KPoolVerifyBinding(
                    getattr(full_md, "kpool_write_plan", None), self._output_slots(),
                    batch=self.batch_size, width=width, pool_size=pool_size, request_slots=req_slots, cache_slots=cache_slots,
                )
            self.kpool_read = KPoolReadBinding(full_md, self._runner_slot("positions"), batch=self.batch_size, topk=2048, pool_size=pool_size)
            borrowed = (*borrowed, *self.kpool.roots, *self.kpool_read.roots)

        fused_kda = tuple(t for a, b, _ in self.kda_fused_params.values() for t in (a, b))
        # Physical KV validity is per token. The scatter checks the reserved
        # slot directly, so it does not depend on the request-level KPool mask.
        self.dsa_kv_mask = (
            torch.ones(self.tokens, dtype=torch.uint8, device=inputs[0].device)
            if not self.decode_mode and self.kpool is not None and dsa_masked_scatter_enabled() else None
        )
        self.borrowed = _dedup_tensors(borrowed, self.kda, (self.kda_zero, self.dsa_kv_mask), fused_kda, extra_borrowed)
        self._index_cast_cache = {}
        self._refresh_graph = self._refresh_graph_sig = self._refresh_warmup_sig = self._fast_replay_cache = None
        self._refresh_graph_disabled = False

    def _runner_slot(self, name):
        return self.runner.buffer_registry.get_slot(name).slice_for(self.batch_size, self.tokens)

    def _output_slots(self):
        return self._runner_slot("out_cache_loc")

    def _kda_inputs(self, inputs):
        return inputs[-3:] if not self.decode_mode else ((*inputs[-2:], None) if self._has_query_start_loc else (inputs[-1], None, None))

    def refresh_kpool(self):
        if self.kpool is None:
            return
        md = self.full.forward_metadata
        if self.decode_mode:
            self.kpool.refresh(getattr(md, "real_page_table", None), self._runner_slot("req_pool_indices"), self._runner_slot("positions"), getattr(md, "cache_lens_int32", None), self._output_slots())
        else:
            # Verify mode binds a 2-arg KPool refresher; decode mode binds a 5-arg refresher above.
            self.kpool.refresh(getattr(md, "kpool_write_plan", None), self._output_slots())  # pylint: disable=no-value-for-parameter
        if self.kpool_read is not None:
            self.kpool_read.refresh(md, self._runner_slot("positions"))

    def refresh_kda(self, inputs):
        working, query, scratch = self._kda_inputs(inputs)
        if self.batch_size == 1:
            self.kda_plan.refresh_single(self.kda, working, scratch, query)
        else:
            from .glm53_flash_target_metadata import try_refresh_kda_verify_triton

            args = self.kda_plan, self.kda, working, scratch, query
            if not try_refresh_kda_verify_triton(*args):
                for target, value in zip(self.kda, self.kda_plan(working, scratch, query), strict=True):
                    if target is not value:
                        target.copy_(value)
        if not self.decode_mode and (self.kda_preseed is not None or self.kda_preseed_pairs):
            from .glm53_flash_target_metadata import preseed_kda_states

            preseed_kda_states(self, disjoint_padding=True)

    def _refresh_eager(self, inputs):
        self.refresh_kda(inputs)
        self.refresh_kpool()

    def _refresh_signature(self, inputs):
        working, query, scratch = self._kda_inputs(inputs)
        if not _refresh_npu_ready(working.device):
            return None
        tensors = [t for t in (working, query, scratch) if t is not None]
        if self.embedding is not None:
            tensors.append(self._runner_slot("input_ids"))
        sig = [torch.npu.current_stream(working.device).npu_stream]
        if self.kpool is not None:
            md = self.full.forward_metadata
            plan = None if self.decode_mode else getattr(md, "kpool_write_plan", None)
            if not self.decode_mode and plan is None:
                return None
            extra = (
                (getattr(md, "real_page_table", None), self._runner_slot("req_pool_indices"), getattr(md, "cache_lens_int32", None))
                if self.decode_mode else tuple(getattr(plan, a, None) for a in _PLAN_ATTRS)
            )
            tensors.extend((*extra, self._output_slots(), self._runner_slot("positions"), *(getattr(md, a, None) for a in _KPOOL_READ_ATTRS)))
            sig.append(_kpool_scalars(md, plan))
        for t in tensors:
            if t is not None and not isinstance(t, torch.Tensor):
                return None
            sig.append(tensor_layout_meta(t))
        return tuple(sig)

    def _build_fast_replay_cache(self, stream_id):
        """Cache static slot and metadata pointers for O(1)-validated entry NPUGraph fast replay."""
        registry = getattr(self.runner, "buffer_registry", None)
        if registry is None:
            return None
        slot_pairs = []
        for name in _VERIFY_SLOTS:
            if not registry.has_slot(name):
                slot_pairs.append((name, None, None))
                continue
            view = self._runner_slot(name)
            if not isinstance(view, torch.Tensor):
                return None
            slot_pairs.append((name, view.storage_offset(), tensor_layout_meta(view)))
        full_md, lin_md = self.full.forward_metadata, self.linear.forward_metadata
        full_attrs = ("block_tables", "seq_lens", "actual_seq_lengths_q")
        if self.kpool is not None:
            full_attrs += _KPOOL_READ_ATTRS
            if self.decode_mode:
                full_attrs += ("real_page_table", "cache_lens_int32")
        plan = None if (self.decode_mode or self.kpool is None) else getattr(full_md, "kpool_write_plan", None)
        lin_attrs = ("mamba_cache_indices", "query_start_loc") if self._has_query_start_loc else ("mamba_cache_indices",)
        scratch = None if self.decode_mode else getattr(self.linear, "verify_intermediate_state_indices", None)
        return (
            tuple((a, tensor_layout_meta(getattr(full_md, a, None))) for a in full_attrs),
            tuple((a, tensor_layout_meta(getattr(plan, a, None))) for a in _PLAN_ATTRS) if plan is not None else None,
            _kpool_scalars(full_md, plan) if self.kpool is not None else None,
            tuple((a, tensor_layout_meta(getattr(lin_md, a, None))) for a in lin_attrs),
            tensor_layout_meta(scratch), stream_id, self.kda.indices.device, tuple(slot_pairs),
        )

    def try_fast_refresh(self) -> bool:
        """Perform O(1) pointer/stream validation and replay the entry NPUGraph when unchanged."""
        if self._fast_replay_cache is None or self._refresh_graph is None:
            return False
        full_specs, plan_specs, kpool_scalars, lin_specs, scratch_spec, stream_id, device, slot_pairs = self._fast_replay_cache
        registry = self.runner.buffer_registry
        if torch.npu.current_stream(device).npu_stream != stream_id:
            return False
        for name, offset, spec in slot_pairs:
            if registry.has_slot(name) != (spec is not None):
                return False
            if spec is None:
                continue
            view = self._runner_slot(name)
            if not isinstance(view, torch.Tensor) or view.storage_offset() != offset or tensor_layout_meta(view) != spec:
                return False
        cur_full = self.full.forward_metadata
        cur_plan = getattr(cur_full, "kpool_write_plan", None) if plan_specs is not None else None
        if (
            not _match_specs(cur_full, full_specs)
            or (plan_specs is not None and (cur_plan is None or not _match_specs(cur_plan, plan_specs)))
            or (kpool_scalars is not None and _kpool_scalars(cur_full, cur_plan) != kpool_scalars)
            or not _match_specs(self.linear.forward_metadata, lin_specs)
        ):
            return False
        if not self.decode_mode:
            cur_scratch = getattr(self.linear, "verify_intermediate_state_indices", None)
            if not isinstance(cur_scratch, torch.Tensor) or tensor_layout_meta(cur_scratch) != scratch_spec:
                return False
        self._refresh_graph.replay()
        return True

    def refresh(self, inputs):
        """Refresh persistent entry metadata after runner load_batch with automatic NPUGraph caching."""
        if not self._refresh_graph_disabled:
            sig = self._refresh_signature(inputs)
            if sig is not None:
                if self._refresh_graph is not None and sig == self._refresh_graph_sig:
                    self._refresh_graph.replay()
                    return
                if self._refresh_graph is None and sig == self._refresh_warmup_sig:
                    try:
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph):
                            self._refresh_eager(inputs)
                        graph.replay()
                        self._refresh_graph, self._refresh_graph_sig = graph, sig
                        self._fast_replay_cache = self._build_fast_replay_cache(sig[0])
                        return
                    except Exception as exc:
                        logger.info("[sgl_npu_mega] GLM-5.3-Flash Verify refresh NPUGraph disabled: %s", exc)
                        self.close()
                        self._refresh_graph_disabled = True
                elif self._refresh_graph is not None:
                    # Only entry metadata changed. Re-warm before capturing new addresses.
                    self.close()
                    self._refresh_warmup_sig = sig
                else:
                    self._refresh_eager(inputs)
                    self._refresh_warmup_sig = sig
                    return
        self._refresh_eager(inputs)

    def close(self):
        self._refresh_graph = self._refresh_graph_sig = self._refresh_warmup_sig = self._fast_replay_cache = None

    def inputs(self):
        from bladert.graph.capture import UnsupportedNativeCapture

        registry = self.runner.buffer_registry
        slots = tuple(registry.get_slot(n).slice_for(self.batch_size, self.tokens) for n in _VERIFY_SLOTS if registry.has_slot(n))
        full, linear = self.full.forward_metadata, self.linear.forward_metadata
        base_meta = (getattr(full, "block_tables", None), getattr(full, "seq_lens", None), getattr(full, "actual_seq_lengths_q", None), getattr(linear, "mamba_cache_indices", None))
        query_start = getattr(linear, "query_start_loc", None)
        role = "Decode" if self.decode_mode else "Verify"
        self._has_query_start_loc = not self.decode_mode or isinstance(query_start, torch.Tensor)
        metadata = (*base_meta, query_start) if self._has_query_start_loc else base_meta
        if not self.decode_mode:
            scratch = getattr(self.linear, "verify_intermediate_state_indices", None)
            metadata = (*metadata, scratch[:self.batch_size] if scratch is not None else None)
        if any(not isinstance(t, torch.Tensor) for t in metadata) or not slots or any(t.device != slots[0].device for t in metadata):
            raise UnsupportedNativeCapture(f"GLM-5.3-Flash {role} metadata buffers are incomplete or not device-resident")
        sizes = (self.batch_size, self.batch_size + 1, self.batch_size)
        if any(t.shape != (sz,) or t.dtype not in (torch.int32, torch.int64) for t, sz in zip(metadata[3:], sizes)):
            raise UnsupportedNativeCapture(f"GLM-5.3-Flash {role} KDA slot metadata has an incompatible shape")
        return (*slots, *metadata)

    def _cache_contract(self):
        from bladert.graph.capture import UnsupportedNativeCapture

        from .glm53_flash_cache import AscendDecodeKDALayer, AscendVerifyKDALayer, validate_target_pool

        pool, req_pool = self.full.token_to_kv_pool, self.linear.req_to_token_pool
        config = self.runner.model_runner.model.model.config
        mamba_map = getattr(req_pool, "mamba_map", None)
        if not mamba_map or set(mamba_map) != set(config.linear_layer_ids):
            raise UnsupportedNativeCapture("GLM-5.3-Flash incomplete KDA layer mapping")
        try:
            buffers = validate_target_pool(pool, config.full_attention_layer_ids)
        except (AttributeError, LookupError, ValueError) as exc:
            raise UnsupportedNativeCapture(str(exc)) from exc
        borrowed = [*self.weights, *self.extras, *getattr(self.full, "_a5_zero_rope_cache", {}).values()]
        writes, slot_counts, kpool_shapes, kda_verify_pairs = [], set(), set(), []
        for kv, index, tk, score in buffers:
            borrowed.extend((kv, index, tk, score))
            writes.append(kv)
            if self.decode_mode:
                pool_size, tail_size = getattr(self.full, "dsa_index_kpool", 4), tk.shape[1]
                if pool_size != 4 or tail_size < pool_size or index.numel() % (128 * 128) or not index.numel():
                    raise UnsupportedNativeCapture("GLM-5.3-Flash Decode has an incompatible KPool tail ring")
                kpool_shapes.add((pool_size, tk.shape[0], tail_size, index.numel() // (128 * 128)))
            else:
                if (pool_size := tk.shape[1] - self.tokens // self.batch_size) <= 0:
                    raise UnsupportedNativeCapture("GLM-5.3-Flash Verify has an incompatible KPool tail ring")
                kpool_shapes.add((pool_size, tk.shape[0], index.numel() // 128))
            writes.extend(t.view(-1, 128) for t in (index, tk, score))
        for layer_id in mamba_map:
            try:
                cache = (AscendDecodeKDALayer if self.decode_mode else AscendVerifyKDALayer).from_native_cache(self.linear.state_layer_cache(layer_id))
            except ValueError as exc:
                raise UnsupportedNativeCapture(str(exc)) from exc
            if self.decode_mode:
                slot_counts.add((cache.conv.shape[0], cache.temporal.shape[0]))
                borrowed.extend((cache.conv, cache.temporal)); writes.extend((cache.conv, cache.temporal))
            else:
                if cache.temporal_scratch.shape[1] != self.tokens // self.batch_size:
                    raise UnsupportedNativeCapture("GLM-5.3-Flash KDA scratch differs from Verify width")
                if cache.temporal_scratch.shape[0] < self.batch_size:
                    raise UnsupportedNativeCapture("GLM-5.3-Flash Verify KDA requires at least one scratch slot per batch row")
                slot_counts.add((cache.conv.shape[0], cache.temporal_scratch.shape[0]))
                scratch = cache.temporal_scratch.flatten(0, 1)
                borrowed.extend((cache.conv, cache.temporal, scratch)); writes.extend((cache.conv, scratch))
                kda_verify_pairs.append((cache.temporal, scratch))
        if len(slot_counts) != 1 or len(kpool_shapes) > 1:
            raise UnsupportedNativeCapture("GLM-5.3-Flash Verify requires uniform KDA/KPool cache slot capacities")
        self.kda_preseed_pairs = tuple(kda_verify_pairs)
        self.kda_preseed = None if self.decode_mode else _build_kda_preseed_plan(kda_verify_pairs)
        return tuple(borrowed), tuple(writes), slot_counts.pop(), kpool_shapes.pop() if kpool_shapes else None


def _build_kda_preseed_plan(pairs):
    """Verify uniform inter-layer stride layout across KDA temporal/scratch pools for batched Triton preseed."""
    from .glm53_flash_target_metadata import triton

    if not pairs or triton is None:
        return None
    pairs = sorted(pairs, key=lambda pair: pair[0].data_ptr())
    t0, s0 = pairs[0]
    if (
        t0.device.type != "npu" or s0.device != t0.device or t0.dtype != torch.float32 or s0.dtype != torch.float32
        or not t0.is_contiguous() or not s0.is_contiguous() or t0.ndim != 4 or s0.ndim != 4 or t0.shape[1:] != s0.shape[1:]
    ):
        return None
    slot_elems = int(t0[0].numel())
    if slot_elems <= 0 or slot_elems % 4096 != 0:
        return None
    if len(pairs) == 1:
        return (t0, s0, 1, slot_elems, 0, 0)
    t_base, s_base = t0.data_ptr(), s0.data_ptr()
    t_stride, s_stride = pairs[1][0].data_ptr() - t_base, pairs[1][1].data_ptr() - s_base
    if t_stride <= 0 or s_stride <= 0 or t_stride % 4 or s_stride % 4:
        return None
    for idx, (t, s) in enumerate(pairs):
        if (
            t.shape != t0.shape or s.shape != s0.shape or t.dtype != torch.float32 or s.dtype != torch.float32
            or not t.is_contiguous() or not s.is_contiguous()
            or t.data_ptr() != t_base + idx * t_stride or s.data_ptr() != s_base + idx * s_stride
        ):
            return None
    return (t0, s0, len(pairs), slot_elems, t_stride // 4, s_stride // 4)


class Glm53FlashVerifyGraphStrategy(FlashGraphStrategy):
    """GLM-5.3-Flash Target whole-graph capture and replay strategy (zero host mutation, native fallback kept)."""

    def __init__(self, npu_binding):
        self._npu_binding = npu_binding
        self._decode_mode = npu_binding.bridge.decode_mode
        self._owned_keys = set()
        self._verify_replayed = set()

    def capture_one(self, backend, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
        batch, hooks = capture_inputs, None
        if batch is None:
            runner = backend._decode_runner
            hooks = runner.model_runner.capture_head_hooks

            def remember_batch(capture_runner, forward_batch):
                nonlocal batch
                if capture_runner is runner:
                    batch = forward_batch

            hooks.append(remember_batch)
        try:
            backend.capture_native(shape_key, forward_fn, capture_inputs, post_warmup_hook)
        finally:
            if hooks is not None:
                hooks.remove(remember_batch)
        from sgl_npu_mega.integration.policy import window_fits
        from sgl_npu_mega.integration.routing import all_admit

        binding = self._npu_binding
        stage = "target_decode" if self._decode_mode else "target_verify"
        # Capture batches may have no live sequence lengths yet.
        eligible = (
            batch is not None
            and binding.runtime is not None
            and binding.runtime.mega_model is not None
            and binding.bridge.supports_batch_layout(batch, stage, steps=binding.steps, capture=True)
            and (
                getattr(batch, "seq_lens_cpu", None) is None
                or window_fits(batch, binding.bridge.width, max_window=binding.constraints.max_window)
            )
        )
        if all_admit(eligible):
            self._capture_verify_unit(backend, shape_key, batch, post_warmup_hook=post_warmup_hook)
        else:
            self._publish_verify_unit(backend, shape_key, False, None, None)

    def can_run(self, backend, forward_batch, shape_key):
        return backend.can_run_native(forward_batch, shape_key)

    def _capture_verify_unit(self, backend, shape_key, batch, *, post_warmup_hook=None):
        from bladert.graph.capture import UnsupportedNativeCapture

        from sgl_npu_mega.integration.routing import all_admit
        from sgl_npu_mega.operators.native.mhc_post import MHC_POST_SCHEMA, MhcPost
        from sgl_npu_mega.operators.native.scatter_nd_update import ScatterNdUpdate

        from .glm53_flash_bridge import MAX_VERIFY_TOKENS, flash_p2p_policy, use_flash_prepared_collectives, verify_p2p_device
        from .glm53_flash_kpool import add_glm53_flash_indexer_capture_ops
        from .glm53_flash_moe import glm53_flash_verify_moe_ops
        from .glm53_flash_ops import (
            Glm53FlashDraftVocabMatMul,
            Glm53FlashHeadMatMul,
            Glm53FlashKVScatter,
            Glm53FlashMeanStreams,
            Glm53FlashRepeatStreams,
            Glm53FlashVerifyAdd,
            Glm53FlashVerifySplit,
            glm53_flash_default_native_ops,
        )
        from .glm53_flash_session import capture_bound_verify, prepare_verify_collectives

        started = perf_counter()
        dev_mod = getattr(backend, "_device_module", None)
        mem_before = dev_mod.memory_allocated() if callable(getattr(dev_mod, "memory_allocated", None)) else 0
        fatal_error = None
        unit = bindings = None
        runner = backend._decode_runner
        model = runner.model_runner.model
        mega_model = self._npu_binding.runtime.mega_model
        use_vocab_shard = all_admit(
            not self._decode_mode
            and mega_model.supports_vocab_shard()
            and build_verify_vocab_shard(model) is not None
        )
        verify_device = None if self._decode_mode else verify_p2p_device(model.lm_head, batch.input_ids)
        collectives_ready = prepare_verify_collectives(
            model, batch.input_ids, include_gather=not use_vocab_shard,
            p2p_policy=partial(flash_p2p_policy, verify_device=verify_device),
        )
        if not collectives_ready:
            self._publish_verify_unit(backend, shape_key, False, unit, bindings)
            return
        try:
            bindings = VerifyGraphBindings(runner, batch, decode_mode=self._decode_mode, extra_borrowed=mega_model.borrowed_tensors)
            native_ops = glm53_flash_verify_moe_ops(bindings.tokens, device=batch.input_ids.device)
            if bindings.tokens <= MAX_VERIFY_TOKENS:
                for name in ("aten::linear", "aten::matmul", "aten::mm", "aten::mm.dtype"):
                    native_ops[name] = [*Glm53FlashDraftVocabMatMul, *native_ops[name]]
            if bindings.kpool is not None or bindings.kpool_read is not None:
                add_glm53_flash_indexer_capture_ops(native_ops)
            native_ops.update({
                MHC_POST_SCHEMA: MhcPost, "aten::repeat": Glm53FlashRepeatStreams, "aten::mean.dim": Glm53FlashMeanStreams(),
                "aten::add.Tensor": Glm53FlashVerifyAdd(), "aten::split_with_sizes": Glm53FlashVerifySplit(),
                "npu::npu_transpose_batchmatmul": Glm53FlashHeadMatMul,
                "npu::npu_scatter_nd_update_": (0, {**ScatterNdUpdate, ("bfloat16", 3): Glm53FlashKVScatter}),
            })
            from sgl_npu_mega.integration.routing import TargetRoute

            binding = self._npu_binding
            mode = "target_decode" if self._decode_mode else "target_verify"
            bindings.use_vocab_shard = use_vocab_shard
            with binding.bridge.stage_capture_batch(
                bindings, mode=mode, steps=binding.steps, borrow_kv=backend._borrow_capture_kv,
            ) as prepared, use_flash_prepared_collectives(verify_device=verify_device):
                record = binding.bridge.make_capture_recorder(
                    binding.runtime, prepared, mode=mode, variant=TargetRoute.GENERIC, steps=binding.steps,
                )
                unit = capture_bound_verify(
                    record, bindings.inputs(), borrowed=bindings.borrowed, required_writes=bindings.required_writes,
                    extra_native_ops=native_ops, default_native_ops=glm53_flash_default_native_ops(),
                    refresh=bindings.refresh,
                    shape={"input_ids": list(batch.input_ids.shape), "batch_size": bindings.batch_size,
                           "num_tokens": bindings.tokens},
                )
                if getattr(bindings, "kda_direct_state", False) and bindings.kda_preseed_required:
                    # A bucket with any legacy layer still needs a seed before tuning its graph.
                    from .glm53_flash_target_metadata import preseed_kda_states

                    preseed_kda_states(bindings, disjoint_padding=True)
        except (UnsupportedNativeCapture, ValueError, AttributeError) as exc:
            logger.warning("[sgl_npu_mega] GLM-5.3-Flash Verify GraphUnit declined shape=%s: %s", shape_key, exc, exc_info=True)
        except Exception as exc:  # noqa: BLE001 - synchronize failure before re-raising across TP ranks.
            fatal_error = exc
        admitted = self._agree_capture(backend, shape_key, unit, bindings, fatal_error)
        mem_after = dev_mod.memory_allocated() if callable(getattr(dev_mod, "memory_allocated", None)) else mem_before
        self._publish_verify_unit(
            backend, shape_key, admitted, unit, bindings,
            post_warmup_hook=post_warmup_hook, capture_ms=(perf_counter() - started) * 1000.0, mem_delta_mb=(mem_after - mem_before) / (1024 * 1024),
        )

    def _agree_capture(self, backend, shape_key, unit, bindings, fatal_error):
        from sgl_npu_mega.integration.routing import all_admit

        if not all_admit(fatal_error is None):
            self._publish_verify_unit(backend, shape_key, False, unit, bindings)
            raise RuntimeError(f"GLM-5.3-Flash Verify capture failed on a TP rank for {shape_key}") from fatal_error
        return all_admit(unit is not None)

    @staticmethod
    def _close_verify(backend, unit, bindings):
        if unit is not None:
            backend._close_unit(unit)
        if hasattr(bindings, "close"):
            bindings.close()

    def _publish_verify_unit(self, backend, shape_key, admitted, unit, bindings, *, post_warmup_hook=None, capture_ms: float = 0.0, mem_delta_mb: float = 0.0):
        from sgl_npu_mega.integration.graph_backend import warmup_config
        from sgl_npu_mega.integration.routing import all_admit

        from .glm53_flash_bridge import static_tuning_enabled
        from .glm53_flash_session import capture_phase, publish_session, write_json_binding

        previous = backend._sessions.get(shape_key)
        if previous is not None or (not admitted and unit is not None):
            backend._device_module.synchronize()
        if previous is not None:
            self._close_verify(backend, *previous)
            del backend._sessions[shape_key]
            copies = getattr(backend, "_output_copies", {})
            for key in tuple(copies):
                if isinstance(key, tuple) and key[:2] == ("glm53_verify", shape_key):
                    del copies[key]
        self._owned_keys.discard(shape_key)
        self._verify_replayed.discard(shape_key)
        rank = dist.get_rank() if dist.is_initialized() else 0
        if admitted:
            with publish_session(backend, shape_key, (unit, bindings), self._owned_keys,
                                 lambda: self._close_verify(backend, unit, bindings), all_admit):
                with capture_phase(all_admit, "Verify warmup"):
                    if warmup_config()[0] and bindings is not None and not self._decode_mode:
                        from .glm53_flash_target_metadata import warmup_verify_refresh_triton

                        warmup_verify_refresh_triton(bindings)
                if run_static_tuning(
                    shape_key, unit.runtime, enabled=static_tuning_enabled,
                    post_warmup_hook=post_warmup_hook, tag="Verify",
                ):
                    logger.info("[sgl_npu_mega] GLM-5.3-Flash Verify static tuning completed shape=%s rank=%d", shape_key, rank)
        else:
            self._close_verify(backend, unit, bindings)
        logger.info("[sgl_npu_mega] GLM-5.3-Flash Verify GraphUnit shape=%s rank=%d admitted=%s capture_ms=%.1f mem_delta_mb=%.1f", shape_key, rank, admitted, capture_ms, mem_delta_mb)
        if getattr(self._npu_binding, "audit", None):
            route = "target_decode" if self._decode_mode else "target_verify"
            rt = getattr(unit, "runtime", None) if unit is not None else None
            write_json_binding(self._npu_binding, {
                "route": route, "shape_key": repr(shape_key), "admitted": admitted,
                "graph_id": getattr(rt, "graph_id", None), "compiled_nodes": len(getattr(rt, "op_names", ())) if rt is not None else 0,
                "tokens": getattr(bindings, "tokens", None),
            }, suffix=f"-{route}", shape_key=shape_key)

    def replay(self, backend, shape_key, static_forward_batch, **kwargs):
        from sgl_npu_mega.integration.routing import TargetRoute, admit_replay

        binding = self._npu_binding
        entry = backend._sessions.get(shape_key)
        runner = getattr(backend, "_decode_runner", None)
        rows = getattr(static_forward_batch, "batch_size", None)
        ready, error = False, None
        try:
            exact = rows is None or (
                rows == getattr(shape_key, "size", rows) == getattr(runner, "bs", rows)
                and rows == getattr(runner, "raw_bs", rows) and not getattr(static_forward_batch, "num_padding", 0)
            )
            if static_forward_batch is not None and binding.target_route(
                static_forward_batch, generic_ready=exact and entry is not None, short_ready=False, local_only=True,
            ):
                ready = prepare_target(entry, shape_key)
        except Exception as exc:
            error = exc
        admitted = admit_replay(getattr(binding, "vote_mode", "replicated"), ready, error)
        stage = "decode" if self._decode_mode else "verify"
        binding.hit(f"{'target' if admitted else 'host'}_{stage}")
        if not admitted:
            return backend.replay_native(shape_key, static_forward_batch, **kwargs)
        unit, _ = entry
        result = self._npu_binding.bridge.replay(
            entry, static_forward_batch, mode="target_decode" if self._decode_mode else "target_verify",
            variant=TargetRoute.GENERIC, steps=self._npu_binding.steps, shape_key=shape_key,
            copy_output=backend.copy_output,
        )
        self._npu_binding.hit(f"replay_{'target_decode' if self._decode_mode else 'target_verify'}", shape=shape_key)
        if shape_key not in self._verify_replayed:
            self._verify_replayed.add(shape_key)
            logger.info(
                "[sgl_npu_mega] GLM-5.3-Flash Verify GraphUnit shape=%s rank=%d replayed=True vocab_shard=%s",
                shape_key, dist.get_rank() if dist.is_initialized() else 0, getattr(unit.outputs, "next_token_logits_vocab_shard", None) is not None,
            )
        return result

    def cleanup(self, backend):
        self.close_sessions(
            backend, backend._sessions, lambda entry: self._close_verify(backend, *entry), owned_keys=self._owned_keys,
        )
        self._verify_replayed.clear()


def prepare_target(entry, shape_key):
    """Refresh local metadata before voting on the collective Session launch."""
    unit, bindings = entry
    if isinstance(bindings, VerifyGraphBindings):
        # Check before either metadata refresh path can write into KDA scratch.
        bindings.cache_guard.verify(bindings.runner.attn_backend)
    if not (isinstance(bindings, VerifyGraphBindings) and bindings.try_fast_refresh()):
        if not unit.update(bindings.inputs()):
            raise AddressChangedError(f"GLM-5.3-Flash Verify GraphUnit input storage changed for {shape_key}")
    return True


def replay_target(entry, batch, shape_key, copy_output):
    """Launch only after the strategy has admitted the prepared entry."""
    unit, _ = entry
    unit.replay()
    return publish_verify_output(unit.outputs, batch, copy_output=copy_output, shape_key=shape_key)
