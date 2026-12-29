"""GLM-5.2 packed KV layout and the step inputs this model builds from it."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, replace
from functools import partial

import torch
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc

from sgl_npu_mega.integration.policy import expert_pool_config, page_slots
from sgl_npu_mega.integration.routing import TargetRoute


_request_table_override = ContextVar("sgl_npu_mega_request_table", default=None)


@contextmanager
def use_request_table(table):
    """Use isolated request mappings while staging startup inputs."""
    token = _request_table_override.set(table)
    try:
        yield
    finally:
        _request_table_override.reset(token)


def _request_table():
    table = _request_table_override.get()
    return get_req_to_token_pool().req_to_token if table is None else table


def _spec_prewarm_batch(batch):
    # EAGLE shares int64 slots across draft and verify. Native NPU graph
    # buffers use int32, which selects a different Triton specialization.
    prepared = copy(batch)
    prepared.out_cache_loc = batch.out_cache_loc.long()
    return prepared


@contextmanager
def _stage_capture_batch(batch, *, width, borrow_kv, init_prefix=None):
    """Give the capture batch valid GLM positions and isolated KV mappings."""
    size = batch.batch_size
    prefix = int(init_prefix is not None)
    with borrow_kv(size, prefix + width) as request_table:
        if request_table is None:
            yield None
            return

        prepared = copy(batch)
        prepared.req_pool_indices = torch.arange(
            size, dtype=batch.req_pool_indices.dtype, device=request_table.device
        )
        prepared.out_cache_loc = request_table[:, prefix : prefix + width].flatten()
        positions = torch.arange(
            prefix,
            prefix + (1 if prefix else width),
            dtype=batch.positions.dtype,
            device=request_table.device,
        )
        prepared.positions = positions.repeat(size)
        if init_prefix is not None:
            init_prefix(request_table[:, 0].contiguous())

        with use_request_table(request_table):
            yield prepared


@dataclass
class StepInputs:
    """Token ids, positions and hidden state for one decode/verify/draft step."""

    info: object
    ids: torch.Tensor
    positions: torch.Tensor
    hidden: torch.Tensor | None = None
    draft_tokens: torch.Tensor | None = None


def target_shape_ok(batch, steps: int) -> bool:
    """Widths this model replays: one decode token, or verify of ``steps + 1``."""
    mode = batch.forward_mode
    numel, size = batch.input_ids.numel(), batch.batch_size
    if size < 1:
        return False
    if mode.is_decode():
        return batch.spec_info is None and numel == size
    if mode.is_target_verify():
        return numel == size * (steps + 1)
    return False


def _packed_layout_reasons(model, pool, *, expert_pool=None):
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool

    reasons = []
    model_type = getattr(model.config, "model_type", None)
    if model_type != "glm_moe_dsa":
        reasons.append(f"model_type={model_type!r}, expected 'glm_moe_dsa'")
    quant_name = None if model.quant_config is None else model.quant_config.get_name()
    if quant_name != "modelslim":
        reasons.append(f"quant={quant_name!r}, expected 'modelslim'")
    if reasons:
        return reasons
    if not isinstance(pool, NPUMLATokenToKVPool):
        return [f"kv pool is {type(pool).__name__}, expected NPUMLATokenToKVPool"]
    if pool.page_size != 128:
        reasons.append(f"page_size={pool.page_size}, expected 128")
    if pool.post_capture_active:
        reasons.append("kv pool post_capture_active")
    dims = {
        "hidden_size": 6144,
        "kv_lora_rank": 512,
        "q_lora_rank": 2048,
        "qk_rope_head_dim": 64,
        "index_head_dim": 128,
        "vocab_size": 154880,
    }
    if expert_pool is not None:
        dims.update(
            n_routed_experts=256, num_experts_per_tok=8, scoring_func="sigmoid",
            topk_method="noaux_tc", n_group=1, topk_group=1, norm_topk_prob=True,
        )
    reasons.extend(
        f"{name}={getattr(model.config, name, None)!r}, expected {size}"
        for name, size in dims.items()
        if getattr(model.config, name, None) != size
    )
    if not getattr(model.config, "rope_interleave", True):
        reasons.append("packed MLA requires interleaved RoPE inputs")
    return reasons


def accept(model, pool, *, draft: bool):
    """Validate the native model and bind its existing weights and KV pool."""
    from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
        is_mla_preprocess_enabled,
    )

    expert_pool = None if draft else expert_pool_config()
    reasons = _packed_layout_reasons(model, pool, expert_pool=expert_pool)
    if reasons:
        return reasons, None
    if model.model.embed_tokens.weight.shape != (
        model.config.vocab_size,
        model.config.hidden_size,
    ):
        return [
            "input embeddings are not replicated; set SGLANG_ENABLE_EMBED_REPLICATION=1"
        ], None
    if draft and getattr(model.config, "num_nextn_predict_layers", 0) != 1:
        return [
            "num_nextn_predict_layers="
            f"{getattr(model.config, 'num_nextn_predict_layers', 0)}, expected 1"
        ], None
    bridge_cls = NextNBridge if draft else Glm52PackedDecodeBridge
    bridge = bridge_cls(model, packed_rope_split_half=is_mla_preprocess_enabled())
    bridge.expert_pool = expert_pool
    try:
        bridge._validate_pool(pool, 1 if draft else model.config.num_hidden_layers)
        bridge._indexer_rope_cache(bridge._get_first_attention())
        bridge._get_shared_cache(pool)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return [f"pool check failed: {exc}"], None
    return [], bridge


def _max_seq_len(seq_lens) -> int | None:
    """Return the maximum sequence length without per-element sync, or None if empty."""
    if seq_lens is None:
        return None
    if isinstance(seq_lens, torch.Tensor):
        if seq_lens.numel() == 0:
            return None
        return int(seq_lens.max().item())
    if len(seq_lens) == 0:
        return None
    return max(int(length) for length in seq_lens)


@dataclass
class _SharedFp8Cache:
    """Per-pool FP8 KV and indexer buffers shared across steps."""

    k_cache: list[torch.Tensor]
    index_k_buffer: list[torch.Tensor]
    index_k_scale_buffer: list[torch.Tensor]


@dataclass
class _DecodeBuffers:
    """Reusable device buffers for one packed decode/verify shape."""

    input_ids: torch.Tensor
    positions: torch.Tensor
    block_tables: torch.Tensor
    slot_mapping: torch.Tensor
    kv_seq_len: torch.Tensor
    q_seq_len: torch.Tensor
    mla_cos_cache: torch.Tensor
    mla_sin_cache: torch.Tensor
    page_starts: torch.Tensor
    indexer_cos_cache: torch.Tensor
    indexer_sin_cache: torch.Tensor
    previous_hidden_states: torch.Tensor | None = None
    short_context_indices: torch.Tensor | None = None
    seed_topk_indices: torch.Tensor | None = None
    expert_pool_votes: torch.Tensor | None = None
    expert_pool_live_rows: int = 0


class Glm52PackedDecodeBridge:
    """Builds packed decode/verify step inputs from an SGLang ``ForwardBatch``."""

    def __init__(self, model, *, packed_rope_split_half=True):
        self.model = model
        self.expert_pool: tuple[int, int] | None = None
        self._packed_rope_split_half = packed_rope_split_half
        self._shared_cache = None
        self._shared_pool = None
        self._shared_pool_ptrs = None
        self._buffers_by_signature = {}
        self.index_topk = int(getattr(model.config, "index_topk", 2048))
        self.short_verify = (
            self.index_topk > 0 and self.index_topk & (self.index_topk - 1) == 0
            and getattr(model.config, "num_attention_heads", None) == 64
        )

    def binding_layout(self, runtime):
        """Describe the GLM cache and selected shared weights for binding audits."""

        def layout(tensor):
            return [
                tensor.data_ptr(),
                list(tensor.shape),
                list(tensor.stride()),
                str(tensor.dtype),
            ]

        cache = self._shared_cache
        report = {
            field: [layout(tensor) for tensor in getattr(cache, field)]
            for field in ("k_cache", "index_k_buffer", "index_k_scale_buffer")
        }
        for key, obj in (("host", self.model), ("bladert", runtime.model)):
            report[key] = {
                name: layout(tensor)
                for name, tensor in obj.named_parameters()
                if not name.startswith("_megakernel")
                and (
                    "q_b_proj" in name
                    or name.endswith(("embed_tokens.weight", "lm_head.weight"))
                )
            }
        return report

    def _get_first_attention(self):
        inner_model = self.model.model
        if hasattr(inner_model, "decoder"):
            attention = inner_model.decoder.self_attn
            if attention.rotary_emb is None or not hasattr(attention, "indexer"):
                raise RuntimeError("Both MLA and DSA rotary caches are required.")
            return attention

        expected_layers = int(self.model.config.num_hidden_layers)
        if inner_model.start_layer != 0 or inner_model.end_layer != expected_layers:
            raise RuntimeError(
                "GLM-5.2 MegaKernel packed handoff requires pp_size=1: "
                f"start_layer={inner_model.start_layer}, "
                f"end_layer={inner_model.end_layer}, expected={expected_layers}."
            )
        attention = inner_model.layers[0].self_attn
        if attention.rotary_emb is None or not hasattr(attention, "indexer"):
            raise RuntimeError("Both MLA and DSA rotary caches are required.")
        return attention

    @staticmethod
    def _expanded_cos_sin(rotary_emb, positions: torch.Tensor, *, split_half=True):
        raw = rotary_emb.cos_sin_cache.index_select(0, positions.reshape(-1))
        cos, sin = raw.chunk(2, dim=-1)
        # MlaPrologV3 consumes split-half coefficients. The stock RoPE
        # operator uses adjacent even/odd pairs in the default interleaved path.
        if split_half:
            cos, sin = cos.repeat(1, 2), sin.repeat(1, 2)
        else:
            cos, sin = cos.repeat_interleave(2, dim=-1), sin.repeat_interleave(2, dim=-1)
        return cos.to(torch.bfloat16), sin.to(torch.bfloat16)

    @staticmethod
    def _indexer_rope_cache(attention) -> torch.Tensor:
        """Return BlockRT's raw [position, cos(32)+sin(32)] RoPE table."""

        cache = attention.indexer.rotary_emb.cos_sin_cache
        if cache.ndim != 2 or cache.shape[1] != 64:
            raise RuntimeError(
                "MegaKernel indexer_rope requires SGLang's raw [positions, 64] "
                "cache containing [cos(32), sin(32)]; got "
                f"shape={tuple(cache.shape)}."
            )
        if cache.dtype != torch.bfloat16:
            raise RuntimeError(
                "MegaKernel indexer_rope requires a BF16 RoPE cache; refusing "
                f"to allocate a converted copy from dtype={cache.dtype}."
            )
        return cache

    @staticmethod
    def _validate_pool(pool, expected_layers: int | None = None) -> None:
        dimensions = (
            int(pool.kv_lora_rank),
            int(pool.qk_rope_head_dim),
            int(pool.index_head_dim) if pool.index_head_dim is not None else None,
        )
        if dimensions != (512, 64, 128):
            raise RuntimeError(
                f"GLM-5.2 cache dimensions must be (512, 64, 128), got {dimensions}."
            )
        # 512 FP8 values, four FP32 scales and 64 BF16 rotary values.
        expected_cache_dim = 512 + 4 * 4 + 64 * 2
        if getattr(pool, "quant_block_size", None) != 128:
            raise RuntimeError(
                "MegaKernel packed MLAPO requires quant_block_size=128, got "
                f"{getattr(pool, 'quant_block_size', None)!r}."
            )
        if (
            pool.page_size != 128
            or pool.index_page_size != pool.page_size
            or pool.index_size != pool.size
            or pool.index_kpool != 1
            or pool.use_fia_nz
        ):
            raise RuntimeError(
                "The provider requires matching physical MLA and indexer pages"
            )
        if not pool.dsa_kv_cache_store_fp8:
            raise RuntimeError(
                "MegaKernel requires SGLang's packed FP8 DSA KV cache. Start "
                "the server with --kv-cache-dtype=fp8_e4m3 on an Ascend A5 "
                "device so npu_quant_lightning_indexer is enabled."
            )
        if pool.dtype != torch.float8_e4m3fn:
            raise RuntimeError(
                f"MegaKernel requires FP8 E4M3 logical KV dtype, got {pool.dtype}."
            )
        if (
            pool.store_dtype != torch.float8_e4m3fn
            or pool.kv_cache_dim != expected_cache_dim
            or pool.kr_cache_dim != 0
        ):
            raise RuntimeError(
                "Unexpected SGLang packed DSA KV layout: "
                f"k_store_dtype={pool.store_dtype}, "
                f"kv_cache_dim={pool.kv_cache_dim}, "
                f"kr_cache_dim={pool.kr_cache_dim}, "
                f"expected_dim={expected_cache_dim}."
            )
        if pool.index_k_scale_buffer is None:
            raise RuntimeError(
                "MegaKernel requires the SGLang FP32 Indexer scale cache."
            )
        if expected_layers is not None and pool.layer_num != expected_layers:
            raise RuntimeError(
                "The KV pool does not contain the complete decoder: "
                f"start_layer={pool.start_layer}, layer_num={pool.layer_num}, "
                f"expected={expected_layers}."
            )

    @staticmethod
    def _indexer_owner_layer(
        layer_id: int,
        physical_layer_ids: tuple[int, ...],
    ) -> int:
        """Return the preceding physical Indexer layer for a skipped layer."""

        owners = [owner for owner in physical_layer_ids if owner <= layer_id]
        if not owners:
            raise RuntimeError(
                f"Layer {layer_id} has no preceding physical Indexer cache; "
                f"physical layers are {physical_layer_ids}."
            )
        return owners[-1]

    @staticmethod
    def _zero_copy_flatten(
        tensor: torch.Tensor,
        *,
        width: int,
        dtype: torch.dtype,
        name: str,
    ) -> torch.Tensor:
        """Adapt a pool tensor to BlockRT shape without allocating storage."""

        if tensor.dtype != dtype:
            raise RuntimeError(
                f"{name} must keep SGLang's {dtype} storage, got {tensor.dtype}."
            )
        if tensor.shape[-1] != width:
            raise RuntimeError(
                f"{name} must have width {width}, got shape {tuple(tensor.shape)}."
            )
        if not tensor.is_contiguous():
            raise RuntimeError(
                f"{name} is not contiguous; refusing to call contiguous() "
                "because that would allocate a second KV cache."
            )
        # Each layer is a separate graph boundary inside the shared pool.
        view = tensor.detach().view(-1, width)
        if view.data_ptr() != tensor.data_ptr():
            raise RuntimeError(f"{name} reshape unexpectedly copied storage.")
        return view

    def _get_shared_cache(self, pool) -> _SharedFp8Cache:
        """Build no-copy per-layer views over SGLang-owned FP8 storage."""

        if self._shared_cache is not None:
            layer_ids = range(pool.start_layer, pool.start_layer + pool.layer_num)
            current_ptrs = tuple(pool.get_key_buffer(i).data_ptr() for i in layer_ids)
            if self._shared_pool is not pool or current_ptrs != self._shared_pool_ptrs:
                raise RuntimeError(
                    "The SGLang KV pool changed after MegaKernel graph capture."
                )
            return self._shared_cache

        layer_ids = tuple(range(pool.start_layer, pool.start_layer + pool.layer_num))
        physical_indexer_layers = tuple(pool.indexer_layer_ids)
        k_cache = []
        index_k_buffer = []
        index_k_scale_buffer = []
        for layer_id in layer_ids:
            layer_k_cache = pool.get_key_buffer(layer_id)
            if (
                layer_k_cache.dtype != torch.float8_e4m3fn
                or layer_k_cache.ndim != 4
                or tuple(layer_k_cache.shape[-2:]) != (1, pool.kv_cache_dim)
                or not layer_k_cache.is_contiguous()
            ):
                raise RuntimeError(
                    "SGLang MLA cache cannot be handed to MegaKernel without "
                    "copying: "
                    f"layer={layer_id}, shape={tuple(layer_k_cache.shape)}, "
                    f"dtype={layer_k_cache.dtype}, "
                    f"contiguous={layer_k_cache.is_contiguous()}."
                )
            # Detach the view from its layer-stacked base, keeping the same
            # address and 656-byte rows in the SGLang cache.
            k_cache.append(layer_k_cache.detach())

            owner = (
                layer_id
                if layer_id in pool.indexer_layer_id_to_slot
                else self._indexer_owner_layer(layer_id, physical_indexer_layers)
            )
            index_k_buffer.append(
                self._zero_copy_flatten(
                    pool.get_index_k_buffer(owner),
                    width=pool.index_head_dim,
                    dtype=torch.float8_e4m3fn,
                    name=f"index_k_cache[{layer_id}] (owner={owner})",
                )
            )
            index_k_scale_buffer.append(
                self._zero_copy_flatten(
                    pool.get_index_k_scale_buffer(owner),
                    width=1,
                    dtype=torch.float32,
                    name=f"index_k_scale[{layer_id}] (owner={owner})",
                )
            )

        self._shared_cache = _SharedFp8Cache(
            k_cache=k_cache,
            index_k_buffer=index_k_buffer,
            index_k_scale_buffer=index_k_scale_buffer,
        )
        self._shared_pool = pool
        self._shared_pool_ptrs = tuple(layer.data_ptr() for layer in k_cache)
        return self._shared_cache

    def _get_phase_buffers(
        self,
        *,
        phase: str,
        batch_size: int,
        num_tokens: int,
        block_table_width: int,
        page_size: int,
        device: torch.device,
        steps: int = 1,
    ) -> _DecodeBuffers:
        signature = (phase, batch_size, num_tokens, block_table_width, page_size, steps)
        buffers = self._buffers_by_signature.get(signature)
        if buffers is not None:
            return buffers
        buffers = _DecodeBuffers(
            # The suffix seed shares its address with the first row of the
            # Draft output.
            input_ids=torch.zeros(
                num_tokens * (steps + (phase == "suffix")),
                dtype=torch.int32, device=device,
            ),
            positions=torch.empty(steps * num_tokens, dtype=torch.int64, device=device),
            block_tables=torch.empty(
                (steps * batch_size, block_table_width),
                dtype=torch.int32,
                device=device,
            ),
            slot_mapping=torch.empty((steps * num_tokens, 1), dtype=torch.int64, device=device),
            kv_seq_len=torch.empty(steps * batch_size, dtype=torch.int32, device=device),
            q_seq_len=torch.full(
                (steps * batch_size,), num_tokens // batch_size, dtype=torch.int32, device=device
            ),
            mla_cos_cache=torch.empty(
                (steps * num_tokens, 64), dtype=torch.bfloat16, device=device
            ),
            mla_sin_cache=torch.empty(
                (steps * num_tokens, 64), dtype=torch.bfloat16, device=device
            ),
            indexer_cos_cache=torch.empty(
                (steps * num_tokens, 64), dtype=torch.bfloat16, device=device
            ),
            indexer_sin_cache=torch.empty(
                (steps * num_tokens, 64), dtype=torch.bfloat16, device=device
            ),
            page_starts=torch.arange(block_table_width, device=device) * page_size,
        )
        self._buffers_by_signature[signature] = buffers
        return buffers

    @staticmethod
    def _fill_block_tables(
        buffers,
        forward_batch,
        block_size,
        *,
        kv_seq_len,
        raw_batch_size=None,
        req_pool_indices=None,
        steps=1,
    ):
        # Slice the page starts before gathering the row. This also bounds reads
        # when the request table is narrower than the graph's page columns.
        width = buffers.block_tables.shape[1]
        table = _request_table()[:, : width * block_size : block_size]
        indices = (
            forward_batch.req_pool_indices
            if req_pool_indices is None
            else req_pool_indices
        )
        raw_bs = indices.numel() if raw_batch_size is None else int(raw_batch_size)
        indices = indices[:raw_bs].long()
        total_rows = kv_seq_len.numel()
        if raw_batch_size is None:
            slots = table.index_select(0, indices)
            pages = slots.div(block_size, rounding_mode="floor")
            pages = pages.repeat(total_rows // pages.shape[0], 1)
            columns = pages.shape[1]
            buffers.block_tables[:, :columns].copy_(
                pages.masked_fill(buffers.page_starts[:columns] >= kv_seq_len.view(-1, 1), -1)
            )
            if columns < width:
                buffers.block_tables[:, columns:].fill_(-1)
            return

        # Padded batch: fill [steps, raw_bs] from the request table and point
        # padded rows [raw_bs:batch_size] at dummy page 0 only.
        batch_size = total_rows // steps
        slots = table.index_select(0, indices)
        pages = slots.div(block_size, rounding_mode="floor")
        columns = pages.shape[1]
        bt_view = buffers.block_tables.view(steps, batch_size, width)
        kv_view = kv_seq_len.view(steps, batch_size, 1)
        bt_view[:, :raw_bs, :columns].copy_(
            pages.unsqueeze(0).expand(steps, raw_bs, columns).masked_fill(
                buffers.page_starts[:columns] >= kv_view[:, :raw_bs, :], -1
            )
        )
        if columns < width:
            bt_view[:, :raw_bs, columns:].fill_(-1)
        if raw_bs < batch_size:
            bt_view[:, raw_bs:, :].fill_(-1)
            bt_view[:, raw_bs:, 0].zero_()

    def _prepare(self, batch, ids, positions, phase, *, padded_batch_size=None):
        pool = get_token_to_kv_pool()
        cache = self._get_shared_cache(pool)
        rows, raw_size = ids.numel(), batch.batch_size
        size = raw_size if padded_batch_size is None else int(padded_batch_size)
        if (
            raw_size < 1 or raw_size > size or rows % raw_size
            or positions.shape != (rows,)
            or batch.out_cache_loc.numel() != rows
            or batch.req_pool_indices.numel() != raw_size
        ):
            raise ValueError("Expected equal query widths and one physical write slot per token")
        width = rows // raw_size
        padded_rows = size * width
        b = self._get_phase_buffers(
            phase=phase,
            batch_size=size,
            num_tokens=padded_rows,
            block_table_width=page_slots(),
            page_size=pool.page_size,
            device=ids.device,
        )
        if phase == "verify_short" and b.short_context_indices is None:
            b.short_context_indices = torch.empty(
                (size, width, 1, self.index_topk), dtype=torch.int32, device=ids.device
            )
        if (self.expert_pool is not None and phase in ("verify", "verify_short")
                and b.expert_pool_live_rows != rows):
            protected, suffix_experts = self.expert_pool
            top_k = self.model.config.num_experts_per_tok
            if protected < width and suffix_experts < top_k:
                # Reuse the captured address. -1 marks padding, 0 restricts without voting.
                if b.expert_pool_votes is None:
                    b.expert_pool_votes = torch.empty(padded_rows, dtype=torch.int32, device=ids.device)
                live = b.expert_pool_votes[:rows].view(raw_size, width)
                live.fill_(suffix_experts)
                live[:, :protected] = top_k
                if rows < padded_rows:
                    b.expert_pool_votes[rows:].fill_(-1)
            b.expert_pool_live_rows = rows
        if ids.device.type == "npu":
            from .target_metadata import stage_target

            stage_target(
                b, ids, positions, batch.out_cache_loc.reshape(-1),
                batch.req_pool_indices, _request_table(),
                self._get_first_attention().rotary_emb.cos_sin_cache, pool.page_size,
                split_half=self._packed_rope_split_half,
                index_rope=self._indexer_rope_cache(self._get_first_attention()),
                padded_batch=size,
            )
        else:
            b.input_ids[:rows].copy_(ids)
            b.positions[:rows].copy_(positions)
            b.kv_seq_len[:raw_size].copy_(positions.reshape(raw_size, -1)[:, -1] + 1)
            b.slot_mapping[:rows].copy_(batch.out_cache_loc.reshape(-1, 1))
            if raw_size < size:
                b.input_ids[rows:].zero_()
                b.positions[rows:].zero_()
                b.kv_seq_len[raw_size:].fill_(1)
                b.slot_mapping[rows:].zero_()
            self._fill_block_tables(
                b,
                batch,
                pool.page_size,
                kv_seq_len=b.kv_seq_len,
                raw_batch_size=raw_size if raw_size < size else None,
            )
            self._stage_rope(b)
            if b.short_context_indices is not None:
                index = torch.arange(self.index_topk, device=positions.device)
                visible = b.positions.reshape(size, -1, 1, 1) + 1
                if raw_size < size:
                    visible = visible.clone()
                    visible[raw_size:].fill_(1)
                b.short_context_indices.copy_(torch.where(index < visible, index, -1))
        return self._step_info(batch, pool, cache, b), b

    def _stage_rope(self, b):
        cos, sin = self._expanded_cos_sin(
            self._get_first_attention().rotary_emb, b.positions,
            split_half=self._packed_rope_split_half,
        )
        b.mla_cos_cache.copy_(cos)
        b.mla_sin_cache.copy_(sin)
        cos, sin = self._expanded_cos_sin(
            self._get_first_attention().indexer.rotary_emb, b.positions, split_half=False)
        b.indexer_cos_cache.copy_(cos)
        b.indexer_sin_cache.copy_(sin)

    def _step_info(self, batch, pool, cache, b, *, mtp=False):
        from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo

        attn = self._get_first_attention()
        index_rope = self._indexer_rope_cache(attn)
        return ForwardBatchInfo(
            sin_cos_cache=index_rope,
            index_cos_sin_cache=index_rope,
            k_cache=cache.k_cache,
            v_cache=[None] if mtp else [],
            index_k_buffer=cache.index_k_buffer,
            index_k_scale_buffer=cache.index_k_scale_buffer,
            num_blocks=cache.k_cache[0].shape[0],
            block_tables=b.block_tables,
            slot_mapping=b.slot_mapping,
            kv_seq_len=b.kv_seq_len,
            q_seq_len=b.q_seq_len,
            num_tokens=b.positions.numel(),
            mask=getattr(batch.spec_info, "custom_mask", None),
            index_rope_positions=b.positions,
            mla_cos_cache=b.mla_cos_cache,
            mla_sin_cache=b.mla_sin_cache,
            short_context_indices=b.short_context_indices,
            indexer_cos_cache=b.indexer_cos_cache,
            indexer_sin_cache=b.indexer_sin_cache,
            packed_rope_split_half=self._packed_rope_split_half,
            kv_pool=pool,
            expert_pool_votes=b.expert_pool_votes,
        )

    def clear_warmup_prefix(self, slots):
        """Initialize the one-token seed in the allocator's borrowed scratch pages."""
        cache = self._shared_cache
        if cache is None:
            return
        for keys, index, scale in zip(
            cache.k_cache, cache.index_k_buffer, cache.index_k_scale_buffer
        ):
            keys.view(torch.uint8).flatten(0, 1).index_fill_(0, slots, 0)
            index.view(torch.uint8).index_fill_(0, slots, 0)
            scale.index_fill_(0, slots, 1)

    @contextmanager
    def stage_capture_batch(self, batch, *, mode, steps, borrow_kv):
        """Lay out Target query tokens starting at position zero.

        Target capture writes slots ``0..width-1`` in ``mla_prolog`` before
        causal attention reads them, so it needs no pre-initialized prefix slot
        (unlike ``NextNBridge``, which starts at position 1 and zeroes slot 0).
        """
        from sgl_npu_mega.models.glm52.glm5_2_collectives import collective_p2p_policy

        width = batch.input_ids.numel() // batch.batch_size
        with collective_p2p_policy():
            with _stage_capture_batch(batch, width=width, borrow_kv=borrow_kv) as prepared:
                yield prepared

    def supports_batch_layout(self, batch, mode, *, steps, capture=False):
        """Check the target decode or verify input layout."""
        return target_shape_ok(batch, steps)

    def can_use_short_context(self, batch, mode, *, steps, capture=False, seq_lens=None):
        """Check whether target verify can use the short-context graph."""
        if not (
            mode == "target_verify"
            and self.short_verify
            and batch.input_ids.numel() == batch.batch_size * (steps + 1)
        ):
            return False
        if capture:
            return True
        max_len = _max_seq_len(seq_lens)
        return max_len is not None and max_len + steps + 1 <= self.index_topk

    def prewarm_serving_staging(self, batch, *, mode, variant, steps):
        """Stage with the live request table width and serving slot dtype."""
        if mode == "target_verify":
            batch = _spec_prewarm_batch(batch)
        self._target_inputs(batch, torch.zeros_like(batch.input_ids), mode, variant)

    def _target_inputs(self, batch, input_ids, mode, variant, *, padded_batch_size=None):
        extra = {}
        if padded_batch_size is not None:
            extra["padded_batch_size"] = padded_batch_size
        if mode == "target_verify":
            return self.build_target_verify(
                batch,
                input_ids,
                batch.positions,
                short=variant == TargetRoute.SHORT,
                **extra,
            )
        return self.build(batch, input_ids, batch.positions, **extra)

    def make_capture_recorder(self, runtime, batch, *, mode, variant, steps):
        """Stage Target inputs before returning its BlockRT recorder."""
        step = self._target_inputs(batch, torch.zeros_like(batch.input_ids), mode, variant)

        def build():
            return runtime.capture_target_graph(step.info, step.ids, step.positions, None)[0]

        return build

    def replay(
        self,
        unit,
        batch,
        *,
        mode,
        variant,
        steps,
        shape_key,
        copy_output,
        padded_batch_size=None,
    ):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        step = self._target_inputs(
            batch,
            batch.input_ids,
            mode,
            variant,
            padded_batch_size=padded_batch_size,
        )
        unit.update(step.info, step.ids, step.positions)
        unit.replay()
        logits, hidden = unit.outputs
        return LogitsProcessorOutput(
            next_token_logits=copy_output((shape_key, "logits"), logits),
            hidden_states=(
                copy_output((shape_key, "hidden"), hidden)
                if mode == "target_verify"
                else None
            ),
        )

    def build(self, forward_batch, input_ids, positions, *, padded_batch_size=None):
        """Build step inputs for one decode iteration."""
        info, buffers = self._prepare(
            forward_batch, input_ids, positions, "decode",
            padded_batch_size=padded_batch_size,
        )
        return StepInputs(info, buffers.input_ids, buffers.positions)

    def build_target_verify(
        self, forward_batch, input_ids, positions, *, short=False, padded_batch_size=None
    ):
        """Build step inputs for a target-verify iteration, optionally short-context."""
        if short and not self.short_verify:
            raise ValueError("Short target verify requires a supported index width and head count")
        phase = "verify_short" if short else "verify"
        info, buffers = self._prepare(
            forward_batch, input_ids, positions, phase,
            padded_batch_size=padded_batch_size,
        )
        return StepInputs(info, buffers.input_ids, buffers.positions)


class NextNBridge(Glm52PackedDecodeBridge):
    """Bridge that stages NextN/MTP suffix steps on top of the packed decode bridge."""

    def __init__(self, model, *, packed_rope_split_half=True):
        super().__init__(model, packed_rope_split_half=packed_rope_split_half)
        self._sample_rows = {}

    def has_valid_seed_topk(self, batch, *, size=None) -> bool:
        """Check whether ``batch.spec_info.dsa_topk_indices`` can seed long-context draft."""
        if not bool(getattr(self.model.config, "index_share_for_mtp_iteration", False)):
            return False
        if size is None:
            size = getattr(batch, "batch_size", 0)
        raw_seed_topk = getattr(
            getattr(batch, "spec_info", None), "dsa_topk_indices", None
        )
        return (
            raw_seed_topk is not None
            and raw_seed_topk.ndim == 2
            and raw_seed_topk.shape[1] == self.index_topk
            and 1 <= raw_seed_topk.shape[0] <= size
        )

    def can_use_short_context(self, batch, mode, *, steps, capture=False, seq_lens=None):
        """Check whether fused draft can use the short-context graph."""
        if not (mode == "draft_decode" and self.short_verify):
            return False
        if capture:
            return True
        max_len = _max_seq_len(seq_lens)
        return max_len is not None and max_len + steps - 1 <= self.index_topk

    def supports_batch_layout(self, batch, mode, *, steps, capture=False):
        """Check the draft seed and KV slot layout for capture or replay."""
        size = getattr(batch, "batch_size", 0)
        positions = getattr(batch, "positions", None)
        seed = getattr(batch, "spec_info", None)
        hidden = getattr(seed, "hidden_states", None)
        if size < 1 or positions is None or hidden is None:
            return False
        if capture:
            return positions.numel() == size and hidden.shape[0] == size
        ids = getattr(seed, "topk_index", None)
        slots = batch.out_cache_loc
        if mode == "draft_decode_step":
            # Called once per round inside ``can_run_graph`` (from
            # ``prepare_for_draft``) where ``out_cache_loc`` still holds the
            # whole round's ``(size * steps,)`` buffer. ``draft_forward`` later
            # slices ``out_cache_loc[i]`` to ``(size,)`` before each ``replay``.
            layout_ok = positions.shape == (size,) and getattr(slots, "shape", None) == (
                size * steps,
            )
        else:
            layout_ok = (
                positions.numel() == size
                and slots is not None
                and slots.numel() == size * steps
            )
        return (
            layout_ok
            and getattr(ids, "shape", None) == (size, 1)
            and hidden.dtype == torch.bfloat16
            and hidden.shape == (size, self.model.config.hidden_size)
        )

    def _mtp_inputs(
        self, batch, ids, hidden, slots, *, short=False, padded_batch_size=None
    ):
        extra = {}
        if padded_batch_size is not None:
            extra["padded_batch_size"] = padded_batch_size
        first, later = self.suffix(
            batch,
            ids,
            batch.positions,
            hidden,
            slots,
            short=short,
            **extra,
        )
        size = ids.shape[0] if padded_batch_size is None else int(padded_batch_size)
        device = first.ids.device
        key = (size, device)
        # Row indices are a stable capture input across replays of this shape.
        if key not in self._sample_rows:
            self._sample_rows[key] = torch.arange(size, dtype=torch.int64, device=device)
        return {
            "first_batch_info": first.info,
            "input_ids": first.ids,
            "positions": first.positions,
            "target_hidden_states": first.hidden,
            "token_indices_to_sample": self._sample_rows[key],
            "next_batch_infos": later,
        }, first

    def draft_round_inputs(
        self,
        batch,
        ids,
        hidden,
        *,
        steps,
        short,
        bind_output=False,
        padded_batch_size=None,
    ):
        raw_size = ids.shape[0]
        slots = per_step_draft_out_cache_loc(
            batch.out_cache_loc[: steps * raw_size], raw_size, 1, steps
        )
        # The returned chain includes the seed; only N-1 steps write KV.
        inputs, first = self._mtp_inputs(
            batch,
            ids,
            hidden,
            slots[:-1],
            short=short,
            padded_batch_size=padded_batch_size,
        )
        if bind_output:
            inputs["draft_output_buffer"] = first.draft_tokens
        return inputs

    def _draft_step_inputs(
        self, batch, ids, hidden, slots, *, padded_batch_size=None
    ):
        raw_size = ids.shape[0]
        first, _ = self.suffix(
            batch,
            ids,
            batch.positions,
            hidden,
            slots[:raw_size].unsqueeze(0),
            phase="draft_step",
            padded_batch_size=padded_batch_size,
        )
        return {
            "batch_info": first.info,
            "input_ids": first.ids,
            "positions": first.positions,
            "previous_hidden_states": first.hidden,
        }

    def prewarm_serving_staging(self, batch, *, mode, variant, steps):
        """Stage with the live request table width and serving slot dtype."""
        batch = _spec_prewarm_batch(batch)
        seed = batch.spec_info
        ids = torch.zeros_like(seed.topk_index.reshape(-1))
        hidden = torch.zeros_like(seed.hidden_states)
        if mode == "draft_decode_step":
            slots = batch.out_cache_loc.view(batch.batch_size, steps)[:, 0].contiguous()
            self._draft_step_inputs(batch, ids, hidden, slots)
            return
        self.draft_round_inputs(
            batch, ids, hidden, steps=steps,
            short=variant == TargetRoute.SHORT, bind_output=True,
        )

    def make_capture_recorder(self, runtime, batch, *, mode, variant, steps):
        """Build a recorder for the selected Draft mode using staged inputs."""
        seed = batch.spec_info
        ids = torch.zeros_like(seed.topk_index.reshape(-1))
        hidden = torch.zeros_like(seed.hidden_states)
        if mode == "draft_decode_step":
            inputs = self._draft_step_inputs(batch, ids, hidden, batch.out_cache_loc)
            return partial(runtime.capture_step_graph, **inputs)
        inputs = self.draft_round_inputs(
            batch, ids, hidden, steps=steps, short=variant == TargetRoute.SHORT, bind_output=True
        )
        return partial(runtime.capture_suffix_graph, num_spec_steps=steps - 1, **inputs)

    def replay(
        self,
        unit,
        batch,
        *,
        mode,
        variant,
        steps,
        shape_key,
        copy_output,
        raw_batch_size=None,
        padded_batch_size=None,
    ):
        seed = batch.spec_info
        if mode == "draft_decode_step":
            raw_bs = (
                batch.input_ids.shape[0]
                if raw_batch_size is None
                else int(raw_batch_size)
            )
            padded_bs = (
                raw_bs if padded_batch_size is None else int(padded_batch_size)
            )
            inputs = self._draft_step_inputs(
                batch,
                batch.input_ids[:raw_bs],
                seed.hidden_states[:raw_bs],
                batch.out_cache_loc,
                padded_batch_size=padded_bs if padded_bs != raw_bs else None,
            )
            unit.update(**inputs)
            unit.replay()
            return unit.outputs[:raw_bs] if raw_bs < padded_bs else unit.outputs

        raw_bs = (
            seed.topk_index.shape[0]
            if raw_batch_size is None
            else int(raw_batch_size)
        )
        padded_bs = (
            batch.batch_size
            if padded_batch_size is None
            else int(padded_batch_size)
        )
        extra = {}
        if padded_bs != raw_bs:
            extra["padded_batch_size"] = padded_bs
        inputs = self.draft_round_inputs(
            batch,
            seed.topk_index[:raw_bs].reshape(-1),
            seed.hidden_states[:raw_bs],
            steps=steps,
            short=variant == TargetRoute.SHORT,
            **extra,
        )
        unit.update(**inputs)
        unit.replay()

        tokens = unit.outputs.token_ids
        if tokens.shape != (padded_bs, steps):
            raise RuntimeError("Invalid NextN suffix width")
        return copy_output((shape_key, "tokens"), tokens, dtype=seed.topk_index.dtype)

    @contextmanager
    def stage_capture_batch(self, batch, *, mode, steps, borrow_kv):
        """Borrow write slots for one draft step or a whole draft round."""
        from sgl_npu_mega.models.glm52.glm5_2_collectives import collective_p2p_policy

        @contextmanager
        def _staged():
            with _stage_capture_batch(
                batch,
                width=1 if mode == "draft_decode_step" else steps,
                borrow_kv=borrow_kv,
                init_prefix=self.clear_warmup_prefix,
            ) as prepared:
                if prepared is not None and mode == "draft_decode_step":
                    # Stepwise warmup replays prepared.input_ids directly; the host
                    # draft graph runner can leave it None or uninitialized graph-pool memory.
                    seed = getattr(prepared, "spec_info", None)
                    if seed is not None and getattr(seed, "topk_index", None) is not None:
                        prepared.input_ids = torch.zeros_like(seed.topk_index.reshape(-1))
                    else:
                        prepared.input_ids = torch.zeros(
                            (prepared.batch_size,),
                            dtype=torch.int32,
                            device=prepared.positions.device,
                        )
                yield prepared

        with collective_p2p_policy():
            with _staged() as prepared:
                yield prepared

    def clear_warmup_prefix(self, slots):
        """Initialize the one-token seed in the allocator's borrowed scratch pages."""
        cache = self._shared_cache
        if cache is None:
            return
        for keys, index, scale in zip(
            cache.k_cache, cache.index_k_buffer, cache.index_k_scale_buffer
        ):
            keys.view(torch.uint8).flatten(0, 1).index_fill_(0, slots, 0)
            index.view(torch.uint8).index_fill_(0, slots, 0)
            scale.index_fill_(0, slots, 1)

    def suffix(
        self,
        batch,
        ids,
        positions,
        hidden,
        slots,
        *,
        short=False,
        phase="suffix",
        padded_batch_size=None,
    ):
        """Stage the suffix seed and return per-step decode inputs."""
        raw_size = ids.shape[0] if ids.ndim == 1 else 0
        size = raw_size if padded_batch_size is None else int(padded_batch_size)
        if (
            raw_size < 1 or raw_size > size
            or batch.req_pool_indices.numel() < raw_size
            or positions.ndim != 1 or positions.shape[0] < raw_size
            or hidden.shape != (raw_size, self.model.config.hidden_size)
        ):
            raise ValueError("Invalid suffix seed; expected [B] token/position and [B,H] hidden")
        if slots.ndim != 2 or slots.shape[1] != raw_size or len(slots) < 1:
            raise ValueError("Expected one D-local physical slot per request and step")

        req_indices = batch.req_pool_indices[:raw_size]
        live_positions = positions[:raw_size]
        # Stage [step, request] pages and RoPE once; each step keeps its own views.
        count = slots.shape[0]
        pool = get_token_to_kv_pool()
        cache = self._get_shared_cache(pool)
        b = self._get_phase_buffers(
            phase=phase,
            batch_size=size,
            num_tokens=size,
            steps=count,
            block_table_width=page_slots(),
            page_size=pool.page_size,
            device=ids.device,
        )
        if short and not self.short_verify:
            raise ValueError("Short draft requires a supported index width and head count")
        if short and b.short_context_indices is None:
            b.short_context_indices = torch.empty(
                (count, size, 1, self.index_topk), dtype=torch.int32, device=ids.device)
        # This buffer signature also serves long contexts; never expose stale indices.
        staged_indices = b.short_context_indices
        if not short:
            b.short_context_indices = None
        try:
            stepwise = phase == "draft_step"
            seed = b.input_ids if stepwise else b.input_ids[:size].detach()
            use_device_staging = (
                ids.device.type == "npu" and getattr(batch.spec_info, "custom_mask", None) is None
            )
            if b.previous_hidden_states is None:
                b.previous_hidden_states = torch.empty(
                    (size, hidden.shape[1]),
                    dtype=hidden.dtype,
                    device=hidden.device,
                )
            if not use_device_staging:
                b.previous_hidden_states[:raw_size].copy_(hidden)
                if raw_size < size:
                    b.previous_hidden_states[raw_size:].zero_()
            # GLM-5.2/5.3 MTP IndexShare seeds all draft decode steps with the
            # draft-extend verified prefix window [0..pos_step0-1], keeping
            # actual_seq_lengths_kv aligned with the visible prefix so CANN
            # sparse attention matches SGLang's AscendC draft reader bit-for-bit.
            index_share = bool(
                getattr(self.model.config, "index_share_for_mtp_iteration", False)
            )
            use_seed_topk = (
                not short
                and phase == "suffix"
                # Bound the seed by live rows. A padded graph's batch_size is
                # larger, and padding rows must not count as a valid top-k.
                and self.has_valid_seed_topk(batch, size=raw_size)
            )
            if use_seed_topk:
                raw_seed_topk = batch.spec_info.dsa_topk_indices
                if b.seed_topk_indices is None:
                    b.seed_topk_indices = torch.full(
                        (size, 1, 1, self.index_topk),
                        -1,
                        dtype=torch.int32,
                        device=ids.device,
                    )
                rows_seed = raw_seed_topk.shape[0]
                b.seed_topk_indices[:rows_seed, 0, 0, :].copy_(raw_seed_topk)
                if rows_seed < size:
                    b.seed_topk_indices[rows_seed:].fill_(-1)
            fixed_prefix = bool((short or use_seed_topk) and index_share)
            if use_device_staging:
                from .target_metadata import stage_target

                stage_target(
                    b, ids, live_positions, slots.reshape(-1), req_indices,
                    _request_table(),
                    self._get_first_attention().rotary_emb.cos_sin_cache, pool.page_size,
                    steps=count, split_half=self._packed_rope_split_half,
                    index_rope=self._indexer_rope_cache(self._get_first_attention()),
                    fixed_prefix_window=fixed_prefix,
                    hidden=hidden,
                    padded_batch=size,
                )
            else:
                seed[:raw_size].copy_(ids)
                if raw_size < size:
                    seed[raw_size:].zero_()
                pos_view = b.positions.view(count, size)
                pos_view[:, :raw_size].copy_(
                    live_positions + torch.arange(count, device=positions.device).view(-1, 1)
                )
                if raw_size < size:
                    pos_view[:, raw_size:].zero_()
                slot_view = b.slot_mapping.view(count, size, 1)
                slot_view[:, :raw_size, 0].copy_(slots)
                if raw_size < size:
                    slot_view[:, raw_size:, 0].zero_()
                kv_view = b.kv_seq_len.view(count, size)
                if fixed_prefix:
                    prefix_len = live_positions.clamp_min(1)
                    kv_view[:, :raw_size].copy_(prefix_len.unsqueeze(0).expand(count, raw_size))
                else:
                    kv_view[:, :raw_size].copy_(pos_view[:, :raw_size] + 1)
                if raw_size < size:
                    kv_view[:, raw_size:].fill_(1)
                self._fill_block_tables(
                    b,
                    batch,
                    pool.page_size,
                    kv_seq_len=b.kv_seq_len,
                    raw_batch_size=raw_size if raw_size < size else None,
                    req_pool_indices=req_indices,
                    steps=count,
                )
                self._stage_rope(b)
                if b.short_context_indices is not None:
                    index = torch.arange(self.index_topk, device=positions.device)
                    if fixed_prefix:
                        live_visible = live_positions.clamp_min(1).reshape(
                            1, raw_size, 1, 1
                        ).expand(count, raw_size, 1, 1)
                    else:
                        live_visible = pos_view[:, :raw_size].reshape(count, raw_size, 1, 1) + 1
                    if raw_size < size:
                        visible = torch.ones(
                            (count, size, 1, 1),
                            dtype=live_visible.dtype,
                            device=live_visible.device,
                        )
                        visible[:, :raw_size] = live_visible
                    else:
                        visible = live_visible
                    b.short_context_indices.copy_(torch.where(index < visible, index, -1))
            all_steps = self._step_info(batch, pool, cache, b, mtp=True)
        finally:
            b.short_context_indices = staged_indices
        if stepwise:
            return StepInputs(all_steps, b.input_ids, b.positions, b.previous_hidden_states), ()

        # The DAG must preserve each sliced address instead of resolving it to
        # the base tensor shared by all steps.
        steps = [
            replace(
                all_steps,
                block_tables=b.block_tables[i * size:(i + 1) * size].detach(),
                slot_mapping=b.slot_mapping[i * size:(i + 1) * size].detach(),
                kv_seq_len=b.kv_seq_len[i * size:(i + 1) * size].detach(),
                q_seq_len=b.q_seq_len[i * size:(i + 1) * size].detach(),
                num_tokens=size,
                short_context_indices=(staged_indices[i:i + 1].transpose(0, 1).detach()
                                       if short else None),
                seed_topk_indices=(b.seed_topk_indices if use_seed_topk and i == 0 else None),
                index_rope_positions=b.positions[i * size:(i + 1) * size].detach(),
                indexer_cos_cache=b.indexer_cos_cache[i * size:(i + 1) * size].detach(),
                indexer_sin_cache=b.indexer_sin_cache[i * size:(i + 1) * size].detach(),
                mla_cos_cache=b.mla_cos_cache[i * size:(i + 1) * size].detach(),
                mla_sin_cache=b.mla_sin_cache[i * size:(i + 1) * size].detach(),
            )
            for i in range(count)
        ]
        first, *later = steps
        first._packed_suffix_storage = True
        seed_inputs = StepInputs(first, seed, first.index_rope_positions,
                                 b.previous_hidden_states, b.input_ids.view(-1, size))
        return seed_inputs, tuple(later)
