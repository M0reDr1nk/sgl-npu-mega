"""DAG runner for the original GLM-5.2 MTP proposer."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from blade.graph.cache.model import ModelCache
from blade.graph.compile.graph_unit import GraphUnit
from blade.graph.compile.scheduling import moe_callback_options

from sgl_npu_mega.models.glm52.model_args import (
    ForwardBatchInfo,
    classify_tensor_field as _classify_tensor_field,
)
from sgl_npu_mega.models.glm52.glm5_2_mtp import (
    Glm52MTPDraftOutput,
    Glm52MTPProposer,
)
from sgl_npu_mega.integration.tensor_bind import (
    AddressChangedError as _StagingAddressChanged,
    FieldBinder,
    copy_into as _copy_into,
    fast_pool_snapshot as _pool_snapshot,
    tensor_meta as _tensor_meta,
    verify_bound_tensor as _verify_bound_tensor,
)
from sgl_npu_mega.integration.graph_registry import (
    dump_dag_nodes_to_file as _dump_dag_nodes_to_file,
    record_graph,
)

_MASK64 = 0xFFFFFFFFFFFFFFFF
_GOLDEN = 0x9E3779B97F4A7C15


def _mix(value: int, item: int) -> int:
    value ^= item + _GOLDEN + (value << 6) + (value >> 2)
    return value & _MASK64


def _alloc_staging(src: torch.Tensor) -> torch.Tensor:
    """Allocate a fixed buffer on ``src``'s device and copy ``src`` into it."""
    buf = torch.empty(src.shape, dtype=src.dtype, device=src.device)
    buf.copy_(src)
    return buf


def _debug_fbi_fields(tag: str, fbi: ForwardBatchInfo | None) -> None:
    """Print every field of one ForwardBatchInfo (shape/dtype/ptr hint)."""
    if fbi is None:
        print(f"[MTP-DEBUG] {tag}: None", flush=True)
        return
    for name in [f.name for f in dataclasses.fields(fbi)]:
        if not hasattr(fbi, name):
            continue
        value = getattr(fbi, name)
        if isinstance(value, torch.Tensor):
            print(
                f"[MTP-DEBUG] {tag}.{name}: Tensor shape={tuple(value.shape)} "
                f"dtype={value.dtype} ptr={value.data_ptr()}",
                flush=True,
            )
        elif isinstance(value, (list, tuple)):
            items = []
            for x in value:
                if x is None:
                    items.append("None")
                elif isinstance(x, torch.Tensor):
                    items.append(f"T{tuple(x.shape)}@{x.data_ptr()}")
                else:
                    items.append(str(type(x).__name__))
            print(
                f"[MTP-DEBUG] {tag}.{name}: {type(value).__name__}["
                f"{len(value)}] {items[:6]}{'...' if len(value) > 6 else ''}",
                flush=True,
            )
        else:
            print(
                f"[MTP-DEBUG] {tag}.{name}: {type(value).__name__} "
                f"value={value!r}",
                flush=True,
            )


_KEY_VALUE_FIELDS = frozenset(
    {
        "block_tables",
        "kv_seq_len",
        "k_seq_len",
        "q_seq_len",
        "slot_mapping",
        "index_rope_positions",
        "mla_cos_cache",
        "mla_sin_cache",
        "positions",
    }
)


def _debug_fbi_shape_fingerprint(tag: str, fbi: ForwardBatchInfo | None) -> str:
    """Compact one-line shape fingerprint for comparison.

    For the paged/index fields that C++ tiling reads at graph build time,
    the head values are appended too, so a synthesized input can be
    diffed against a real one instead of comparing blind shapes.
    """
    if fbi is None:
        return f"{tag}=None"
    parts = []
    for name in [f.name for f in dataclasses.fields(fbi)]:
        if not hasattr(fbi, name):
            continue
        value = getattr(fbi, name)
        if isinstance(value, torch.Tensor):
            item = f"{name}:{tuple(value.shape)}:{value.dtype}"
            if name in _KEY_VALUE_FIELDS and value.numel() > 0:
                item += f":head={value.flatten()[:8].tolist()}"
            parts.append(item)
        elif isinstance(value, (list, tuple)):
            ptrs = [
                x.data_ptr()
                for x in value[:8]
                if isinstance(x, torch.Tensor)
            ]
            parts.append(
                f"{name}:list{len(value)}:ptr={ptrs}"
            )
        else:
            parts.append(f"{name}:{value!r}")
    return f"{tag}=[{','.join(parts)}]"


_VALUE_HASH_FIELDS = frozenset(
    {
        "block_tables",
        "slot_mapping",
        "kv_seq_len",
        "q_seq_len",
        "index_rope_positions",
        "mla_cos_cache",
        "mla_sin_cache",
    }
)


def _hash_tensor_values(t: torch.Tensor | None) -> int:
    """Value fingerprint of one tensor, folded through ``_mix``."""
    if t is None or not isinstance(t, torch.Tensor) or t.numel() == 0:
        return 0
    h = 0
    for item in t.detach().cpu().reshape(-1).tolist():
        h = _mix(h, hash(item))
    return h


def _hash_value_fields(fbi: ForwardBatchInfo | None) -> int:
    """Hash the paged/indexer field VALUES that change per KV layout.

    Experimental (MK_MTP_VALUE_HASH=1): if the compiled MTP graph bakes
    geometry from these tensors' host values at build time, then two requests
    that differ only in slot_mapping / kv_seq_len / block_tables (same shape,
    same topology key) must NOT share one cached graph.  This folds the values
    into the key so a layout mismatch rebuilds instead of replaying a graph
    captured for different paging geometry (the synthetic-vs-real bs=2 crash).
    """
    if fbi is None:
        return 0
    subset = os.environ.get("MK_MTP_VALUE_HASH_FIELDS", "").strip()
    if subset:
        fields = _VALUE_HASH_FIELDS & frozenset(
            f.strip() for f in subset.split(",") if f.strip()
        )
    else:
        fields = _VALUE_HASH_FIELDS
    h = 0
    for name in sorted(fields):
        value = getattr(fbi, name, None)
        if isinstance(value, torch.Tensor):
            h = _mix(h, _hash_tensor_values(value))
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, torch.Tensor):
                    h = _mix(h, _hash_tensor_values(item))
    return h


def _hash_fbi(fbi: ForwardBatchInfo | None) -> int:
    """Hash only the batch-info fields that change the captured graph topology.

    Token/request content (slot_mapping, block_tables, kv_seq_len, ...) is a
    per-call input that is copied into stable staging buffers, so hashing its
    values would rebuild the graph every step.  Persistent pool addresses are
    process-lifetime and verified by the staging layer instead.  Only
    ``num_blocks`` / ``mask_type`` / ``num_tokens`` (which influence the
    paged-attention shape) must land in the key so different KV geometries no
    longer alias the same cache entry.

    With MK_MTP_VALUE_HASH=1 the paged/indexer field values are folded in too
    (see ``_hash_value_fields``) — diagnostic mode to prove whether a cached
    graph bakes geometry from those values at build time.
    """
    if fbi is None:
        return 0
    h = 0
    h = _mix(h, int(getattr(fbi, "num_blocks", 0) or 0))
    h = _mix(h, int(getattr(fbi, "mask_type", 0) or 0))
    h = _mix(h, int(getattr(fbi, "num_tokens", 0) or 0))
    h = _mix(h, int(getattr(fbi, "short_context_indices", None) is not None))
    if os.environ.get("MK_MTP_VALUE_HASH", "0").strip().lower() in (
        "1", "true", "yes", "on",
    ):
        h = _mix(h, _hash_value_fields(fbi))
    return h


def _hash_fbi_seq(fbis: Sequence[ForwardBatchInfo] | None) -> int:
    """Combine the topology hash of every recurrent step's batch info."""
    h = 0
    for fbi in fbis or ():
        h = _mix(h, _hash_fbi(fbi))
    if fbis is not None:
        h = _mix(h, len(fbis))
    return h


class _MTPGraphStaging:
    """Stable graph-bound buffers for one cache key.

    A captured MTP DAG reads its inputs at fixed addresses.  SGLang hands the
    runner fresh Python tensors on every step, so without stable storage those
    buffers never receive the new values — the graph replays stale data (the
    historical token-0 / all-zero-recycle bug).  This class owns one fixed
    buffer per value input and refreshes it from the caller's tensors on every
    hit, while persistent pools (KV caches, rope tables) are referenced and
    address-verified rather than copied.

    The staged ``ForwardBatchInfo`` is a fresh object handed to DAG capture:
    fields whose caller guarantees a stable buffer point at the caller's tensor
    directly (address-verified on every hit), the remaining fields point at the
    staging copies refreshed on every hit, and persistent fields reference the
    template's pools.
    """

    def __init__(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        next_batch_infos: Sequence[ForwardBatchInfo] | None,
        *,
        bind_direct: bool = False,
    ) -> None:
        self.num_spec_steps = num_spec_steps
        # Value inputs bound by the captured graph.  On a serving build the
        # caller's tensors live in stable buffers (SGLang phase buffers for
        # input_ids/positions, the current step's buffers for the hidden states
        # and sample indices), so bind them directly and only verify the address
        # on every hit; prewarm builds (synthetic tensors) keep staging copies.
        self._top_bound: dict[str, tuple] = {}

        def _top(name, src):
            if bind_direct:
                self._top_bound[name] = _tensor_meta(src)
                return src
            return _alloc_staging(src)

        self.input_ids = _top("input_ids", input_ids)
        self.positions = _top("positions", positions)
        self.target_hidden_states = _top("target_hidden_states", target_hidden_states)
        self.token_indices_to_sample = _top(
            "token_indices_to_sample", token_indices_to_sample
        )
        # Per-step staged ForwardBatchInfo + their token/request staging.
        self.staged_first = _MTPStagedFBI(first_batch_info, bind_direct=bind_direct)
        self.staged_next: list[_MTPStagedFBI] = []
        for info in (next_batch_infos or ()):
            self.staged_next.append(_MTPStagedFBI(info, bind_direct=bind_direct))
        # First-call values are already staged; nothing else to refresh before
        # the initial capture / replay.
        self._synced = True

    def next_infos(self):
        """Return staged info objects for the recurrent steps, if any."""
        if not self.staged_next:
            return None
        return tuple(s.info for s in self.staged_next)

    def first_info(self):
        """Return the staged info for the first MTP step."""
        return self.staged_first.info

    def sync_inputs(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        next_batch_infos: Sequence[ForwardBatchInfo] | None,
    ) -> None:
        """Refresh the graph-bound buffers from the caller's fresh tensors."""
        for name, src in (
            ("input_ids", input_ids),
            ("positions", positions),
            ("target_hidden_states", target_hidden_states),
            ("token_indices_to_sample", token_indices_to_sample),
        ):
            meta = self._top_bound.get(name)
            if meta is None:
                _copy_into(getattr(self, name), src, name, prefix="tensor_bind")
                continue
            _verify_bound_tensor(meta, src, name, label="MTP replay input")
        # KV pools / rope tables are shared by every step; validate them once
        # (24 snapshot walks -> 4) and only cheap identity checks afterwards.
        self.staged_first.sync_inputs(first_batch_info, check_persistent=True)
        for staged, src in zip(self.staged_next, (next_batch_infos or ())):
            staged.sync_inputs(src, check_persistent=False)
        self._synced = True


class _MTPStagedFBI:
    """Staging bookkeeping for one staged ForwardBatchInfo.

    Attributes
    ----------
    info : ForwardBatchInfo
        Object handed to DAG capture; its tensor fields point either at the
        caller's stable buffers (``bound``) or at this object's staging copies.
    staging : dict[str, Tensor]
        Copied token/request buffers owned here; ``sync_inputs`` refreshes them
        from the latest ForwardBatchInfo on every replay hit.
    bound : dict[str, tuple]
        (data_ptr, shape, dtype) of caller tensors bound directly; a mismatch
        means the caller moved a buffer the graph is hard-bound to.
    persistent_addrs : dict[str, Any]
        ``_pool_snapshot`` of every persistent pool, verified on each hit.
    """

    def __init__(self, fbi: ForwardBatchInfo, *, bind_direct: bool = False) -> None:
        # Copied fields (``staging``) and directly-bound fields (``bound``),
        # mirroring the target-side ``PrewarmEntry.staging`` bookkeeping.
        n0 = int(getattr(fbi, "num_tokens", 0) or 0)
        block_tables = getattr(fbi, "block_tables", None)
        if isinstance(block_tables, torch.Tensor):
            bs0 = int(block_tables.shape[0])
        else:
            kv_seq_len = getattr(fbi, "kv_seq_len", None)
            bs0 = int(kv_seq_len.numel()) if isinstance(kv_seq_len, torch.Tensor) else n0

        def _is_persistent(name: str, value: torch.Tensor) -> bool:
            return _classify_tensor_field(name, int(value.shape[0]), n0, bs0) == "persistent"

        self.info, self._binder = FieldBinder.stage_object(
            fbi,
            ignored_fields=("mask",),
            is_persistent=_is_persistent,
            bind_direct=bind_direct,
            copy_prefix="tensor_bind",
            bound_label="MTP replay input",
            persistent_error_prefix="MTP replay input pool",
            snapshot_fn=_pool_snapshot,
        )
        self.staging = self._binder.dynamic
        self.bound = self._binder.bound
        self.persistent_addrs = self._binder.persistent_addrs

    def sync_inputs(self, fbi: ForwardBatchInfo, *, check_persistent: bool = True) -> None:
        """Refresh staged fields and validate directly-bound ones."""
        self._binder.sync(
            fbi,
            check_persistent=check_persistent,
            field_name_prefix="fbi.",
        )


@dataclass(frozen=True)
class Glm52MTPGraphCacheKey:
    """Immutable identity of a recorded MTP draft graph."""

    batch_size: int
    first_num_tokens: int
    num_spec_steps: int
    num_mtp_layers: int
    first_batch_info_hash: int
    next_batch_infos_hash: int
    return_step_logits: bool

    def hash(self) -> int:
        """Return a stable hash of all cache-key fields."""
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
        capacity_env = os.getenv("MK_MTP_GRAPH_CAPACITY", "").strip()
        if capacity_env:
            try:
                cache_capacity = max(1, int(capacity_env))
            except ValueError:
                pass
        self.graph_cache = ModelCache(capacity=cache_capacity)
        # On a real serving build (warm_run=True) bind the caller's stable
        # per-step metadata buffers directly and only stage the per-call tensors;
        # a hit then costs a few pointer comparisons instead of ~46 copies + 24
        # address walks.
        self._full_staging_keys: set[int] = set()
        self._last_call_was_miss = False
        self._in_sequence_call = False
        self._pending_draft: (
            tuple[
                _MTPGraphStaging,
                Glm52MTPDraftOutput,
                torch.Tensor,
                torch.Tensor | None,
            ]
            | None
        ) = None
    def _build_recorded(self, capture, shape=None):
        graph = capture.build(
            device_id=self.device_id,
            **moe_callback_options(self.num_experts, self.skip_steps),
        )
        fused_names = graph.op_names
        dump_nodes = fused_names if fused_names else capture.nodes
        record_graph(
            dump_nodes,
            model_label="DRAFT",
            graph_id=graph.graph_id,
            tp_rank=self.proposer.mtp_model.tp_rank,
            device_id=self.device_id,
            shape=shape,
        )
        if self.proposer.mtp_model.tp_rank == 0:
            print("\n===== MTP DAG NODES (post-fusion) =====", flush=True)
            for op_id, item in enumerate(dump_nodes):
                op_name = item if isinstance(item, str) else item.op_name
                print(f"opId={op_id:<4} op={op_name:<40}", flush=True)
            print("===== END MTP DAG NODES =====\n", flush=True)
            _dump_dag_nodes_to_file(
                dump_nodes,
                model_label="DRAFT",
                filename="dag_nodes_draft.txt",
                tp_rank=self.proposer.mtp_model.tp_rank,
                graph_id=graph.graph_id,
            )
        return graph

    def build_open_draft_capture(self):
        """Build the Session recorded by the surrounding run_once walk."""
        from blade.graph.capture import current_capture

        pending = self._pending_draft
        capture = current_capture()
        if pending is None or capture is None:
            raise RuntimeError("Draft run_once did not record an open capture")
        staging, output, draft_token_ids_tensor, later_sample_indices = pending
        shape = {
            "batch_size": int(staging.token_indices_to_sample.numel()),
            "input_ids": list(staging.input_ids.shape),
            "num_spec_steps": int(staging.num_spec_steps),
        }
        graph = self._build_recorded(capture, shape=shape)

        def _update(**kwargs):
            return staging.sync_inputs(**kwargs)

        unit = GraphUnit(
            replay=graph.run,
            outputs=output,
            update=_update,
            runtime=graph,
        )
        unit.staging = staging
        unit.bound_inputs = (draft_token_ids_tensor, later_sample_indices)
        self._pending_draft = None
        return unit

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
        build: bool = True,
    ) -> tuple[Any, Glm52MTPDraftOutput]:
        from blade.graph.capture import current_capture

        position_zero = torch.tensor(0, dtype=positions.dtype, device=positions.device)
        active = current_capture()

        def fill(capture):
            output = self.proposer(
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
            # These tensors cross the MegaKernel/SGLang ABI.  They are graph
            # outputs even when no later captured op consumes them, and their
            # eager storage must stay alive for SGLang's tree construction.
            if not capture.output_rows_bound(draft_token_ids_tensor):
                capture.retain_output(output.token_ids)
            capture.retain_output(output.final_hidden_states)
            if not getattr(self.proposer, "positions_are_metadata", False):
                capture.retain_output(output.final_positions)
            # Fused extend keeps metadata alive through the cached output;
            # graph-external raw positions must NOT enter retainedOutputIndices.
            return output

        # An outer MegaCapture is the draft run_once walk. Record into it and
        # let that walk build one Session after the rest of the forward.
        if active is not None and not build:
            return None, fill(active)
        if active is None:
            from sgl_npu_mega.integration.policy import open_native_capture

            with open_native_capture() as capture:
                output = fill(capture)
        else:
            output = fill(active)
            capture = active
        shape = {
            "batch_size": int(token_indices_to_sample.numel()),
            "input_ids": list(input_ids.shape),
            "num_spec_steps": int(num_spec_steps),
        }
        return self._build_recorded(capture, shape=shape), output

    def _capture_graph_unit(
        self,
        *,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        next_batch_infos: Sequence[ForwardBatchInfo] | None,
        return_step_logits: bool,
        bind_direct: bool,
        tune_serving_capture: bool,
        defer_build: bool,
        draft_output_buffer: torch.Tensor | None,
        debug_key: str = "serving",
    ) -> tuple[GraphUnit | None, Glm52MTPDraftOutput, _MTPGraphStaging]:
        batch_size = token_indices_to_sample.numel()
        # This buffer is fed to the embedding gather as token ids during
        # capture. torch.empty leaves whatever the allocator had there, and
        # a stale value turns into an out-of-range index in the gather
        # kernel (device trap, e.g. "Index 1053605760 out of range").
        draft_token_ids_tensor = draft_output_buffer
        if draft_token_ids_tensor is None:
            draft_token_ids_tensor = torch.zeros(
                (
                    num_spec_steps
                    + int(getattr(self.proposer, "include_seed_in_output", False)),
                    batch_size,
                ),
                dtype=torch.int,
                device=input_ids.device,
            )
        later_sample_indices = None
        if num_spec_steps > 1:
            later_sample_indices = torch.arange(
                batch_size,
                dtype=torch.int64,
                device=input_ids.device,
            )
        staging = _MTPGraphStaging(
            first_batch_info=first_batch_info,
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=target_hidden_states,
            token_indices_to_sample=token_indices_to_sample,
            num_spec_steps=num_spec_steps,
            next_batch_infos=next_batch_infos,
            bind_direct=bind_direct,
        )
        if os.environ.get("MK_MTP_DEBUG", "").strip().lower() in (
            "1", "true", "yes", "on",
        ):
            print(
                "[MTP-DEBUG] build synthesized first: "
                + _debug_fbi_shape_fingerprint(
                    "first", staging.first_info()
                )
                + " NEXT["
                + ";".join(
                    _debug_fbi_shape_fingerprint(
                        f"n{i}", nxt
                    )
                    for i, nxt in enumerate(staging.next_infos() or ())
                )
                + "] key=" + str(debug_key),
                flush=True,
            )
        # Guard the capture against values that would fault inside the
        # kernels at replay: token ids outside the embedding table, block
        # ids outside the KV pool, or a KV length beyond the pool capacity.
        _cap_fbi = staging.first_info()
        _cap_ids = staging.input_ids
        if not getattr(_cap_ids, "is_meta", False):
            _vocab = int(
                getattr(self.proposer.token_embedder, "global_vocab_size", 0) or 0
            )
            if _vocab > 0:
                for _name, _t in (("input_ids", _cap_ids),
                                  ("draft_token_ids", draft_token_ids_tensor)):
                    if _t is None or _t.numel() == 0:
                        continue
                    _lo, _hi = int(_t.min()), int(_t.max())
                    if _lo < 0 or _hi >= _vocab:
                        raise RuntimeError(
                            f"MTP capture: {_name} range [{_lo}, {_hi}] is "
                            f"outside [0, {_vocab}); replay would index the "
                            f"embedding gather out of bounds"
                        )
            if _cap_fbi.block_tables is not None and _cap_fbi.block_tables.numel():
                _blk = int(_cap_fbi.block_tables.max())
                if _blk >= int(_cap_fbi.num_blocks):
                    raise RuntimeError(
                        f"MTP capture: block id {_blk} >= num_blocks "
                        f"{int(_cap_fbi.num_blocks)}"
                    )
            _kv = int(_cap_fbi.kv_seq_len.max())
            if _kv > int(_cap_fbi.num_blocks) * 128:
                raise RuntimeError(
                    f"MTP capture: kv_seq_len {_kv} exceeds capacity "
                    f"{int(_cap_fbi.num_blocks) * 128}"
                )
        graph, output = self._capture(
            staging.first_info(),
            staging.input_ids,
            staging.positions,
            staging.target_hidden_states,
            staging.token_indices_to_sample,
            num_spec_steps,
            staging.next_infos(),
            draft_token_ids_tensor,
            later_sample_indices,
            return_step_logits,
            build=not defer_build,
        )
        if graph is None:
            self._pending_draft = (
                staging,
                output,
                draft_token_ids_tensor,
                later_sample_indices,
            )
            return None, output, staging

        def _update(**kwargs):
            return staging.sync_inputs(**kwargs)

        replay = (
            getattr(graph, "run_with_static_tuning", graph._run_with_static_tuning)
            if tune_serving_capture else graph.run
        )
        unit = GraphUnit(
            replay=replay,
            outputs=output,
            update=_update,
            runtime=graph,
        )
        unit.staging = staging
        # Keep the capture-time buffers alive for as long as the unit is cached.
        unit.bound_inputs = (draft_token_ids_tensor, later_sample_indices)
        return unit, output, staging

    def record_suffix(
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
        bind_serving_inputs: bool = False,
        tune_serving_capture: bool = False,
        draft_output_buffer: torch.Tensor | None = None,
    ) -> GraphUnit:
        """Capture one suffix GraphUnit for SGLang serving without ModelCache hashing."""
        self._last_call_was_miss = True
        unit, _output, _staging = self._capture_graph_unit(
            first_batch_info=first_batch_info,
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=target_hidden_states,
            token_indices_to_sample=token_indices_to_sample,
            num_spec_steps=num_spec_steps,
            next_batch_infos=next_batch_infos,
            return_step_logits=return_step_logits,
            bind_direct=bind_serving_inputs,
            tune_serving_capture=tune_serving_capture,
            defer_build=False,
            draft_output_buffer=draft_output_buffer,
            debug_key="serving",
        )
        return unit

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
        warm_run: bool = True,
        capture_only: bool = False,
        bind_serving_inputs: bool = False,
        tune_serving_capture: bool = False,
        draft_output_buffer: torch.Tensor | None = None,
    ) -> Glm52MTPDraftOutput | GraphUnit:
        """Record the suffix graph on a miss, then replay it and return the draft output."""
        if capture_only:
            return self.record_suffix(
                first_batch_info=first_batch_info,
                input_ids=input_ids,
                positions=positions,
                target_hidden_states=target_hidden_states,
                token_indices_to_sample=token_indices_to_sample,
                num_spec_steps=num_spec_steps,
                next_batch_infos=next_batch_infos,
                return_step_logits=return_step_logits,
                bind_serving_inputs=bind_serving_inputs,
                tune_serving_capture=tune_serving_capture,
                draft_output_buffer=draft_output_buffer,
            )
        key = Glm52MTPGraphCacheKey(
            batch_size=token_indices_to_sample.numel(),
            first_num_tokens=input_ids.numel(),
            num_spec_steps=num_spec_steps,
            num_mtp_layers=self.proposer.mtp_model.num_mtp_layers,
            first_batch_info_hash=_hash_fbi(first_batch_info),
            next_batch_infos_hash=_hash_fbi_seq(next_batch_infos),
            return_step_logits=return_step_logits,
        )
        key_hash = key.hash()
        batch_size = token_indices_to_sample.numel()
        if os.environ.get("MK_MTP_DEBUG", "").strip().lower() in (
            "1", "true", "yes", "on",
        ) and (not warm_run or batch_size > 1):
            print(
                f"[MTP-DEBUG] forward key={key_hash} bs={batch_size} "
                f"first_n={key.first_num_tokens} steps={num_spec_steps} "
                f"fbi={key.first_batch_info_hash} "
                f"next={key.next_batch_infos_hash} "
                f"nxt_count={len(next_batch_infos or ())} warm={warm_run}",
                flush=True,
            )

        # Cached graphs bind fixed external tensor addresses.  Every graph is
        # captured against the key's staging buffers (see _MTPGraphStaging); on
        # a hit the caller's fresh per-step tensors are copied into those fixed
        # buffers before replay.  Without this the DAG would keep reading stale
        # data at the originally bound addresses.
        units = self.graph_cache.get_graph(key)
        self._last_call_was_miss = units is None
        if units is None:
            from blade.graph.capture import current_capture

            unit, output, staging = self._capture_graph_unit(
                first_batch_info=first_batch_info,
                input_ids=input_ids,
                positions=positions,
                target_hidden_states=target_hidden_states,
                token_indices_to_sample=token_indices_to_sample,
                num_spec_steps=num_spec_steps,
                next_batch_infos=next_batch_infos,
                return_step_logits=return_step_logits,
                bind_direct=warm_run and key_hash not in self._full_staging_keys,
                tune_serving_capture=False,
                defer_build=current_capture() is not None,
                draft_output_buffer=draft_output_buffer,
                debug_key=str(key_hash),
            )
            if unit is None:
                return output
            graph = unit.runtime
            self.graph_cache.insert_graph(key, [unit])
            torch.npu.synchronize()
            print("[forward]cached graph", flush=True)
        else:
            unit = units[0]
            graph = unit.runtime
            staging = unit.staging
            try:
                unit.update(
                    first_batch_info=first_batch_info,
                    input_ids=input_ids,
                    positions=positions,
                    target_hidden_states=target_hidden_states,
                    token_indices_to_sample=token_indices_to_sample,
                    next_batch_infos=next_batch_infos,
                )
            except _StagingAddressChanged as exc:
                # Caller buffers are not stable for this key; drop the bound
                # graph and rebuild it with full staging (correctness first).
                print(
                    f"[MTP-STAGING][WARN] {exc}; rebuilding with full staging",
                    flush=True,
                )
                self._full_staging_keys.add(key_hash)
                self.clear()
                return self.forward(
                    first_batch_info=first_batch_info,
                    input_ids=input_ids,
                    positions=positions,
                    target_hidden_states=target_hidden_states,
                    token_indices_to_sample=token_indices_to_sample,
                    num_spec_steps=num_spec_steps,
                    next_batch_infos=next_batch_infos,
                    return_step_logits=return_step_logits,
                    warm_run=warm_run,
                )
        if warm_run:
            debug = os.environ.get("MK_MTP_DEBUG", "").strip().lower() in (
                "1", "true", "yes", "on",
            )
            if debug and batch_size > 1:
                print(
                    f"[MTP-DEBUG] about to replay bs={batch_size} "
                    f"key={key_hash}",
                    flush=True,
                )
                print(
                    "[MTP-DEBUG] real first: "
                    + _debug_fbi_shape_fingerprint(
                        "first", first_batch_info
                    )
                    + " NEXT["
                    + ";".join(
                        _debug_fbi_shape_fingerprint(
                            f"n{i}", nxt
                        )
                        for i, nxt in enumerate(next_batch_infos or ())
                    )
                    + "]",
                    flush=True,
                )
                print(
                    "[MTP-DEBUG] staged first: "
                    + _debug_fbi_shape_fingerprint(
                        "first", staging.first_info()
                    )
                    + " NEXT["
                    + ";".join(
                        _debug_fbi_shape_fingerprint(
                            f"n{i}", nxt
                        )
                        for i, nxt in enumerate(staging.next_infos() or ())
                    )
                    + "]",
                    flush=True,
                )
                torch.npu.synchronize()
            graph.run()
            if debug and batch_size > 1:
                torch.npu.synchronize()
                print(
                    f"[MTP-DEBUG] replay bs={batch_size} key={key_hash} "
                    "completed",
                    flush=True,
                )
            # MegaKernel joins its private AICore stream back into the caller's
            # stream with a device-side completion event.  Consumers submitted by
            # SGLang therefore remain ordered without blocking the Python thread.
        return unit.outputs

    def clear(self) -> None:
        """Drop every cached graph. Outputs and staging live on each GraphUnit."""
        self.graph_cache.clear()


__all__ = [
    "Glm52MTPGraphCacheKey",
    "Glm52MTPGraphRunner",
]
