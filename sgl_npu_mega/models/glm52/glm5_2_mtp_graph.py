"""DAG runner for the original GLM-5.2 MTP proposer."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from bladert.graph.compile.graph_unit import GraphUnit
from bladert.graph.compile.scheduling import moe_callback_options

from sgl_npu_mega.models.glm52.model_args import (
    ForwardBatchInfo,
    classify_tensor_field as _classify_tensor_field,
)
from sgl_npu_mega.models.glm52.glm5_2_mtp import (
    Glm52MTPDraftOutput,
    Glm52MTPProposer,
)
from sgl_npu_mega.integration.tensor_bind import (
    FieldBinder,
    copy_into as _copy_into,
    fast_pool_snapshot as _pool_snapshot,
    tensor_meta as _tensor_meta,
    verify_bound_tensor as _verify_bound_tensor,
)
from sgl_npu_mega.integration.env import env_flag
from sgl_npu_mega.integration.graph_registry import (
    dump_dag_nodes_to_file as _dump_dag_nodes_to_file,
    record_graph,
)

def _alloc_staging(src: torch.Tensor) -> torch.Tensor:
    """Allocate a fixed buffer on ``src``'s device and copy ``src`` into it."""
    buf = torch.empty(src.shape, dtype=src.dtype, device=src.device)
    buf.copy_(src)
    return buf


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


class _MTPGraphStaging:
    """Stable graph-bound buffers for one recorded graph.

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


class Glm52MTPGraphRunner(nn.Module):
    """Record ``Glm52MTPProposer`` through DAGCapture and replay the Session.

    Nothing is cached here: the serving paths record one Session per captured
    shape and own its lifetime (``MegaGraphBackend``), and the offline callers
    keep the ``GraphUnit`` they recorded.
    """

    def __init__(
        self,
        proposer: Glm52MTPProposer,
        *,
        device_id: int | None = None,
        num_experts: int = 256,
        skip_steps: int = 2,
    ) -> None:
        super().__init__()
        self.proposer = proposer
        self.device_id = (
            torch.npu.current_device() if device_id is None else device_id
        )
        self.num_experts = num_experts
        self.skip_steps = skip_steps if num_experts else 0
        self._in_sequence_call = False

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
        from bladert.graph.capture import current_capture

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
        draft_output_buffer: torch.Tensor | None,
        debug_key: str = "serving",
    ) -> tuple[GraphUnit, Glm52MTPDraftOutput, _MTPGraphStaging]:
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
        if env_flag("MK_GLM52_MTP_DEBUG"):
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
        self._validate_capture_inputs(
            staging.first_info(), staging.input_ids, draft_token_ids_tensor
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
        )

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
        # Keep the capture-time buffers alive for as long as the unit lives.
        unit.bound_inputs = (draft_token_ids_tensor, later_sample_indices)
        return unit, output, staging

    def _validate_capture_inputs(self, batch_info, input_ids, draft_tokens=None):
        # Guard the capture against values that would fault inside the
        # kernels at replay: token ids outside the embedding table, block
        # ids outside the KV pool, or a KV length beyond the pool capacity.
        if not getattr(input_ids, "is_meta", False):
            _vocab = int(
                getattr(self.proposer.token_embedder, "global_vocab_size", 0) or 0
            )
            if _vocab > 0:
                for _name, _t in (("input_ids", input_ids),
                                  ("draft_token_ids", draft_tokens)):
                    if _t is None or _t.numel() == 0:
                        continue
                    _lo, _hi = int(_t.min()), int(_t.max())
                    if _lo < 0 or _hi >= _vocab:
                        raise RuntimeError(
                            f"MTP capture: {_name} range [{_lo}, {_hi}] is "
                            f"outside [0, {_vocab}); replay would index the "
                            f"embedding gather out of bounds"
                        )
            if batch_info.block_tables is not None and batch_info.block_tables.numel():
                _blk = int(batch_info.block_tables.max())
                if _blk >= int(batch_info.num_blocks):
                    raise RuntimeError(
                        f"MTP capture: block id {_blk} >= num_blocks "
                        f"{int(batch_info.num_blocks)}"
                    )
            _kv = int(batch_info.kv_seq_len.max())
            if _kv > int(batch_info.num_blocks) * 128:
                raise RuntimeError(
                    f"MTP capture: kv_seq_len {_kv} exceeds capacity "
                    f"{int(batch_info.num_blocks) * 128}"
                )

    def record_step(
        self,
        batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
    ) -> GraphUnit:
        """Record one hidden-only step using the bridge's fixed staging buffers."""
        from bladert.graph.capture import current_capture

        self._validate_capture_inputs(batch_info, input_ids)
        staged = _MTPStagedFBI(batch_info, bind_direct=True)
        bound_inputs = (input_ids, positions, previous_hidden_states)
        bound_meta = tuple(map(_tensor_meta, bound_inputs))

        def update(batch_info, input_ids, positions, previous_hidden_states):
            for meta, incoming, name in zip(
                bound_meta,
                (input_ids, positions, previous_hidden_states),
                ("input_ids", "positions", "previous_hidden_states"),
            ):
                _verify_bound_tensor(meta, incoming, name)
            staged.sync_inputs(batch_info)

        # This serving entry runs inside MegaGraphBackend's capture scope.
        capture = current_capture()
        hidden = self.proposer.forward_step_hidden(
            staged.info, input_ids, positions, previous_hidden_states,
            mask_position_zero=False,
        )
        capture.retain_output(hidden)
        graph = self._build_recorded(
            capture,
            shape={
                "batch_size": int(input_ids.numel()),
                "input_ids": list(input_ids.shape),
                "num_spec_steps": 1,
            },
        )
        unit = GraphUnit(replay=graph.run, outputs=hidden, update=update, runtime=graph)
        unit.bound_inputs = bound_inputs
        return unit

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
        """Record one suffix GraphUnit; the caller owns its lifetime."""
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
        capture_only: bool = False,
        bind_serving_inputs: bool = False,
        tune_serving_capture: bool = False,
        draft_output_buffer: torch.Tensor | None = None,
    ) -> Glm52MTPDraftOutput | GraphUnit:
        """Record one suffix graph for these inputs, then replay it once.

        Nothing is retained: a caller that replays the same shape repeatedly
        records once and keeps the returned ``GraphUnit``.
        """
        unit = self.record_suffix(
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
        if capture_only:
            return unit
        unit.replay()
        return unit.outputs


__all__ = [
    "Glm52MTPGraphRunner",
]
