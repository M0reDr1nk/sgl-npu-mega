"""Native fallback graphs and BlockRT sessions share one NPU runner lifetime."""

import logging
import os
from copy import copy

import torch
from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_forward_context,
)
from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc

from sgl_npu_mega.integration.binding import TargetRoute

logger = logging.getLogger(__name__)


def _dbg_sync(stage, **fields):
    # Opt-in: every checkpoint is a full device synchronize, so serving must
    # not pay for it. Set SGLANG_NPU_MK_SYNC_DEBUG=1 to isolate an async fault.
    if os.getenv("SGLANG_NPU_MK_SYNC_DEBUG", "0") != "1":
        return
    rank = (
        torch.distributed.get_rank()
        if torch.distributed.is_available() and torch.distributed.is_initialized()
        else -1
    )
    extra = " ".join(f"{k}={v}" for k, v in fields.items())
    print(f"[SYNC-DBG] rank={rank} enter={stage} {extra}", flush=True)
    torch.npu.synchronize()
    print(f"[SYNC-DBG] rank={rank} done={stage} {extra}", flush=True)


class MegaGraphBackend(NPUCudaGraphBackend):
    uses_capture_batch = True

    def __init__(self, runner, npu_binding):
        super().__init__(runner)
        self.npu_binding = npu_binding
        self._sessions = {}
        self._short_verify_sessions = {}

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        batch = capture_inputs
        route = TargetRoute.HOST
        if batch is not None:
            if self.npu_binding.role == "target":
                route = self.npu_binding.target_route(
                    batch,
                    generic_ready=True,
                    short_ready=True,
                    capture=True,
                )
            else:
                from sgl_npu_mega.integration.draft import forward_ready

                if forward_ready(batch):
                    route = TargetRoute.GENERIC
        # Keep the SGLang graph for batches declined by the plugin.
        super().capture_one(
            shape_key,
            forward_fn,
            capture_inputs,
            post_warmup_hook,
        )
        if route:
            self._capture_session(shape_key, batch)
        if route == TargetRoute.SHORT:
            self._capture_session(shape_key, batch, short=True)

    def _build_target_step(self, batch, ids, positions, *, short):
        bridge = self.npu_binding.bridge
        if short:
            return bridge.build_target_verify(batch, ids, positions, short=True)
        if batch.forward_mode.is_target_verify():
            return bridge.build_target_verify(batch, ids, positions)
        return bridge.build(batch, ids, positions)

    def _capture_session(self, shape_key, batch, *, short=False):
        """Record one session for this shape.

        The copied batch gets new request-slot tensors. ``block_tables``
        zeroed below belongs to the handoff's own staging buffer.
        """
        role = "target_verify_short" if short else self._capture_role(batch)
        batch = copy(batch)
        batch.req_pool_indices = torch.zeros_like(batch.req_pool_indices)
        batch.positions = torch.arange(
            batch.positions.numel(), device=batch.positions.device
        )
        batch.out_cache_loc = torch.zeros_like(batch.out_cache_loc)
        if self.npu_binding.role == "target":
            runtime = self.npu_binding.runtime
            # Each shape builds its own step. A previous capture's
            # _capture_inputs must not become this shape's metadata.
            # Staging copies stay outside MegaCapture. Inside the capture
            # they become Triton copy nodes and also make record() skip
            # the model because the node list is already non-empty.
            if hasattr(runtime, "_capture_inputs"):
                runtime._capture_inputs = None
            step = self._build_target_step(
                batch, torch.zeros_like(batch.input_ids), batch.positions, short=short
            )
            info, ids, positions = step.info, step.ids, step.positions
            info.block_tables.zero_()

            def build_target():
                return runtime.capture_target_graph(
                    info, ids, positions, None
                )[0]

            unit = self._capture_unit(build_target, role)
        else:
            seed = batch.spec_info
            steps = self.npu_binding.steps - 1
            attention_backend = getattr(self._decode_runner, "draft_attn_backend", None)
            attention_backends = getattr(attention_backend, "attn_backends", None)
            if not attention_backends:
                return
            attention = attention_backends[0]
            with forward_context(
                ForwardContext(attn_backend=attention), forward_batch=batch
            ):
                inputs = self._draft_inputs(
                    batch,
                    torch.zeros_like(seed.topk_index.reshape(-1)),
                    torch.zeros_like(seed.hidden_states),
                )
            for info in (inputs["first_batch_info"], *inputs["next_batch_infos"]):
                info.block_tables.zero_()

            def build_draft():
                return self.npu_binding.runtime.capture_suffix_graph(
                    num_spec_steps=steps, **inputs
                )

            unit = self._capture_unit(build_draft, role)
        sessions = self._short_verify_sessions if short else self._sessions
        previous = sessions.get(shape_key)
        if previous is None and unit is None:
            return
        self._device_module.synchronize()
        if previous is not None and previous is not unit:
            self._close_unit(previous)
        if unit is None:
            sessions.pop(shape_key, None)
            return
        sessions[shape_key] = unit
        self.npu_binding.hit("capture_" + role)

    @staticmethod
    def _close_unit(unit):
        if unit is None:
            return
        runtimes = getattr(unit, "segment_runtimes", None)
        if not isinstance(runtimes, (list, tuple)):
            runtimes = [getattr(unit, "runtime", None)]
        seen = set()
        for runtime in runtimes:
            if runtime is None or id(runtime) in seen:
                continue
            seen.add(id(runtime))
            close = getattr(runtime, "close", None)
            if close is not None:
                close()

    def _session_or_none(self, capture, unit, role):
        """Keep the unit only after the model record stays one segment."""
        if unit is not None and not capture.rejected and len(capture.segments()) <= 1:
            return unit
        self._close_unit(unit)
        logger.warning(
            "Ascend MK %s capture discarded the session: rejected=%s segments=%s",
            role,
            capture.rejected,
            len(capture.segments()),
        )
        return None

    def _capture_unit(self, build, role):
        """Record the model step separately from the native graph."""
        try:
            from blade.graph.capture.registry import CaptureMode, MegaCapture
        except ImportError:
            return build()
        # Drop the Session if the record split or was rejected.
        # LowerCopies turns aten.copy_ into a Triton node whose kernel is
        # not a Blade JITFunction, so the serving capture does not use it.
        with MegaCapture(CaptureMode.DAG) as capture:
            return self._session_or_none(capture, build(), role)

    def _capture_role(self, batch):
        if self.npu_binding.role == "target":
            if batch.forward_mode.is_target_verify():
                return "target_verify"
            return "target_decode"
        return "draft_decode"

    def replay(self, shape_key, static_forward_batch, **kwargs):
        # Draft sessions are selected in execute_draft_graph. replay is the
        # per-step NPU graph, or the target Session for this shape_key.
        if self.npu_binding.role == "target" and static_forward_batch is not None:
            batch = static_forward_batch
            generic = self._sessions.get(shape_key)
            short = self._short_verify_sessions.get(shape_key)
            route = self.npu_binding.target_route(
                batch,
                generic_ready=generic is not None,
                short_ready=short is not None,
            )
            if route:
                use_short = route == TargetRoute.SHORT
                unit = short if use_short else generic
                return self._replay_target(shape_key, batch, unit, short=use_short)
        _dbg_sync("before_native_replay", role=self.npu_binding.role, shape=shape_key)
        out = super().replay(shape_key, static_forward_batch, **kwargs)
        _dbg_sync("after_native_replay", role=self.npu_binding.role, shape=shape_key)
        return out

    def _replay_target(self, shape_key, batch, unit, *, short):
        verify = batch.forward_mode.is_target_verify()
        with forward_context(get_forward_context(), forward_batch=batch):
            step = self._build_target_step(
                batch, batch.input_ids, batch.positions, short=short
            )
            info, ids, positions = step.info, step.ids, step.positions
            _dbg_sync("before_target_update", verify=verify, shape=shape_key)
            # Admission already selected the graph on all ranks.
            unit.update(info, ids, positions)
            _dbg_sync("before_target_replay", verify=verify, shape=shape_key)
            unit.replay()
            _dbg_sync("after_target_replay", verify=verify, shape=shape_key)
            logits, hidden = unit.outputs
            role = "target_verify" if verify else "target_decode"
            if short:
                role += "_short"
            self.npu_binding.hit("replay_" + role)
            return LogitsProcessorOutput(
                next_token_logits=logits.clone(),
                hidden_states=hidden.clone() if verify else None,
            )

    def _draft_inputs(self, batch, ids, hidden):
        # Only the first N-1 locations are written by the recurrent graph.
        steps = self.npu_binding.steps
        slots = per_step_draft_out_cache_loc(batch.out_cache_loc[:steps], 1, 1, steps)
        first, later = self.npu_binding.bridge.suffix(
            batch, ids, batch.positions, hidden, slots[:-1]
        )
        info, ids, positions, hidden = (
            first.info,
            first.ids,
            first.positions,
            first.hidden,
        )
        if not hasattr(self, "_selected_row"):
            self._selected_row = torch.zeros(1, dtype=torch.int64, device=ids.device)
        return dict(
            first_batch_info=info,
            input_ids=ids,
            positions=positions,
            target_hidden_states=hidden,
            token_indices_to_sample=self._selected_row,
            next_batch_infos=later,
        )

    def get_draft_graph(self, shape_key):
        return self._sessions.get(shape_key)

    def execute_draft_graph(self, unit, batch, shape_key):
        # The caller has already agreed to this Session across TP ranks.
        seed = batch.spec_info
        inputs = self._draft_inputs(
            batch, seed.topk_index.reshape(-1), seed.hidden_states
        )
        _dbg_sync("before_draft_update", shape=shape_key)
        unit.update(**inputs)
        _dbg_sync("before_draft_replay", shape=shape_key)
        unit.replay()
        _dbg_sync("after_draft_replay", shape=shape_key)
        self.npu_binding.hit("replay_draft_decode")
        return unit.outputs.token_ids

    def cleanup(self):
        if self._sessions or self._short_verify_sessions:
            self._device_module.synchronize()
            for sessions in (self._sessions, self._short_verify_sessions):
                for unit in sessions.values():
                    self._close_unit(unit)
                sessions.clear()
        super().cleanup()
