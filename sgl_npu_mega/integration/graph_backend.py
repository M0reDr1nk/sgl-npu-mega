"""Native fallback graphs and BlockRT sessions share one NPU runner lifetime."""

import logging
import os
from copy import copy

import torch
from sglang.kernels.plugin_kernels.npu.spec import DraftLoopIO
from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_forward_context,
)

from sgl_npu_mega.integration.binding import TargetRoute

logger = logging.getLogger(__name__)
_NATIVE_FALLBACK = object()


def _strict_update():
    return os.getenv("SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE", "0") == "1"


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

    def __init__(self, runner, binding):
        super().__init__(runner)
        self.binding = binding
        self.units = {}
        self._sessions = {}
        self._short_verify_sessions = {}

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        batch = capture_inputs
        route = TargetRoute.HOST
        if batch is not None:
            if self.binding.role == "target":
                route = self.binding.target_route(
                    batch,
                    getattr(batch, "input_embeds", None),
                    None,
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
        bridge = self.binding.bridge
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
        if self.binding.role == "target":
            runtime = self.binding.runtime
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

            unit = self._capture_target_session(build_target, role)
        else:
            seed = batch.spec_info
            steps = self.binding.steps - 1
            io = DraftLoopIO(
                batch,
                torch.zeros_like(seed.topk_index.reshape(-1)),
                batch.positions,
                torch.zeros_like(seed.hidden_states),
                batch.out_cache_loc[:steps].reshape(steps, 1),
            )
            attention_backend = getattr(self._decode_runner, "draft_attn_backend", None)
            attention_backends = getattr(attention_backend, "attn_backends", None)
            if not attention_backends:
                return
            attention = attention_backends[0]
            with forward_context(
                ForwardContext(attn_backend=attention), forward_batch=batch
            ):
                inputs = self._draft_inputs(io)
            for info in (inputs["first_batch_info"], *inputs["next_batch_infos"]):
                info.block_tables.zero_()
            def build_draft():
                return self.binding.runtime.capture_suffix_graph(
                    num_spec_steps=steps, **inputs
                )

            unit = self._capture_draft_session(build_draft)
        if unit is None and not short:
            return
        self._device_module.synchronize()
        sessions = self._short_verify_sessions if short else self._sessions
        previous = sessions.get(shape_key)
        if previous is not None and previous is not unit:
            self._close_unit(previous)
        # Keep the key even if this rank rejected the short capture. All ranks
        # then share the same update-error policy for this shape.
        sessions[shape_key] = unit
        if unit is not None:
            self.units[role] = unit
            self.binding.hit("capture_" + role)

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

    def _capture_draft_session(self, build_draft):
        """Build the draft Session for a shape the native capture just took.

        The control flow matches ``_capture_target_session``. The two
        functions stay separate so the warning names this role and the
        build callback stays next to its caller.
        """
        try:
            from blockrt.runtime.registry import MegaCapture
        except ImportError:
            return build_draft()
        # The host forward is not the MK step. Record only the model build,
        # then drop the Session if that record split or was rejected.
        # LowerCopies turns aten.copy_ into a Triton node whose kernel is
        # not a BlockRT JITFunction, so the serving capture does not use it.
        # ``capture_one`` already walked ``forward_fn`` three times (two
        # warmups and the recorded pass); a fourth eager walk only churns
        # the allocator and the KV slots between two graph captures.
        with MegaCapture("DAGGraph") as capture:
            return self._session_or_none(capture, build_draft(), "draft")

    def _capture_target_session(self, build_target, role):
        """Build this shape's target Session. A split walk keeps no Session.

        Same control flow as ``_capture_draft_session``, with this role's
        warning and build callback.
        """
        try:
            from blockrt.runtime.registry import MegaCapture
        except ImportError:
            return build_target()
        # The host forward is not the MK step. Record only the model build,
        # then drop the Session if that record split or was rejected.
        # LowerCopies turns aten.copy_ into a Triton node whose kernel is
        # not a BlockRT JITFunction, so the serving capture does not use it.
        # ``capture_one`` already walked ``forward_fn`` three times (two
        # warmups and the recorded pass); a fourth eager walk only churns
        # the allocator and the KV slots between two graph captures.
        with MegaCapture("DAGGraph") as capture:
            return self._session_or_none(capture, build_target(), role)

    def _capture_role(self, batch):
        if self.binding.role == "target":
            if batch.forward_mode.is_target_verify():
                return "target_verify"
            return "target_decode"
        return "draft_decode"

    def replay(self, shape_key, static_forward_batch, **kwargs):
        # Draft sessions are selected in execute_draft_graph. replay is the
        # per-step NPU graph, or the target Session for this shape_key.
        if self.binding.role == "target" and static_forward_batch is not None:
            batch = static_forward_batch
            generic = self._sessions.get(shape_key)
            short = self._short_verify_sessions.get(shape_key)
            route = self.binding.target_route(
                batch,
                getattr(batch, "input_embeds", None),
                kwargs.get("pp_proxy_tensors"),
                generic_ready=generic is not None,
                short_ready=short is not None,
            )
            if route:
                use_short = route == TargetRoute.SHORT
                unit = short if use_short else generic
                result = self._replay_target(shape_key, batch, unit, short=use_short)
                if result is not _NATIVE_FALLBACK:
                    return result
        _dbg_sync("before_native_replay", role=self.binding.role, shape=shape_key)
        out = super().replay(shape_key, static_forward_batch, **kwargs)
        _dbg_sync("after_native_replay", role=self.binding.role, shape=shape_key)
        return out

    def _bind_update(self, unit, shape_key, args, kwargs, *, strict=False):
        try:
            unit.update(*args, **kwargs)
        except RuntimeError as exc:
            if strict or _strict_update():
                raise
            logger.warning(
                "Ascend MK update failed for %s (%s); replaying the native graph",
                shape_key,
                exc,
            )
            return False
        return True

    def _replay_target(self, shape_key, batch, unit, *, short):
        verify = batch.forward_mode.is_target_verify()
        with forward_context(get_forward_context(), forward_batch=batch):
            step = self._build_target_step(
                batch, batch.input_ids, batch.positions, short=short
            )
            info, ids, positions = step.info, step.ids, step.positions
            _dbg_sync("before_target_update", verify=verify, shape=shape_key)
            if not self._bind_update(
                unit,
                shape_key,
                (info, ids, positions),
                {},
                strict=shape_key in self._short_verify_sessions,
            ):
                return _NATIVE_FALLBACK
            _dbg_sync("before_target_replay", verify=verify, shape=shape_key)
            unit.replay()
            _dbg_sync("after_target_replay", verify=verify, shape=shape_key)
            logits, hidden = unit.outputs
            role = "target_verify" if verify else "target_decode"
            if short:
                role += "_short"
            self.binding.hit("replay_" + role)
            return LogitsProcessorOutput(
                next_token_logits=logits.clone(),
                hidden_states=hidden.clone() if verify else None,
            )

    def _draft_inputs(self, io):
        first, later = self.binding.bridge.suffix(
            io.forward_batch,
            io.input_ids,
            io.positions,
            io.previous_hidden_states,
            io.per_step_out_cache_loc,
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

    def has_draft_graph(self):
        return "draft_decode" in self.units

    def has_draft_graph_key(self, shape_key):
        return shape_key in self._sessions

    def prepare_draft_graph(self, io, shape_key):
        # The TP gate already checked this shape on each rank. A binding
        # mismatch is a configuration error and must stop the serving round.
        unit = self._sessions[shape_key]
        unit.update(**self._draft_inputs(io))
        return unit

    def replay_draft_graph(self, unit, shape_key):
        _dbg_sync("before_draft_replay", shape=shape_key)
        unit.replay()
        _dbg_sync("after_draft_replay", shape=shape_key)
        self.binding.hit("replay_draft_decode")
        return unit.outputs.token_ids

    def execute_draft_graph(self, io, shape_key=None, *, admitted=True):
        # sglang's eagle runner calls this with its own local eligibility as
        # ``admitted`` (sglang/srt/kernel_plugins/npu/eagle.py). The parameter
        # was dropped from this signature while the caller kept passing it, so
        # every fused-draft run raised TypeError before replaying.
        if not admitted or io is None:
            return None
        unit = None if shape_key is None else self._sessions.get(shape_key)
        if unit is None:
            if shape_key is not None:
                seen = getattr(self, "_missing_draft_shapes", None)
                if seen is None:
                    seen = set()
                    self._missing_draft_shapes = seen
                if shape_key not in seen:
                    seen.add(shape_key)
                    logger.warning(
                        "Ascend MK draft session missing for shape %s; replaying the native graph",
                        shape_key,
                    )
            return None
        inputs = self._draft_inputs(io)
        _dbg_sync("before_draft_update", shape=shape_key)
        if not self._bind_update(unit, shape_key, (), inputs):
            return None
        return self.replay_draft_graph(unit, shape_key)

    def cleanup(self):
        if self.units or self._sessions or self._short_verify_sessions:
            self._device_module.synchronize()
            for sessions in (self._sessions, self._short_verify_sessions):
                for unit in sessions.values():
                    self._close_unit(unit)
                sessions.clear()
            self.units.clear()
        super().cleanup()
