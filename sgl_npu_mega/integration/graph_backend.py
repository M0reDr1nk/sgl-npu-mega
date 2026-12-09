"""Native fallback graphs and BlockRT sessions share one NPU runner lifetime."""

import logging
from copy import copy
from functools import partial
from time import perf_counter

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

from .routing import TargetRoute, agree_target_route, all_admit

logger = logging.getLogger(__name__)


class MegaGraphBackend(NPUCudaGraphBackend):
    """NPU graph backend that keeps the host graph plus MegaKernel sessions per bucket."""

    uses_capture_batch = True

    def __init__(self, runner, npu_binding):
        super().__init__(runner)
        self.npu_binding = npu_binding
        self._sessions = {}
        self._short_verify_sessions = {}
        self._step_sessions = {}
        self._selected_rows = {}
        self._output_copies = {}

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        started = perf_counter()
        memory_before = self._device_module.memory_allocated()
        capture_native = partial(
            super().capture_one, shape_key, forward_fn, capture_inputs, post_warmup_hook
        )
        batch = capture_inputs
        if capture_inputs is None:
            runner = self._decode_runner

            def remember_batch(capture_runner, forward_batch):
                nonlocal batch
                if capture_runner is runner:
                    batch = forward_batch

            def remember_draft_batch(capture_runner, _out, forward_batch, _num_tokens):
                remember_batch(capture_runner, forward_batch)

            if self.npu_binding.role == "target":
                hooks = runner.model_runner.capture_head_hooks
                hook = remember_batch
            else:
                hooks = runner.model_runner.capture_tail_hooks
                hook = remember_draft_batch

            hooks.append(hook)
            try:
                capture_native()
            finally:
                hooks.remove(hook)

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
        # Capture entry and Session publication are collective decisions;
        # subsequent replay uses the scheduler's replicated batch metadata.
        route = agree_target_route(route)
        # Keep the SGLang graph for batches declined by the plugin.
        if capture_inputs is not None:
            capture_native()
        if route:
            self._capture_session(shape_key, batch)
        if route == TargetRoute.SHORT or (
            route
            and self.npu_binding.role == "nextn"
            and self.npu_binding.mode == "decode_loop"
            and self.npu_binding.bridge.short_verify
        ):
            self._capture_session(shape_key, batch, short=True)
        memory_after = self._device_module.memory_allocated()
        allocated_delta = (
            memory_after - memory_before
            if isinstance(memory_before, int) and isinstance(memory_after, int)
            else None
        )
        logger.info(
            "MK capture shape=%s: %.3fs, allocated_delta_bytes=%s, host=%s generic=%s short=%s",
            shape_key, perf_counter() - started, allocated_delta,
            shape_key in self._graphs, shape_key in self._sessions,
            shape_key in self._short_verify_sessions,
        )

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
        stepwise = (
            self.npu_binding.role == "nextn"
            and self.npu_binding.mode != "decode_loop"
        )
        if stepwise and short:
            # The stepwise mode replays one step at a time; it has no short variant.
            return
        role = self._capture_role(batch) + ("_short" if short else "")
        if stepwise:
            role = "draft_decode_step"
        batch = copy(batch)
        batch.req_pool_indices = torch.zeros_like(batch.req_pool_indices)
        batch.positions = torch.arange(
            batch.positions.numel(), device=batch.positions.device
        )
        batch.out_cache_loc = torch.zeros_like(batch.out_cache_loc)
        if self.npu_binding.role == "target":
            runtime = self.npu_binding.runtime
            # Each shape builds its own step. Clear any prior shape's capture
            # inputs before staging outside MegaCapture.
            reset = getattr(runtime, "reset_capture_inputs", None)
            if reset is not None:
                reset()
            elif hasattr(runtime, "_capture_inputs"):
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
            attention_backend = getattr(self._decode_runner, "draft_attn_backend", None)
            attention_backends = getattr(attention_backend, "attn_backends", None)
            unit = None
            if attention_backends:
                attention = attention_backends[0]
                with forward_context(
                    ForwardContext(attn_backend=attention), forward_batch=batch
                ):
                    if stepwise:
                        build = self._step_build(batch, seed)
                    else:
                        build = self._suffix_build(batch, seed, short)
                unit = self._capture_unit(build, role)
        # Commit readiness once, before any rank can expose this Session.
        # A rejected capture on one rank discards it on every rank, including
        # an older cached entry; replay never needs another readiness vote.
        admitted = all_admit(unit is not None)
        if stepwise:
            sessions = self._step_sessions
        else:
            sessions = self._short_verify_sessions if short else self._sessions
        previous = sessions.get(shape_key)
        if previous is None and unit is None:
            return
        self._device_module.synchronize()
        if not admitted:
            if unit is not previous:
                self._close_unit(unit)
            unit = None
        if previous is not None and previous is not unit:
            self._close_unit(previous)
        if unit is None:
            sessions.pop(shape_key, None)
            return
        sessions[shape_key] = unit
        self.npu_binding.hit("capture_" + role)

    def _suffix_build(self, batch, seed, short):
        """Stage the fused suffix and return the builder of its Session."""
        steps = self.npu_binding.steps - 1
        inputs = self._draft_inputs(
            batch,
            torch.zeros_like(seed.topk_index.reshape(-1)),
            torch.zeros_like(seed.hidden_states),
            bind_output=True, short=short,
        )
        for info in (inputs["first_batch_info"], *inputs["next_batch_infos"]):
            info.block_tables.zero_()

        def build_draft():
            return self.npu_binding.runtime.capture_suffix_graph(
                num_spec_steps=steps, **inputs
            )

        return build_draft

    def _step_build(self, batch, seed):
        """Stage one draft step and return the builder of its single-step Session.

        The stepwise mode replays one MK step per host draft step, so the
        Session covers one write slot per request and leaves logits and sampling
        to SGLang.
        """
        size = int(batch.batch_size)
        slots = torch.zeros_like(batch.out_cache_loc[:size]).unsqueeze(0)
        step, _ = self.npu_binding.bridge.suffix(
            batch,
            torch.zeros_like(seed.topk_index.reshape(-1)),
            batch.positions,
            torch.zeros_like(seed.hidden_states),
            slots,
        )
        step.info.block_tables.zero_()
        token_indices_to_sample = self._sample_rows(size, step.ids.device)

        def build_step():
            return self.npu_binding.runtime.capture_step_graph(
                first_batch_info=step.info,
                input_ids=step.ids,
                positions=step.positions,
                target_hidden_states=step.hidden,
                token_indices_to_sample=token_indices_to_sample,
                num_spec_steps=1,
                next_batch_infos=None,
            )

        return build_step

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
        """Record the model build and keep it only if it forms one segment."""
        from blade.graph.capture import UnsupportedNativeCapture
        from sgl_npu_mega.integration.policy import open_native_capture

        # The SGLang graph is already captured and remains usable if an SDK
        # tile contract cannot describe the MK session.
        try:
            with open_native_capture() as capture:
                return self._session_or_none(capture, build(), role)
        except UnsupportedNativeCapture as exc:
            logger.warning("Ascend MK %s uses the original graph: %s", role, exc)
            return None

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
        out = super().replay(shape_key, static_forward_batch, **kwargs)
        return out

    def _replay_target(self, shape_key, batch, unit, *, short):
        verify = batch.forward_mode.is_target_verify()
        with forward_context(get_forward_context(), forward_batch=batch):
            step = self._build_target_step(
                batch, batch.input_ids, batch.positions, short=short
            )
            info, ids, positions = step.info, step.ids, step.positions
            # Admission already selected the graph on all ranks.
            unit.update(info, ids, positions)
            unit.replay()
            logits, hidden = unit.outputs
            role = "target_verify" if verify else "target_decode"
            if short:
                role += "_short"
            self.npu_binding.hit("replay_" + role)
            return LogitsProcessorOutput(
                next_token_logits=self._copy_output((shape_key, "logits"), logits),
                hidden_states=self._copy_output((shape_key, "hidden"), hidden) if verify else None,
            )

    def _copy_output(self, key, tensor, *, dtype=None):
        """Two output generations cover the admitted non-overlap runner lifetime.

        Replay outputs stay isolated from the Session. Each key alternates
        between two buffers: a returned tensor survives the next replay and is
        overwritten by the replay after that.
        """
        dtype = tensor.dtype if dtype is None else dtype
        copies = self._output_copies
        if key not in copies:
            copies[key] = ([torch.empty_like(tensor, dtype=dtype),
                            torch.empty_like(tensor, dtype=dtype)], 0)
        buffers, index = copies[key]
        result = buffers[index]
        if result.shape != tensor.shape or result.dtype != dtype or result.device != tensor.device:
            raise RuntimeError("Captured output contract changed; rebuild the graph")
        result.copy_(tensor)
        copies[key] = (buffers, 1 - index)
        return result

    def _sample_rows(self, size, device):
        """The stable ``[0..size)`` row selection every recorded graph binds."""
        rows = self._selected_rows.get(size)
        if rows is None:
            rows = torch.arange(size, dtype=torch.int64, device=device)
            self._selected_rows[size] = rows
        return rows

    def _draft_inputs(self, batch, ids, hidden, *, bind_output=False, short=False):
        # Only the first N-1 locations are written by the recurrent graph.
        steps = self.npu_binding.steps
        size = batch.batch_size
        slots = per_step_draft_out_cache_loc(batch.out_cache_loc[:steps * size], size, 1, steps)
        first, later = self.npu_binding.bridge.suffix(
            batch, ids, batch.positions, hidden, slots[:-1], **({"short": True} if short else {})
        )
        info, ids, positions, hidden = (
            first.info,
            first.ids,
            first.positions,
            first.hidden,
        )
        inputs = {
            "first_batch_info": info,
            "input_ids": ids,
            "positions": positions,
            "target_hidden_states": hidden,
            "token_indices_to_sample": self._sample_rows(size, ids.device),
            "next_batch_infos": later,
        }
        if bind_output:
            inputs["draft_output_buffer"] = first.draft_tokens
        return inputs

    def get_draft_graph(self, shape_key, *, short=False):
        """Return the recorded draft session for ``shape_key``, preferring the short variant."""
        if short:
            unit = self._short_verify_sessions.get(shape_key)
            if unit is not None:
                return unit
        return self._sessions.get(shape_key)

    def get_draft_step_graph(self, shape_key):
        """Return the recorded single-step draft session for ``shape_key``."""
        return self._step_sessions.get(shape_key)

    def execute_draft_graph(self, unit, batch, shape_key):
        """Replay one draft session with the current seed and return its token ids."""
        # The caller has already agreed to this Session across TP ranks.
        seed = batch.spec_info
        inputs = self._draft_inputs(
            batch, seed.topk_index.reshape(-1), seed.hidden_states,
            short=unit is self._short_verify_sessions.get(shape_key),
        )
        unit.update(**inputs)
        unit.replay()
        self.npu_binding.hit("replay_draft_decode")
        return unit.outputs.token_ids

    def execute_draft_step(self, unit, batch):
        """Replay one recorded draft step and return its recurrent hidden states.

        Runs inside the host's per-step forward context, which already carries
        the draft attention backend and this step's ``ForwardBatch``.
        """
        seed = batch.spec_info
        step, _ = self.npu_binding.bridge.suffix(
            batch,
            batch.input_ids,
            batch.positions,
            seed.hidden_states,
            batch.out_cache_loc.unsqueeze(0),
        )
        unit.update(
            first_batch_info=step.info,
            input_ids=step.ids,
            positions=step.positions,
            target_hidden_states=step.hidden,
            token_indices_to_sample=self._sample_rows(
                int(batch.batch_size), step.ids.device
            ),
            next_batch_infos=None,
        )
        unit.replay()
        self.npu_binding.hit("replay_draft_decode_step")
        return unit.outputs.final_hidden_states[: batch.input_ids.numel()]

    def cleanup(self):
        if self._sessions or self._short_verify_sessions or self._step_sessions:
            self._device_module.synchronize()
            for sessions in (
                self._sessions,
                self._short_verify_sessions,
                self._step_sessions,
            ):
                for unit in sessions.values():
                    self._close_unit(unit)
                sessions.clear()
        self._output_copies.clear()
        super().cleanup()
