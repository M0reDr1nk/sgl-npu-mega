"""Native fallback graphs and BlockRT sessions share one NPU runner lifetime."""

import logging
import os
from contextlib import contextmanager, nullcontext
from functools import partial
from time import perf_counter

import torch
from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_forward_context,
)

from .routing import TargetRoute, agree_target_route, all_admit

logger = logging.getLogger(__name__)



def _stage_prewarm_enabled() -> bool:
    import os

    return os.environ.get("SGLANG_NPU_MK_STAGE_PREWARM", "1").strip().lower() not in (
        "0", "off", "false", "no",
    )


def _session_warmup_enabled() -> bool:
    import os

    return os.environ.get("SGLANG_NPU_MK_SESSION_WARMUP", "1").strip().lower() not in (
        "0", "off", "false", "no",
    )


def _session_warmup_count() -> int:
    import os

    try:
        return max(0, int(os.environ.get("SGLANG_NPU_MK_SESSION_WARMUP_COUNT", "1")))
    except ValueError:
        return 1


class MegaGraphBackend(NPUCudaGraphBackend):
    """Own native fallback and MK Sessions; the model bridge owns their graph ABI.

    The bridge prepares capture inputs before recording and stages live inputs
    only when replaying a Session selected by the dispatcher.
    """

    uses_capture_batch = True

    def __init__(self, runner, npu_binding):
        super().__init__(runner)
        self.npu_binding = npu_binding
        self._sessions = {}
        self._short_verify_sessions = {}
        self._step_sessions = {}
        self._output_copies = {}
        main = int(os.getenv("SGLANG_ASCEND_MK_WORKSPACE_MAIN_MIB", "0"))
        draft = int(os.getenv("SGLANG_ASCEND_MK_WORKSPACE_DRAFT_MIB", "0"))
        if min(main, draft) < 0:
            raise ValueError("MK workspace arena capacity must be non-negative")
        self._share_workspace_roles = os.getenv("SGLANG_ASCEND_MK_SHARE_WORKSPACE_ROLES") == "1"
        capacity = max(main, draft) if self._share_workspace_roles else (
            main if npu_binding.role == "target" else draft
        )
        self._workspace_arena_capacity = capacity << 20
        self._workspace_arena = None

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
                mode = self._execution_mode(batch)
                bridge = self.npu_binding.bridge
                steps = self.npu_binding.steps
                if bridge.supports_batch_layout(
                    batch, mode, steps=steps, capture=True
                ):
                    route = TargetRoute.GENERIC
                    if mode != "draft_decode_step" and bridge.can_use_short_context(
                        batch, mode, steps=steps, capture=True
                    ):
                        route = TargetRoute.SHORT
        # Capture entry and Session publication are collective decisions;
        # subsequent replay uses the scheduler's replicated batch metadata.
        route = agree_target_route(route)
        # Keep the SGLang graph for batches declined by the plugin.
        if capture_inputs is not None:
            capture_native()
        if route:
            self._capture_session(shape_key, batch)
        if route == TargetRoute.SHORT:
            self._capture_session(shape_key, batch, short=True)
        if route:
            self._prewarm_serving_staging(batch, short=route == TargetRoute.SHORT)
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

    @contextmanager
    def _borrow_capture_kv(self, batch_size, tokens_per_request):
        """Borrow whole KV pages per request until capture and tuning finish."""
        allocator = self._decode_runner.model_runner.token_to_kv_pool_allocator
        page_size = allocator.page_size
        slots_per_request = (
            (tokens_per_request + page_size - 1) // page_size * page_size
        )
        slots = allocator.alloc(batch_size * slots_per_request)
        try:
            if not all_admit(slots is not None):
                yield None
                return
            yield slots.reshape(batch_size, slots_per_request)
        finally:
            if slots is not None:
                self._device_module.synchronize()
                allocator.free(slots)

    def _capture_session(self, shape_key, batch, *, short=False):
        """Record and calibrate a Session before publishing it for replay."""
        mode = self._execution_mode(batch)
        role = mode + ("_short" if short else "")
        variant = TargetRoute.SHORT if short else TargetRoute.GENERIC
        unit = None
        with self.npu_binding.bridge.prepare_capture_batch(
            batch, steps=self.npu_binding.steps, borrow_kv=self._borrow_capture_kv
        ) as prepared:
            if prepared is not None:
                build = self._session_builder(prepared, mode=mode, variant=variant)
                if build is not None:
                    unit = self._capture_unit(build, role)
                # Every rank must reach calibration for the same Session.
                if all_admit(unit is not None):
                    try:
                        if getattr(unit.runtime, '_static_scheduling', True):
                            unit.runtime.warmup_static()
                    except Exception:
                        self._device_module.synchronize()
                        self._close_unit(unit)
                        raise
                    self.npu_binding.hit("warmup_" + role)
                    self._warm_session(unit, prepared, mode=mode, variant=variant,
                                       shape_key=shape_key)
                elif unit is not None:
                    self._device_module.synchronize()
                    self._close_unit(unit)
                    unit = None
            else:
                logger.warning(
                    "Ascend MK %s has no scratch KV for shape=%s", role, shape_key
                )
        if mode == "draft_decode_step":
            sessions = self._step_sessions
        else:
            sessions = self._short_verify_sessions if short else self._sessions
        previous = sessions.get(shape_key)
        if previous is not None and previous is not unit:
            self._device_module.synchronize()
            self._close_unit(previous)
        if unit is None:
            sessions.pop(shape_key, None)
            return
        sessions[shape_key] = unit
        self.npu_binding.hit("capture_" + role)


    def _prewarm_serving_staging(self, batch, *, short):
        """Compile the staging kernel for the serving variant of one captured shape."""
        if not _stage_prewarm_enabled():
            return
        bridge = self.npu_binding.bridge
        prewarm = getattr(type(bridge), "prewarm_serving_staging", None)
        if prewarm is None:
            return
        try:
            mode = self._execution_mode(batch)
            variants = [TargetRoute.GENERIC] + ([TargetRoute.SHORT] if short else [])
            steps = self.npu_binding.steps
            if self.npu_binding.role != "nextn":
                for variant in variants:
                    prewarm(bridge, batch, mode=mode, variant=variant, steps=steps)
                return
            # The draft staging resolves the KV pool through the forward context, so it
            # must run inside the same draft attention context the session builder uses.
            attention_backend = getattr(self._decode_runner, "draft_attn_backend", None)
            attention_backends = getattr(attention_backend, "attn_backends", None)
            if not attention_backends:
                return
            with forward_context(
                ForwardContext(attn_backend=attention_backends[0]), forward_batch=batch
            ):
                for variant in variants:
                    prewarm(bridge, batch, mode=mode, variant=variant, steps=steps)
        except Exception:
            logger.warning("Ascend MK staging prewarm failed", exc_info=True)


    def _warm_session(self, unit, batch, *, mode, variant, shape_key):
        """Replay a freshly captured Session once while its scratch KV is still borrowed.

        The first replay of a Session costs 1-4.5 s (first launch on the serving
        path); warmup_static()'s own launches do not cover it, so the first
        measured wave used to pay it per batch shape. Replaying here, with the
        prepared capture batch and the scratch request table still active, moves
        that cost ahead of "server ready". It must not run after capture: the
        borrowed KV is released when the capture context exits.
        """
        if not _session_warmup_enabled():
            return
        count = _session_warmup_count()
        if count <= 0:
            return
        bridge = self.npu_binding.bridge

        def draft_context():
            """The draft replay resolves the KV pool through the forward context, so it
            must run inside the same draft attention context the session builder uses."""
            if self.npu_binding.role != "nextn":
                return nullcontext()
            attention_backend = getattr(self._decode_runner, "draft_attn_backend", None)
            attention_backends = getattr(attention_backend, "attn_backends", None)
            if not attention_backends:
                return nullcontext()
            return forward_context(
                ForwardContext(attn_backend=attention_backends[0]), forward_batch=batch
            )

        for _ in range(count):
            try:
                with draft_context():
                    bridge.replay(
                        unit, batch, mode=mode, variant=variant,
                        steps=self.npu_binding.steps, shape_key=shape_key,
                        copy_output=lambda key, tensor, dtype=None: tensor,
                    )
                self._device_module.synchronize()
            except Exception:
                logger.warning(
                    "Ascend MK session warmup failed (mode=%s variant=%s)",
                    mode, variant, exc_info=True,
                )
                return

    def _session_builder(self, batch, *, mode, variant):
        binding = self.npu_binding
        prepare = partial(
            binding.bridge.prepare_capture,
            binding.runtime,
            batch,
            mode=mode,
            variant=variant,
            steps=binding.steps,
        )
        if binding.role == "target":
            return prepare()

        attention_backend = getattr(self._decode_runner, "draft_attn_backend", None)
        attention_backends = getattr(attention_backend, "attn_backends", None)
        if not attention_backends:
            return None
        with forward_context(
            ForwardContext(attn_backend=attention_backends[0]), forward_batch=batch
        ):
            return prepare()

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
            capture_context = open_native_capture()
            with self._workspace_scope(), capture_context as capture:
                return self._session_or_none(capture, build(), role)
        except UnsupportedNativeCapture as exc:
            logger.warning("Ascend MK %s uses the original graph: %s", role, exc)
            return None

    def _workspace_scope(self):
        if not self._workspace_arena_capacity:
            return nullcontext()
        from blade.graph.compile.workspace_arena import (
            WorkspaceArena,
            using_workspace_arena,
            worker_workspace_arena,
        )

        if self._workspace_arena is None:
            factory = worker_workspace_arena if self._share_workspace_roles else WorkspaceArena
            self._workspace_arena = factory(self._device_id, self._workspace_arena_capacity)
            logger.info(
                "MK workspace arena roles role=%s instance=%d capacity_bytes=%d",
                self.npu_binding.role, self._workspace_arena.ordinal, self._workspace_arena_capacity,
            )
        return using_workspace_arena(self._workspace_arena)

    def _execution_mode(self, batch):
        if self.npu_binding.role == "target":
            if batch.forward_mode.is_target_verify():
                return "target_verify"
            return "target_decode"
        return "draft_decode" if self.npu_binding.mode == "decode_loop" else "draft_decode_step"

    def replay(self, shape_key, static_forward_batch, **kwargs):
        if self.npu_binding.role == "target" and static_forward_batch is not None:
            batch = static_forward_batch
            # SGLang can pad to the capture bucket. MK stages the live batch.
            exact_bs = batch.batch_size == self._decode_runner.bs
            generic = self._sessions.get(shape_key) if exact_bs else None
            short = self._short_verify_sessions.get(shape_key) if exact_bs else None
            route = self.npu_binding.target_route(
                batch,
                generic_ready=generic is not None,
                short_ready=short is not None,
            )
            if route:
                unit = short if route == TargetRoute.SHORT else generic
                return self._replay_target(shape_key, batch, unit, variant=route)
        elif self.npu_binding.role == "nextn" and static_forward_batch is not None:
            batch = static_forward_batch
            runner = self._decode_runner
            selection = vars(batch).pop("_npu_mk_draft_graph", None)
            if (
                selection is not None
                and selection[0] is self
                and selection[1] == shape_key
                and runner.raw_bs == shape_key.size
            ):
                return self._replay_fused_draft(shape_key, batch, selection[2])
        return super().replay(shape_key, static_forward_batch, **kwargs)

    def _replay_fused_draft(self, shape_key, batch, unit):
        runner = self._decode_runner
        attention = runner.draft_attn_backend.attn_backends[0]
        variant = (
            TargetRoute.SHORT
            if unit is self._short_verify_sessions.get(shape_key)
            else TargetRoute.GENERIC
        )
        with forward_context(
            ForwardContext(attn_backend=attention), forward_batch=batch
        ):
            tokens = self._replay_session(
                unit, batch, mode="draft_decode", variant=variant, shape_key=shape_key
            )
        size = batch.batch_size
        worker = runner.eagle_worker
        return (
            worker._topk1_parents_prealloc[:size],
            worker._topk1_score_indices_prealloc[:size],
            tokens,
            None,
        )

    def _replay_target(self, shape_key, batch, unit, *, variant):
        with forward_context(get_forward_context(), forward_batch=batch):
            return self._replay_session(
                unit,
                batch,
                mode=self._execution_mode(batch),
                variant=variant,
                shape_key=shape_key,
            )

    def _replay_session(
        self, unit, batch, *, mode, variant=TargetRoute.GENERIC, shape_key=None
    ):
        binding = self.npu_binding
        result = binding.bridge.replay(
            unit,
            batch,
            mode=mode,
            variant=variant,
            steps=binding.steps,
            shape_key=shape_key,
            copy_output=self._copy_output,
        )
        role = mode
        if mode == "target_verify" and variant == TargetRoute.SHORT:
            role += "_short"
        binding.hit("replay_" + role)
        return result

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

    def execute_draft_step(self, unit, batch):
        """Replay one recorded draft step and return its recurrent hidden states.

        Runs inside the host's per-step forward context, which already carries
        the draft attention backend and this step's ``ForwardBatch``.
        """
        return self._replay_session(unit, batch, mode="draft_decode_step")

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
        self._workspace_arena = None
        self._output_copies.clear()
        super().cleanup()
