"""Native fallback graphs and BlockRT sessions share one NPU runner lifetime."""

import logging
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

from .env import env_int, warmup_enabled
from .protocols import GraphStrategy, validate_strategy
from .routing import TargetRoute, agree_target_route, all_admit

logger = logging.getLogger(__name__)


def _session_warmup_count() -> int:
    if not warmup_enabled("SGLANG_NPU_MK_SESSION_WARMUP"):
        return 0
    return max(0, env_int("SGLANG_NPU_MK_SESSION_WARMUP_COUNT", default=1))


def capture_draft_batch(runner, capture_native, batch=None):
    """Read the host Draft batch from the tail hook when it is not supplied."""
    hooks = getattr(getattr(runner, "model_runner", None), "capture_tail_hooks", None)
    if batch is not None or hooks is None:
        capture_native()
        return batch

    def remember(capture_runner, _out, forward_batch, _num_tokens):
        nonlocal batch
        if capture_runner is runner:
            batch = forward_batch

    hooks.append(remember)
    try:
        capture_native()
    finally:
        hooks.remove(remember)
    return batch


class MegaGraphBackend(NPUCudaGraphBackend):
    """Own native fallback and MK Sessions; the model bridge owns their graph ABI.

    The bridge prepares capture inputs before recording and stages live inputs
    only when replaying a Session selected by the dispatcher. Models may also
    supply an in-place graph strategy object (``strategy=...``) that delegates
    capture, readiness, replay, and cleanup while sharing the host lifecycle.
    """

    def __init__(self, runner, npu_binding, *, strategy: GraphStrategy | None = None):
        if strategy is not None:
            validate_strategy(strategy, npu_binding.role)
        super().__init__(runner)
        self.npu_binding = npu_binding
        self._strategy = strategy
        self._sessions = {}
        self._short_sessions = {}
        self._step_sessions = {}
        self._session_seed_topk = {}
        self._output_copies = {}
        self._prepared_target_replay = None

    def capture_native(self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
        """Delegate directly to the host ``NPUCudaGraphBackend.capture_one``."""
        return super().capture_one(shape_key, forward_fn, capture_inputs, post_warmup_hook)

    def can_run_native(self, forward_batch, shape_key):
        """Delegate directly to the host ``NPUCudaGraphBackend.can_run``."""
        return super().can_run(forward_batch, shape_key)

    def replay_native(self, shape_key, static_forward_batch, **kwargs):
        """Delegate directly to the host ``NPUCudaGraphBackend.replay``."""
        return super().replay(shape_key, static_forward_batch, **kwargs)

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        strategy = getattr(self, "_strategy", None)
        if strategy is not None:
            return strategy.capture_one(self, shape_key, forward_fn, capture_inputs, post_warmup_hook)
        started = perf_counter()
        memory_before = self._device_module.memory_allocated()
        capture_native = partial(
            self.capture_native, shape_key, forward_fn, capture_inputs, post_warmup_hook
        )
        batch = capture_inputs
        if capture_inputs is None:
            runner = self._decode_runner

            if self.npu_binding.role == "target":
                def remember_batch(capture_runner, forward_batch):
                    nonlocal batch
                    if capture_runner is runner:
                        batch = forward_batch

                hooks = runner.model_runner.capture_head_hooks
                hooks.append(remember_batch)
                try:
                    capture_native()
                finally:
                    hooks.remove(remember_batch)
            else:
                batch = capture_draft_batch(runner, capture_native)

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
            # The short verification graph needs more scratch space. Build it
            # first so the generic graph can reuse the same arena allocation.
            short_first = route == TargetRoute.SHORT and self.npu_binding.role == "target"
            if short_first:
                self._capture_session(shape_key, batch, short=True)
            try:
                self._capture_session(shape_key, batch)
            except Exception:
                if short_first and shape_key in self._short_sessions:
                    orphan = self._short_sessions.pop(shape_key)
                    self._device_module.synchronize()
                    self._close_unit(orphan)
                raise
            if short_first and shape_key not in self._sessions and shape_key in self._short_sessions:
                orphan = self._short_sessions.pop(shape_key)
                self._device_module.synchronize()
                self._close_unit(orphan)
            if route == TargetRoute.SHORT and not short_first:
                self._capture_session(shape_key, batch, short=True)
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
            shape_key in self._short_sessions,
        )

    @contextmanager
    def _borrow_capture_kv(self, batch_size, tokens_per_request):
        """Borrow whole KV pages per request until capture and tuning finish."""
        slots = request_table = error = None
        try:
            try:
                allocator = self._decode_runner.model_runner.token_to_kv_pool_allocator
                page_size = allocator.page_size
                slots_per_request = (tokens_per_request + page_size - 1) // page_size * page_size
                slots = allocator.alloc(batch_size * slots_per_request)
                if slots is not None:
                    request_table = slots.reshape(batch_size, slots_per_request)
            except Exception as exc:
                error = exc
            if not all_admit(error is None):
                if error is not None:
                    raise error
                raise RuntimeError("MK capture KV allocation failed on a TP rank")
            if not all_admit(slots is not None):
                yield None
                return
            yield request_table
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
        with self.npu_binding.bridge.stage_capture_batch(
            batch, mode=mode, steps=self.npu_binding.steps,
            borrow_kv=self._borrow_capture_kv,
        ) as prepared:
            if prepared is not None:
                record = self._make_session_recorder(prepared, mode=mode, variant=variant)
                if record is not None:
                    unit = self._capture_unit(record, role)
                # Every rank must reach calibration for the same Session.
                if all_admit(unit is not None):
                    try:
                        if getattr(unit.runtime, '_static_scheduling', True):
                            unit.runtime.warmup_static()
                            self.npu_binding.hit("warmup_" + role)
                        if self._warm_session(
                            unit, prepared, mode=mode, variant=variant, shape_key=shape_key
                        ):
                            self.npu_binding.hit("warmup_replay_" + role)
                    except Exception:
                        self._device_module.synchronize()
                        self._close_unit(unit)
                        raise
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
            sessions = self._short_sessions if short else self._sessions
        previous = sessions.get(shape_key)
        if previous is not None and previous is not unit:
            self._device_module.synchronize()
            self._close_unit(previous)
        if unit is None:
            sessions.pop(shape_key, None)
            if mode == "draft_decode" and not short:
                self._seed_topk_flags().pop(shape_key, None)
            return
        sessions[shape_key] = unit
        if mode == "draft_decode" and not short:
            has_seed = getattr(self.npu_binding.bridge, "has_valid_seed_topk", None)
            self._seed_topk_flags()[shape_key] = (
                bool(has_seed(batch)) if has_seed is not None else False
            )
        self.npu_binding.hit("capture_" + role)

    def _draft_attention(self):
        """Resolve the first draft attention backend when one is available."""
        backend = getattr(self._decode_runner, "draft_attn_backend", None)
        layers = getattr(backend, "attn_backends", None)
        return layers[0] if layers else None

    def _prewarm_serving_staging(self, batch, *, short):
        """Compile the staging kernel for the serving variant of one captured shape."""
        if not warmup_enabled("SGLANG_NPU_MK_STAGE_PREWARM"):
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
            attention = self._draft_attention()
            if attention is None:
                return
            with forward_context(
                ForwardContext(attn_backend=attention), forward_batch=batch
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
        count = _session_warmup_count()
        if count == 0:
            logger.debug("Ascend MK session replay warmup disabled (mode=%s)", mode)
            return False
        bridge = self.npu_binding.bridge

        def draft_context():
            """The draft replay resolves the KV pool through the forward context, so it
            must run inside the same draft attention context the session builder uses."""
            if self.npu_binding.role != "nextn":
                return nullcontext()
            attention = self._draft_attention()
            if attention is None:
                return nullcontext()
            return forward_context(
                ForwardContext(attn_backend=attention), forward_batch=batch
            )

        for _ in range(count):
            with draft_context():
                bridge.replay(
                    unit, batch, mode=mode, variant=variant,
                    steps=self.npu_binding.steps, shape_key=shape_key,
                    copy_output=lambda key, tensor, dtype=None: tensor,
                )
            self._device_module.synchronize()
        return True

    def _make_session_recorder(self, batch, *, mode, variant):
        binding = self.npu_binding
        make_recorder = partial(
            binding.bridge.make_capture_recorder,
            binding.runtime,
            batch,
            mode=mode,
            variant=variant,
            steps=binding.steps,
        )
        if binding.role == "target":
            return make_recorder()

        attention = self._draft_attention()
        if attention is None:
            return None
        with forward_context(
            ForwardContext(attn_backend=attention), forward_batch=batch
        ):
            return make_recorder()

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

    def _capture_unit(self, record, role):
        """Record the model build and keep it only if it forms one segment."""
        from bladert.graph.capture import UnsupportedNativeCapture
        from sgl_npu_mega.integration.policy import open_native_capture

        # The SGLang graph is already captured and remains usable if an SDK
        # tile contract cannot describe the MK session.
        try:
            with open_native_capture() as capture:
                return self._session_or_none(capture, record(), role)
        except UnsupportedNativeCapture as exc:
            logger.warning("Ascend MK %s uses the original graph: %s", role, exc)
            return None

    def _execution_mode(self, batch):
        if self.npu_binding.role == "target":
            if batch.forward_mode.is_target_verify():
                return "target_verify"
            return "target_decode"
        if self.npu_binding.draft_mode == "fused":
            return "draft_decode"
        return "draft_decode_step"

    def can_run(self, forward_batch, shape_key):
        strategy = getattr(self, "_strategy", None)
        if strategy is not None:
            return strategy.can_run(self, forward_batch, shape_key)
        return self.can_run_native(forward_batch, shape_key)

    def prepare_replay(self, forward_batch):
        """Skip stock load_batch when this target step will replay an MK session.

        ``DecodeCudaGraphRunner.execute`` calls this before ``load_batch``. Returning
        True means the runner state needed after replay is already filled, and the
        following ``replay`` consumes the cached route so the TP vote runs once.
        """
        self._prepared_target_replay = None
        if not self._target_mk_prepare_supported(forward_batch):
            return super().prepare_replay(forward_batch)
        prepared = self._prepare_target_mk_replay(forward_batch)
        if prepared is None:
            return super().prepare_replay(forward_batch)
        self._prepared_target_replay = prepared
        return True

    def _target_mk_prepare_supported(self, forward_batch) -> bool:
        runner = self._decode_runner
        mode = getattr(forward_batch, "forward_mode", None)
        if (
            self._strategy is not None
            or self.npu_binding.role != "target"
            or runner is None
            or forward_batch is None
            or mode is None
            or not (mode.is_decode() or mode.is_target_verify())
            or bool(getattr(runner, "ragged_verify_mode", False))
            or getattr(forward_batch, "ragged_verify_layout", None) is not None
            or getattr(getattr(runner, "model_runner", None), "hisparse_coordinator", None)
            is not None
        ):
            return False
        pp_size = getattr(getattr(runner, "model_runner", None), "pp_size", 1) or 1
        return pp_size == 1

    def _prepare_target_mk_replay(self, forward_batch):
        runner = self._decode_runner
        raw_bs = getattr(forward_batch, "batch_size", None)
        capture_bs = getattr(runner, "capture_bs", None)
        width = getattr(runner, "captured_req_width", None)
        if (
            not isinstance(raw_bs, int)
            or raw_bs < 1
            or not capture_bs
            or not isinstance(width, int)
            or width < 1
            or not hasattr(runner, "_pad_to_bucket")
            or not hasattr(runner, "_make_graph_key")
        ):
            return None
        try:
            if getattr(runner, "require_mlp_tp_gather", False):
                bs = runner._pad_to_bucket(
                    runner._max_dp_batch_size(forward_batch), capture_bs
                )
            else:
                bs = runner._pad_to_bucket(raw_bs, capture_bs)
            graph_size = runner._capture_graph_size(bs=bs, num_tokens=bs * width)
            attention_variant = runner._resolve_attention_variant(forward_batch, bs)
            variant_label = runner._resolve_lora_variant(forward_batch)
            padded = runner._replay_pads_rows(raw_bs=raw_bs, bs=bs, is_ragged=False)
            shape_key = runner._with_logits_variant(
                runner._make_graph_key(graph_size, variant_label, attention_variant),
                runner._resolve_logits_variant(forward_batch, padded=padded),
            )
        except Exception:
            logger.debug("Target MK prepare_replay declined shape setup", exc_info=True)
            return None

        generic = self._sessions.get(shape_key)
        short = self._short_sessions.get(shape_key)
        route = self.npu_binding.target_route(
            forward_batch,
            generic_ready=generic is not None,
            short_ready=short is not None,
        )
        if not route:
            return None
        unit = short if route == TargetRoute.SHORT else generic
        if unit is None:
            return None

        deepep = getattr(runner, "deepep_adapter", None)
        if deepep is not None and hasattr(deepep, "replay"):
            deepep.replay()
        runner.raw_bs = raw_bs
        runner.raw_num_token = raw_bs * width
        runner.bs = bs
        runner._replay_graph_key = shape_key
        return {
            "batch": forward_batch,
            "shape_key": shape_key,
            "unit": unit,
            "route": route,
            "padded_batch_size": bs if bs != raw_bs else None,
        }

    def replay(self, shape_key, static_forward_batch, **kwargs):
        strategy = getattr(self, "_strategy", None)
        if strategy is not None and self.npu_binding.role == "target":
            return strategy.replay(self, shape_key, static_forward_batch, **kwargs)
        if self.npu_binding.role == "target" and static_forward_batch is not None:
            batch = static_forward_batch
            prepared = getattr(self, "_prepared_target_replay", None)
            self._prepared_target_replay = None
            if (
                prepared is not None
                and prepared["batch"] is batch
                and prepared["shape_key"] == shape_key
            ):
                # pylint: disable=unsubscriptable-object
                return self._replay_target(
                    shape_key,
                    batch,
                    prepared["unit"],
                    variant=prepared["route"],
                    padded_batch_size=prepared["padded_batch_size"],
                )
            runner = self._decode_runner
            padded_bs = getattr(runner, "bs", batch.batch_size)
            key_size = getattr(shape_key, "size", padded_bs)
            ragged = bool(getattr(runner, "ragged_verify_mode", False))
            can_pad = (
                not ragged
                and isinstance(padded_bs, int)
                and key_size == padded_bs
                and 1 <= batch.batch_size <= padded_bs
            )
            generic = self._sessions.get(shape_key) if can_pad else None
            short = self._short_sessions.get(shape_key) if can_pad else None
            route = self.npu_binding.target_route(
                batch,
                generic_ready=generic is not None,
                short_ready=short is not None,
            )
            if route:
                unit = short if route == TargetRoute.SHORT else generic
                return self._replay_target(
                    shape_key,
                    batch,
                    unit,
                    variant=route,
                    padded_batch_size=(
                        padded_bs if padded_bs != batch.batch_size else None
                    ),
                )
        elif self.npu_binding.role == "nextn":
            replay_draft = getattr(strategy, "replay_draft", None)
            if replay_draft is not None:
                return replay_draft(self, shape_key, static_forward_batch, **kwargs)
            batch = static_forward_batch
            if batch is None:
                return self.replay_native(shape_key, static_forward_batch, **kwargs)
            runner = self._decode_runner
            selection = vars(batch).pop("_npu_mk_draft_graph", None)
            if (
                selection is not None
                and selection[0] is self
                and selection[1] == shape_key
                and isinstance(runner.raw_bs, int)
                and 1 <= runner.raw_bs <= shape_key.size
                and batch.batch_size == shape_key.size
            ):
                return self._replay_fused_draft(
                    shape_key,
                    batch,
                    selection[2],
                    raw_batch_size=(
                        runner.raw_bs if runner.raw_bs != shape_key.size else None
                    ),
                    padded_batch_size=(
                        shape_key.size if runner.raw_bs != shape_key.size else None
                    ),
                )
        return self.replay_native(shape_key, static_forward_batch, **kwargs)

    def replay_fused_draft_tokens(
        self,
        shape_key,
        batch,
        unit,
        *,
        raw_batch_size=None,
        padded_batch_size=None,
    ):
        runner = self._decode_runner
        attention = runner.draft_attn_backend.attn_backends[0]
        variant = (
            TargetRoute.SHORT
            if unit is self._short_sessions.get(shape_key)
            else TargetRoute.GENERIC
        )
        with forward_context(
            ForwardContext(attn_backend=attention), forward_batch=batch
        ):
            return self._replay_session(
                unit,
                batch,
                mode="draft_decode",
                variant=variant,
                shape_key=shape_key,
                raw_batch_size=raw_batch_size,
                padded_batch_size=padded_batch_size,
            )

    def _replay_fused_draft(
        self,
        shape_key,
        batch,
        unit,
        *,
        raw_batch_size=None,
        padded_batch_size=None,
    ):
        tokens = self.replay_fused_draft_tokens(
            shape_key,
            batch,
            unit,
            raw_batch_size=raw_batch_size,
            padded_batch_size=padded_batch_size,
        )
        size = batch.batch_size
        worker = self._decode_runner.eagle_worker
        return (
            worker._topk1_parents_prealloc[:size],
            worker._topk1_score_indices_prealloc[:size],
            tokens,
            None,
        )

    def _replay_target(
        self, shape_key, batch, unit, *, variant, padded_batch_size=None
    ):
        with forward_context(get_forward_context(), forward_batch=batch):
            return self._replay_session(
                unit,
                batch,
                mode=self._execution_mode(batch),
                variant=variant,
                shape_key=shape_key,
                padded_batch_size=padded_batch_size,
            )

    def _replay_session(
        self,
        unit,
        batch,
        *,
        mode,
        variant=TargetRoute.GENERIC,
        shape_key=None,
        raw_batch_size=None,
        padded_batch_size=None,
    ):
        binding = self.npu_binding
        extra = {}
        if raw_batch_size is not None:
            extra["raw_batch_size"] = raw_batch_size
        if padded_batch_size is not None:
            extra["padded_batch_size"] = padded_batch_size
        result = binding.bridge.replay(
            unit,
            batch,
            mode=mode,
            variant=variant,
            steps=binding.steps,
            shape_key=shape_key,
            copy_output=self._copy_output,
            **extra,
        )
        role = mode
        if mode == "target_verify" and variant == TargetRoute.SHORT:
            role += "_short"
        binding.hit("replay_" + role)
        return result

    def copy_output(self, key, tensor, *, dtype=None):
        """Double-buffer a Session output tensor so host consumers stay isolated from replay storage."""
        return self._copy_output(key, tensor, dtype=dtype)

    def _copy_output(self, key, tensor, *, dtype=None):
        """Keep two generations per output key for overlapping decode steps.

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

    def _seed_topk_flags(self):
        flags = getattr(self, "_session_seed_topk", None)
        if flags is None:
            flags = self._session_seed_topk = {}
        return flags

    def get_draft_graph(self, shape_key, *, short=False):
        """Return the recorded draft session for ``shape_key``, preferring the short variant."""
        if short:
            unit = self._short_sessions.get(shape_key)
            if unit is not None:
                return unit
        return self._sessions.get(shape_key)

    def draft_graph_matches_seed_topk(self, shape_key, unit, batch) -> bool:
        """Check that a generic long-context draft session matches the batch's seed-topk contract."""
        if unit is getattr(self, "_short_sessions", {}).get(shape_key):
            return True
        expected = self._seed_topk_flags().get(shape_key)
        if expected is None:
            return True
        has_seed = getattr(self.npu_binding.bridge, "has_valid_seed_topk", None)
        if has_seed is None:
            return True
        return bool(has_seed(batch)) == expected

    def get_draft_step_graph(self, shape_key):
        """Return the recorded single-step draft session for ``shape_key``."""
        return self._step_sessions.get(shape_key)

    def execute_draft_step(self, unit, batch, *, padded_batch_size=None):
        """Replay one recorded draft step and return its recurrent hidden states.

        Runs inside the host's per-step forward context, which already carries
        the draft attention backend and this step's ``ForwardBatch``.
        """
        return self._replay_session(
            unit,
            batch,
            mode="draft_decode_step",
            padded_batch_size=padded_batch_size,
        )

    def cleanup(self):
        try:
            strategy = getattr(self, "_strategy", None)
            if strategy is not None:
                strategy.cleanup(self)
            elif self._sessions or self._short_sessions or self._step_sessions:
                self._device_module.synchronize()
                for sessions in (
                    self._sessions,
                    self._short_sessions,
                    self._step_sessions,
                ):
                    for key, unit in tuple(sessions.items()):
                        self._close_unit(unit)
                        del sessions[key]
        finally:
            runtime = vars(self).pop("_draft_runtime", None)
            if runtime is not None:
                runtime.release_forward_dispatch(self._decode_runner, backend=self)
            self._seed_topk_flags().clear()
            self._output_copies.clear()
            super().cleanup()
