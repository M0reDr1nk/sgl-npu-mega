"""Select a fused draft session or run MK steps inside the SGLang draft loop."""

import logging
from collections.abc import Callable
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps

from sglang.srt.speculative.eagle_megakernel import EagleDraftRuntime

from .policy import sampling_supported, window_fits
from .protocols import FusedDraftAdmission
from .replay_admission import admit_replay
from .routing import all_admit

logger = logging.getLogger(__name__)
_PD_REQUESTS: ContextVar[tuple] = ContextVar("npu_mk_pd_requests", default=())


def replicated_draft_decline(npu_binding, batch, forward_batch):
    """Draft decline every TP rank reaches from replicated inputs.

    Every True branch also fails one can_decode condition, so a True verdict
    implies graph is None on every rank; the inputs are replicated, so all
    ranks reach the same verdict and skip the all_admit vote together.
    """
    if forward_batch.forward_mode.is_idle():
        return True
    if getattr(forward_batch, "batch_size", 0) < 1:
        return True
    if not sampling_supported(batch):
        return True
    max_window = npu_binding.constraints.max_window
    return not window_fits(
        batch, npu_binding.steps - 1, positive=True, max_window=max_window
    )


def _pd_draft_kv_ready(requests, batch_size: int) -> bool:
    """Require a verified handoff for every request in the current round."""
    return len(requests) == batch_size and all(
        getattr(req, "npu_draft_kv_generation", None) == req.retraction_count
        for req in requests
    )


@dataclass
class _RunnerHooks:
    backend: object
    restore_graph: Callable[[], None]
    attention: object = None
    restore_metadata: Callable[[], None] | None = None

    def bind_attention(self, attention, draft_runner):
        if self.restore_metadata is not None:
            if self.attention is attention:
                return
            self.restore_metadata()
            self.restore_metadata = None
        self.restore_metadata = _skip_native_metadata_for_mk(attention, draft_runner)
        self.attention = attention


class NpuEagleDraftRuntime(EagleDraftRuntime):
    """Integrate MK fused and stepwise draft paths with SGLang's EAGLE lifecycle.

    Targets SGLang's minimal ``EagleDraftRuntime`` surface (``bind_draft_graphs``
    and ``begin_draft_round``) via idempotent per-instance wrappers:

    - Fused mode wraps only ``runner.can_run_graph`` to capture the unpadded
      ``ForwardBatch`` for ``begin_draft_round``; replay runs inside
      ``MegaGraphBackend.replay``.
    - Stepwise mode additionally wraps ``worker.draft_forward``,
      ``draft_runner.forward``, ``draft_attn_backend.init_forward_metadata``,
      and (under PD decode only) ``worker.draft``.
    """

    def __init__(self, worker, npu_binding):
        self.worker = worker
        self.npu_binding = npu_binding
        self._prepared_batch = None
        bridge = getattr(npu_binding, "bridge", None)
        factory = getattr(type(bridge), "fused_draft_admission", None)
        self._runner_hooks = {}
        self._admission: FusedDraftAdmission | None = None
        if factory is not None and npu_binding.draft_mode == "fused":
            self._admission = factory(bridge, worker, npu_binding)
        if npu_binding.draft_mode == "stepwise":
            self._restore_forward = _install_forward_dispatch(worker)
            self._restore_pd_draft = None
            if npu_binding.pd_decode:
                self._pd_requests = _PD_REQUESTS
                self._restore_pd_draft = _install_pd_draft_guard(worker)

    def release_forward_dispatch(self, runner=None, *, backend=None):
        """Detach a retiring generation, keeping shared dispatch until the last runner."""
        keys = tuple(self._runner_hooks) if runner is None else (id(runner),)
        for key in keys:
            hook = self._runner_hooks.get(key)
            if hook is None or (backend is not None and hook.backend is not backend):
                continue
            del self._runner_hooks[key]
            if getattr(hook.backend, "_draft_runtime", None) is self:
                del hook.backend._draft_runtime
            hook.restore_graph()
            if hook.restore_metadata is not None:
                hook.restore_metadata()
        if not self._runner_hooks:
            restore = getattr(self, "_restore_forward", None)
            if restore is not None:
                restore()
                self._restore_forward = None
            restore_pd = getattr(self, "_restore_pd_draft", None)
            if restore_pd is not None:
                restore_pd()
                self._restore_pd_draft = None

    def bind_draft_graphs(self, runner):
        """Use the host's live batch before it is padded for graph replay."""
        owner = getattr(runner.can_run_graph, "_npu_mk_runtime", None)
        binding = self.npu_binding
        admission = self._admission
        if admission is not None:
            admission.bind(runner, _capture_active_or_unknown)
        elif isinstance(owner, NpuEagleDraftRuntime) and owner._admission is not None:
            owner._admission.unbind(runner)
        backend = getattr(runner, "backend", None)
        key = id(runner)
        hook = self._runner_hooks.get(key) if owner is self else None
        if hook is None:
            if isinstance(owner, NpuEagleDraftRuntime) and owner is not self:
                owner.release_forward_dispatch(runner)
            hook = _RunnerHooks(backend, self._install_graph_dispatch(runner))
            self._runner_hooks[key] = hook
        else:
            hook.backend = backend
        if getattr(backend, "npu_binding", None) is binding:
            backend._draft_runtime = self
        if binding.draft_mode == "stepwise":
            if self._restore_forward is None:
                self._restore_forward = _install_forward_dispatch(self.worker)
            if binding.pd_decode and getattr(self, "_restore_pd_draft", None) is None:
                self._pd_requests = _PD_REQUESTS
                self._restore_pd_draft = _install_pd_draft_guard(self.worker)
            hook.bind_attention(runner.draft_attn_backend, self.worker.draft_runner)
        return super().bind_draft_graphs(runner)

    def _install_graph_dispatch(self, runner):
        """Retired wrappers retained by external decorators must not repeat TP votes."""
        stock_can_run = runner.can_run_graph
        binding = self.npu_binding
        admission = self._admission
        active = True

        @wraps(stock_can_run)
        def can_run_graph(forward_batch):
            if not active:
                return stock_can_run(forward_batch)
            if admission is not None:
                admission.clear_candidate(forward_batch)
            if binding.draft_mode == "stepwise" and self._prepare_stepwise(
                runner, runner.backend, forward_batch
            ):
                # The stock worker runs its Python loop for this round.
                return False
            can_run = stock_can_run(forward_batch)
            if admission is not None:
                admission.remember_candidate(runner, forward_batch)
            elif binding.draft_mode == "fused":
                vars(forward_batch).pop("_npu_mk_draft_graph", None)
                self._prepared_batch = forward_batch
            return can_run

        can_run_graph._npu_mk_runtime = self

        def restore():
            nonlocal active
            active = False
            if runner.can_run_graph is can_run_graph and getattr(can_run_graph, "_npu_mk_runtime", None) is self:
                runner.can_run_graph = stock_can_run

        runner.can_run_graph = can_run_graph
        return restore

    def begin_draft_round(self, *, runner, batch, draft_input, active=True):
        """Select the fused session before any rank enters the replay branch."""
        if self._admission is not None:
            return self._admission.deliver_candidate(runner, batch, draft_input, active, self._select_fused)

        forward_batch = self._prepared_batch
        self._prepared_batch = None
        binding = self.npu_binding
        backend = getattr(runner, "backend", None)
        if binding.draft_mode != "fused" or getattr(backend, "npu_binding", None) is not binding:
            return

        vote_mode = "always" if binding.pd_decode else binding.vote_mode
        if (
            vote_mode == "auto"
            and forward_batch is not None
            and replicated_draft_decline(binding, batch, forward_batch)
        ):
            return

        shape_key, graph = self._select_fused(runner, backend, batch, draft_input, forward_batch, active)
        if vote_mode != "replicated" and not all_admit(graph is not None):
            return
        if graph is not None:
            forward_batch._npu_mk_draft_graph = (backend, shape_key, graph)

    def replay_draft_graph(self, *, runner, batch, forward_batch, can_run_graph):
        """Replay a selected fused MK draft session directly, bypassing stock graph prep."""
        if (
            not can_run_graph
            or self._admission is not None
            or self.npu_binding.draft_mode != "fused"
            or forward_batch is None
        ):
            return None
        selection = vars(forward_batch).pop("_npu_mk_draft_graph", None)
        if selection is None:
            return None
        backend, shape_key, unit = selection
        raw_bs = getattr(forward_batch, "batch_size", None)
        if (
            backend is not getattr(runner, "backend", None)
            or getattr(backend, "npu_binding", None) is not self.npu_binding
            or not isinstance(raw_bs, int)
            or not (1 <= raw_bs <= shape_key.size)
            or not hasattr(backend, "replay_fused_draft_tokens")
        ):
            forward_batch._npu_mk_draft_graph = selection
            return None

        padded = raw_bs != shape_key.size
        model_ctx = getattr(runner, "model_context", None)
        ctx = model_ctx() if callable(model_ctx) else nullcontext()
        with ctx:
            tokens = backend.replay_fused_draft_tokens(
                shape_key,
                forward_batch,
                unit,
                raw_batch_size=raw_bs if padded else None,
                padded_batch_size=shape_key.size if padded else None,
            )
        buffers = getattr(runner, "buffers", None)
        if getattr(buffers, "dsa_seed_topk", None) is not None and forward_batch.spec_info is not None:
            forward_batch.spec_info.dsa_topk_indices = None
        return tokens[:raw_bs] if padded else tokens

    def _select_fused(self, runner, backend, batch, draft_input, forward_batch, active):
        binding = self.npu_binding
        shape_key = None
        graph = None
        if (
            active
            and forward_batch is not None
            and forward_batch.spec_info is draft_input
            and not forward_batch.forward_mode.is_idle()
            and can_decode(binding, batch, forward_batch, self.worker.hot_token_id)
            and (
                not binding.pd_decode
                or _pd_draft_kv_ready(getattr(batch, "reqs", None) or (), forward_batch.batch_size)
            )
        ):
            padded_bs = _resolve_draft_bucket(runner, forward_batch.batch_size)
            if padded_bs is not None:
                shape_key = _draft_shape_key(runner, forward_batch, bs=padded_bs)
                short = binding.bridge.can_use_short_context(
                    forward_batch,
                    "draft_decode",
                    steps=binding.steps,
                    seq_lens=batch.seq_lens_cpu,
                )
                graph = backend.get_draft_graph(shape_key, short=short)
                matches_seed = getattr(backend, "draft_graph_matches_seed_topk", None)
                if (
                    graph is not None
                    and matches_seed is not None
                    and not matches_seed(shape_key, graph, forward_batch)
                ):
                    graph = None

        return shape_key, graph

    def _prepare_stepwise(self, runner, backend, forward_batch):
        """Select one step session for the stock loop, including eager rounds."""
        vars(forward_batch).pop("_npu_mk_draft_step", None)
        binding = self.npu_binding
        if (
            getattr(backend, "npu_binding", binding) is not binding
            or not hasattr(backend, "get_draft_step_graph")
        ):
            return False
        model_runner = self.worker.draft_runner
        error = None
        padded_bs = None
        unit = None
        try:
            if (
                (
                    not binding.pd_decode
                    or _pd_draft_kv_ready(self._pd_requests.get(), forward_batch.batch_size)
                )
                and _can_run_stepwise_draft(binding, forward_batch)
            ):
                padded_bs = _resolve_draft_bucket(runner, forward_batch.batch_size)
                if padded_bs is not None:
                    shape_key = _draft_shape_key(runner, forward_batch, bs=padded_bs)
                    unit = backend.get_draft_step_graph(shape_key)
        except Exception as exc:
            unit, error = None, exc
        if binding.vote_mode != "replicated":
            if error is not None:
                logger.warning("Stepwise draft preparation declined replay", exc_info=error)
            if not all_admit(unit is not None):
                return False
        elif error is not None:
            admit_replay("replicated", False, error)
        if unit is None:
            return False
        step_kwargs = {"backend": backend, "unit": unit}
        if padded_bs != forward_batch.batch_size:
            step_kwargs["padded_batch_size"] = padded_bs
        forward_batch._npu_mk_draft_step = partial(
            _run_step,
            model_runner,
            **step_kwargs,
        )
        return True


def _resolve_draft_bucket(runner, raw_bs: int) -> int | None:
    """Resolve ``raw_bs`` to a captured draft bucket, allowing SGLang padding."""
    capture_bs = getattr(runner, "capture_bs", ())
    if not capture_bs or raw_bs < 1:
        return None
    if raw_bs in capture_bs:
        return raw_bs
    if getattr(runner, "disable_padding", False) or not getattr(
        runner, "enable_padding", True
    ):
        return None
    if raw_bs > max(capture_bs):
        return None
    pad_fn = getattr(runner, "_pad_to_bucket", None)
    if callable(pad_fn):
        try:
            return int(pad_fn(raw_bs, capture_bs))
        except (ValueError, AssertionError):
            return None
    return min((int(b) for b in capture_bs if b >= raw_bs), default=None)


def _draft_shape_key(runner, forward_batch, *, bs: int | None = None):
    size = forward_batch.batch_size if bs is None else bs
    return runner._make_graph_key(
        size,
        variant_label=runner._sampling_variant(forward_batch),
        attention_variant=runner._resolve_attention_variant(forward_batch, size),
    )


def can_decode(npu_binding, batch, forward_batch, hot_token_id):
    """Check that the draft seed and window can use the fused decode graph."""
    return (
        npu_binding.bridge.supports_batch_layout(
            forward_batch, "draft_decode", steps=npu_binding.steps
        )
        and len(getattr(batch, "reqs", None) or ()) == forward_batch.batch_size
        and sampling_supported(batch)
        and hot_token_id is None
        and window_fits(
            batch,
            npu_binding.steps - 1,
            positive=True,
            max_window=npu_binding.constraints.max_window,
        )
    )


def _capture_active_or_unknown():
    try:
        return _host_capture_active()
    except (ImportError, AttributeError, RuntimeError):
        return True


def _host_capture_active():
    import torch
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    # The host can run warmup forwards before device capture starts.
    probe = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    return get_is_capture_mode() or (probe is not None and probe())


def _can_run_stepwise_draft(binding, forward_batch) -> bool:
    """Check whether the whole round can use a single-step graph."""
    size = forward_batch.batch_size
    if not forward_batch.forward_mode.is_decode() or size < 1:
        return False

    if _host_capture_active():
        return False

    return (
        binding.bridge.supports_batch_layout(
            forward_batch, "draft_decode_step", steps=binding.steps
        )
        and window_fits(
            forward_batch,
            binding.steps - 1,
            positive=True,
            max_window=binding.constraints.max_window,
        )
    )


def _share_dispatch(wrapper, restore):
    """Give each binding a release handle for the same host wrapper."""
    users = 0

    def acquire():
        nonlocal users
        users += 1

        def release():
            nonlocal users
            users -= 1
            if not users:
                restore()

        return release

    wrapper._npu_mk_acquire = acquire
    return acquire()


def _install_pd_draft_guard(worker):
    """Expose ScheduleBatch requests while prepare_for_draft selects a graph.

    Stepwise selection precedes begin_draft_round and only sees ForwardBatch.
    """
    stock_draft = worker.draft
    if getattr(stock_draft, "_npu_mk_pd_guard", False) is True:
        return stock_draft._npu_mk_acquire()

    @wraps(stock_draft)
    def draft(batch, *args, **kwargs):
        token = _PD_REQUESTS.set(getattr(batch, "reqs", None) or ())
        try:
            return stock_draft(batch, *args, **kwargs)
        finally:
            _PD_REQUESTS.reset(token)

    draft._npu_mk_pd_guard = True
    worker.draft = draft

    def restore():
        if getattr(worker, "draft", None) is draft:
            worker.draft = stock_draft

    return _share_dispatch(draft, restore)


def _install_forward_dispatch(worker):
    """Run the stock draft loop with a selected MK forward for this batch."""
    from sglang.srt.model_executor.model_runner import ModelRunnerOutput

    draft_runner = worker.draft_runner
    stock_loop = worker.draft_forward
    stock_forward = draft_runner.forward
    if getattr(stock_loop, "_npu_mk_step_loop", False) is True:
        return stock_loop._npu_mk_acquire()
    selected_forward = ContextVar("npu_mk_draft_step_forward", default=None)

    @wraps(stock_loop)
    def draft_forward(forward_batch, *args, **kwargs):
        step = vars(forward_batch).pop("_npu_mk_draft_step", None)
        if step is None:
            return stock_loop(forward_batch, *args, **kwargs)
        token = selected_forward.set((forward_batch, step))
        try:
            return stock_loop(forward_batch, *args, **kwargs)
        finally:
            selected_forward.reset(token)

    @wraps(stock_forward)
    def forward(forward_batch, *args, **kwargs):
        selection = selected_forward.get()
        if selection is not None and selection[0] is forward_batch:
            return ModelRunnerOutput(
                logits_output=selection[1](forward_batch), can_run_graph=False
            )
        return stock_forward(forward_batch, *args, **kwargs)

    draft_forward._npu_mk_step_loop = True
    worker.draft_forward = draft_forward
    draft_runner.forward = forward

    def restore():
        if worker.draft_forward is draft_forward:
            worker.draft_forward = stock_loop
        if draft_runner.forward is forward:
            draft_runner.forward = stock_forward

    return _share_dispatch(draft_forward, restore)


def _skip_native_metadata_for_mk(attention_backend, draft_runner):
    """The recorded MK steps stage their own attention inputs."""
    stock_init = attention_backend.init_forward_metadata
    if getattr(stock_init, "_npu_mk_stepwise", False) is True:
        return stock_init._npu_mk_acquire()

    @wraps(stock_init)
    def init_forward_metadata(forward_batch):
        if (
            getattr(forward_batch, "_npu_mk_draft_step", None) is not None
            and draft_runner.canary_manager is None
        ):
            return
        return stock_init(forward_batch)

    init_forward_metadata._npu_mk_stepwise = True
    attention_backend.init_forward_metadata = init_forward_metadata

    def restore():
        if attention_backend.init_forward_metadata is init_forward_metadata:
            attention_backend.init_forward_metadata = stock_init

    return _share_dispatch(init_forward_metadata, restore)


def _run_step(model_runner, forward_batch, backend, unit, *, padded_batch_size=None):
    """Replay one MK draft step and hand logits back to SGLang's sampler."""
    if padded_batch_size is not None:
        hidden = backend.execute_draft_step(
            unit, forward_batch, padded_batch_size=padded_batch_size
        )
    else:
        hidden = backend.execute_draft_step(unit, forward_batch)
    return process_logits(model_runner.model, forward_batch, hidden)


def process_logits(model, forward_batch, hidden):
    """Adapt a recurrent hidden state to the host sampler's return type."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput

    logits = model.logits_processor(
        forward_batch.input_ids, hidden, model.lm_head, forward_batch, None
    )
    if not isinstance(logits, LogitsProcessorOutput):
        logits = LogitsProcessorOutput(next_token_logits=logits)
    return logits
