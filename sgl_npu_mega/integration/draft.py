"""Select a fused draft session or run MK steps inside the SGLang draft loop."""

from contextvars import ContextVar
from functools import partial, wraps

from sglang.srt.speculative.eagle_megakernel import EagleDraftRuntime

from .policy import is_plain_greedy, window_fits
from .routing import admit_replay, all_admit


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
    if not is_plain_greedy(batch):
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


class NpuEagleDraftRuntime(EagleDraftRuntime):
    """Prepare an optional MK session before the stock worker executes the round."""

    def __init__(self, worker, npu_binding):
        self.worker = worker
        self.npu_binding = npu_binding
        self._prepared_batch = None
        if npu_binding.draft_mode == "stepwise":
            self._restore_forward = _install_forward_dispatch(worker)
            if npu_binding.pd_decode:
                self._pd_requests = ContextVar("npu_mk_pd_requests", default=())
                self._install_pd_draft_guard()

    def release_forward_dispatch(self):
        """Detach only wrappers installed by this runtime when its backend retires."""
        restore = getattr(self, "_restore_forward", None)
        if restore is not None:
            restore()
            self._restore_forward = None
        restore_metadata = getattr(self, "_restore_metadata", None)
        if restore_metadata is not None:
            restore_metadata()
            self._restore_metadata = None

    def _install_pd_draft_guard(self):
        """Expose ScheduleBatch requests while prepare_for_draft selects a graph.

        Stepwise selection precedes begin_draft_round and only sees ForwardBatch.
        """
        stock_draft = self.worker.draft

        @wraps(stock_draft)
        def draft(batch, *args, **kwargs):
            token = self._pd_requests.set(getattr(batch, "reqs", None) or ())
            try:
                return stock_draft(batch, *args, **kwargs)
            finally:
                self._pd_requests.reset(token)

        self.worker.draft = draft

    def bind_draft_graphs(self, runner):
        """Use the host's live batch before it is padded for graph replay."""
        stock_can_run = runner.can_run_graph
        # A second wrapper would repeat admission and possibly a TP vote.
        owner = getattr(stock_can_run, "_npu_mk_runtime", None)
        if isinstance(owner, NpuEagleDraftRuntime):
            stock_can_run = stock_can_run.__wrapped__
        binding = self.npu_binding
        if binding.draft_mode == "stepwise":
            if self._restore_forward is None:
                self._restore_forward = _install_forward_dispatch(self.worker)
            restore = _skip_native_metadata_for_mk(runner.draft_attn_backend, self.worker.draft_runner)
            if restore is not None:
                self._restore_metadata = restore

        if owner is self:
            return super().bind_draft_graphs(runner)

        @wraps(stock_can_run)
        def can_run_graph(forward_batch):
            if binding.draft_mode == "stepwise" and self._prepare_stepwise(
                runner, runner.backend, forward_batch
            ):
                # The stock worker runs its Python loop for this round.
                return False
            can_run = stock_can_run(forward_batch)
            if binding.draft_mode == "fused":
                vars(forward_batch).pop("_npu_mk_draft_graph", None)
                vars(forward_batch).pop("_npu_mk_draft_error", None)
                self._prepared_batch = forward_batch
            return can_run

        can_run_graph._npu_mk_runtime = self
        runner.can_run_graph = can_run_graph
        return super().bind_draft_graphs(runner)

    def begin_draft_round(self, *, runner, batch, draft_input, active=True):
        """Select the fused session before any rank enters the replay branch."""
        forward_batch = self._prepared_batch
        self._prepared_batch = None
        binding = self.npu_binding
        backend = getattr(runner, "backend", None)
        if (
            binding.draft_mode != "fused"
            or getattr(backend, "npu_binding", None) is not binding
        ):
            return

        vote_mode = "always" if binding.pd_decode else binding.vote_mode
        # A strategy with staged inputs votes once, after the host fills its buffers.
        deferred = getattr(type(getattr(backend, "_strategy", None)), "prepare_fused", None) is not None
        if (
            not deferred and vote_mode == "auto"
            and forward_batch is not None
            and replicated_draft_decline(binding, batch, forward_batch)
        ):
            return

        try:
            shape_key, graph = self._select_fused(runner, backend, batch, draft_input, forward_batch, active)
        except Exception as exc:
            if not deferred or forward_batch is None:
                raise
            forward_batch._npu_mk_draft_error = exc
            return
        if not deferred and vote_mode != "replicated" and not all_admit(graph is not None):
            return
        if graph is not None:
            forward_batch._npu_mk_draft_graph = (backend, shape_key, graph)

    def _select_fused(self, runner, backend, batch, draft_input, forward_batch, active):
        binding = self.npu_binding
        shape_key = None
        graph = None
        if (
            active
            and forward_batch is not None
            and forward_batch.spec_info is draft_input
            and not forward_batch.forward_mode.is_idle()
            and forward_batch.batch_size in runner.capture_bs
            and can_decode(binding, batch, forward_batch, self.worker.hot_token_id)
            and (
                not binding.pd_decode
                or _pd_draft_kv_ready(getattr(batch, "reqs", None) or (), forward_batch.batch_size)
            )
        ):
            shape_key = _draft_shape_key(runner, forward_batch)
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
        strategy = getattr(backend, "_strategy", None)
        prepare = getattr(type(strategy), "prepare_step", None)
        required = False
        error = None
        try:
            unit = None
            if (
                forward_batch.batch_size in runner.capture_bs
                and (
                    not binding.pd_decode
                    or _pd_draft_kv_ready(self._pd_requests.get(), forward_batch.batch_size)
                )
                and _can_run_stepwise_draft(binding, forward_batch)
            ):
                shape_key = _draft_shape_key(runner, forward_batch)
                unit = backend.get_draft_step_graph(shape_key)
                # Some models must validate additional bound inputs before voting.
                if unit is not None and prepare is not None:
                    required = True
                    unit = prepare(strategy, runner, shape_key, forward_batch, unit)
        except Exception as exc:
            if prepare is None:
                raise
            unit, error = None, exc
        if prepare is not None:
            if not admit_replay(binding.vote_mode, unit is not None, error, required=required):
                return False
        elif binding.vote_mode != "replicated" and not all_admit(unit is not None):
            return False
        if unit is None:
            return False
        forward_batch._npu_mk_draft_step = partial(
            _run_step, model_runner, backend=backend, unit=unit
        )
        return True


def _draft_shape_key(runner, forward_batch):
    size = forward_batch.batch_size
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
        and is_plain_greedy(batch)
        and hot_token_id is None
        and window_fits(
            batch,
            npu_binding.steps - 1,
            positive=True,
            max_window=npu_binding.constraints.max_window,
        )
    )


def _can_run_stepwise_draft(binding, forward_batch) -> bool:
    """Check whether the whole round can use a single-step graph."""
    size = forward_batch.batch_size
    if not forward_batch.forward_mode.is_decode() or size < 1:
        return False

    import torch
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    # SGLang also runs warmup forwards before the native device capture starts.
    probe = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    if get_is_capture_mode() or (probe is not None and probe()):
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


def _install_forward_dispatch(worker):
    """Run the stock draft loop with a selected MK forward for this batch."""
    from sglang.srt.model_executor.model_runner import ModelRunnerOutput

    draft_runner = worker.draft_runner
    stock_loop = worker.draft_forward
    stock_forward = draft_runner.forward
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

    worker.draft_forward = draft_forward
    draft_runner.forward = forward

    def restore():
        if worker.draft_forward is draft_forward:
            worker.draft_forward = stock_loop
        if draft_runner.forward is forward:
            draft_runner.forward = stock_forward

    return restore


def _skip_native_metadata_for_mk(attention_backend, draft_runner):
    """The recorded MK steps stage their own attention inputs."""
    stock_init = attention_backend.init_forward_metadata
    if getattr(stock_init, "_npu_mk_stepwise", False) is True:
        return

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

    return restore


def _run_step(model_runner, forward_batch, backend, unit):
    """Replay one MK draft step and hand logits back to SGLang's sampler."""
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
