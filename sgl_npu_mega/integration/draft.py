"""Local model and layout checks, evaluated before a TP admission vote."""

from contextvars import ContextVar
from functools import partial, wraps

from sglang.srt.speculative.eagle_megakernel import EagleDraftRuntime

from . import draft_step
from .policy import greedy, window_fits
from .routing import all_admit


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
    if not greedy(batch):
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
        if npu_binding.mode == "native":
            draft_step.install_forward_dispatch(worker)
            if npu_binding.pd_decode:
                self._pd_requests = ContextVar(
                    "npu_mk_pd_requests", default=()
                )
                self._install_pd_draft_guard()

    def _install_pd_draft_guard(self):
        """Expose ScheduleBatch requests while prepare_for_draft selects a graph.

        Stepwise selection precedes begin_draft_round and only sees ForwardBatch.
        """
        stock_draft = self.worker.draft

        @wraps(stock_draft)
        def draft(batch, *args, **kwargs):
            token = self._pd_requests.set(batch.reqs)
            try:
                return stock_draft(batch, *args, **kwargs)
            finally:
                self._pd_requests.reset(token)

        self.worker.draft = draft

    def bind_draft_graphs(self, runner):
        """Use the host's live batch before it is padded for graph replay."""
        stock_can_run = runner.can_run_graph
        binding = self.npu_binding
        backend = runner.backend
        if binding.mode == "native":
            draft_step.skip_native_metadata_for_mk(
                runner.draft_attn_backend, self.worker.draft_runner
            )

        @wraps(stock_can_run)
        def can_run_graph(forward_batch):
            if binding.mode == "native" and self._prepare_stepwise(
                runner, backend, forward_batch
            ):
                # The stock worker runs its Python loop for this round.
                return False
            can_run = stock_can_run(forward_batch)
            if binding.mode == "decode_loop":
                vars(forward_batch).pop("_npu_mk_draft_graph", None)
                self._prepared_batch = forward_batch
            return can_run

        runner.can_run_graph = can_run_graph
        return super().bind_draft_graphs(runner)

    def begin_draft_round(self, *, runner, batch, draft_input, active=True):
        """Select the fused session before any rank enters the replay branch."""
        forward_batch = self._prepared_batch
        self._prepared_batch = None
        binding = self.npu_binding
        backend = getattr(runner, "backend", None)
        if (
            binding.mode != "decode_loop"
            or getattr(backend, "npu_binding", None) is not binding
        ):
            return

        vote_mode = "always" if binding.pd_decode else binding.vote_mode
        if (
            vote_mode != "always"
            and forward_batch is not None
            and replicated_draft_decline(binding, batch, forward_batch)
        ):
            return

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
                or _pd_draft_kv_ready(batch.reqs, forward_batch.batch_size)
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

        if vote_mode != "replicated" and not all_admit(graph is not None):
            return
        if graph is not None:
            forward_batch._npu_mk_draft_graph = (backend, shape_key, graph)

    def _prepare_stepwise(self, runner, backend, forward_batch):
        """Select one step session for the stock loop, including eager rounds."""
        vars(forward_batch).pop("_npu_mk_draft_step", None)
        binding = self.npu_binding
        model_runner = self.worker.draft_runner
        unit = None
        if (
            forward_batch.batch_size in runner.capture_bs
            and (
                not binding.pd_decode
                or _pd_draft_kv_ready(self._pd_requests.get(), forward_batch.batch_size)
            )
            and draft_step.eligible(binding, forward_batch)
        ):
            unit = backend.get_draft_step_graph(_draft_shape_key(runner, forward_batch))

        if binding.vote_mode != "replicated" and not all_admit(unit is not None):
            return False
        if unit is None:
            return False
        forward_batch._npu_mk_draft_step = partial(
            draft_step.run_step, model_runner, backend=backend, unit=unit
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
        and len(batch.reqs) == forward_batch.batch_size
        and greedy(batch)
        and hot_token_id is None
        and window_fits(
            batch,
            npu_binding.steps - 1,
            positive=True,
            max_window=npu_binding.constraints.max_window,
        )
    )
