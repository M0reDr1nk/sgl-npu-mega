"""Local model and layout checks, evaluated before a TP admission vote."""

from functools import partial, wraps

import torch
from sglang.srt.speculative.eagle_megakernel import EagleDraftRuntime

from . import draft_step
from .policy import DEFAULT_MODEL_CONSTRAINTS, greedy, window_fits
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
    max_window = getattr(
        npu_binding, "constraints", DEFAULT_MODEL_CONSTRAINTS
    ).max_window
    return not window_fits(
        batch, npu_binding.steps - 1, positive=True, max_window=max_window
    )


class NpuEagleDraftRuntime(EagleDraftRuntime):
    """Prepare an optional MK session before the stock worker executes the round."""

    def __init__(self, worker, npu_binding):
        self.worker = worker
        self.npu_binding = npu_binding
        self._prepared_batch = None
        if npu_binding.mode == "native":
            draft_step.install_forward_dispatch(worker)

    def bind_draft_graphs(self, runner):
        """Use the host's live batch before it is padded for graph replay."""
        stock_can_run = runner.can_run_graph
        binding = self.npu_binding
        backend = runner.backend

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
                or all(
                    getattr(req, "npu_draft_kv_generation", None) == req.retraction_count
                    for req in batch.reqs
                )
            )
        ):
            shape_key = _draft_shape_key(runner, forward_batch)
            bridge = binding.bridge
            short = (
                getattr(bridge, "short_verify", False)
                and max(int(length) for length in batch.seq_lens_cpu)
                + binding.steps - 1 <= bridge.index_topk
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
            and draft_step.eligible(binding, model_runner, forward_batch)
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


def forward_ready(forward_batch):
    """Shape of the draft forward batch. Capture and ``can_decode`` both use this."""
    size = getattr(forward_batch, "batch_size", 0)
    if size < 1:
        return False
    positions = getattr(forward_batch, "positions", None)
    if positions is None or positions.numel() != size:
        return False
    seed = getattr(forward_batch, "spec_info", None)
    hidden = getattr(seed, "hidden_states", None) if seed is not None else None
    return hidden is not None and hidden.shape[0] == size


def can_decode(npu_binding, batch, forward_batch, hot_token_id):
    """Check that the draft seed and window can use the fused decode graph."""
    if not forward_ready(forward_batch):
        return False
    seed = forward_batch.spec_info
    count = npu_binding.steps - 1
    size = forward_batch.batch_size
    hidden = seed.hidden_states
    return (
        len(batch.reqs) == size
        and greedy(batch)
        and hot_token_id is None
        and seed.topk_index is not None
        and seed.topk_index.shape == (size, 1)
        and hidden.dtype == torch.bfloat16
        and hidden.shape == (size, npu_binding.bridge.model.config.hidden_size)
        and window_fits(
            batch,
            count,
            positive=True,
            max_window=getattr(
                npu_binding, "constraints", DEFAULT_MODEL_CONSTRAINTS
            ).max_window,
        )
        and forward_batch.out_cache_loc is not None
        and forward_batch.out_cache_loc.numel() == size * npu_binding.steps
    )
