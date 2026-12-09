"""Local model and layout checks, evaluated before a TP admission vote."""

from functools import partial

import torch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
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
    """Draft runtime that replays the fused MegaKernel suffix graph when enabled."""

    def __init__(self, worker, npu_binding):
        self.worker = worker
        self.npu_binding = npu_binding

    def replay_draft_graph(
        self, *, runner, batch, forward_batch, can_run_graph=False, shape_key=None
    ):
        if self.npu_binding.mode != "decode_loop":
            # Stepwise mode runs the host loop with a selected model forward.
            return None
        backend = getattr(runner, "backend", None)
        if getattr(backend, "npu_binding", None) is not self.npu_binding:
            return None

        vote_mode = "always" if self.npu_binding.pd_decode else self.npu_binding.vote_mode
        if vote_mode != "always" and replicated_draft_decline(
            self.npu_binding, batch, forward_batch
        ):
            return None

        graph = None
        batch_size = getattr(forward_batch, "batch_size", 0)
        if (
            (can_run_graph or shape_key is not None)
            and (shape_key is None or getattr(shape_key, "size", None) == batch_size)
            and not forward_batch.forward_mode.is_idle()
            and can_decode(
                self.npu_binding, batch, forward_batch, self.worker.hot_token_id
            )
        ):
            if not self.npu_binding.pd_decode or all(
                getattr(req, "npu_draft_kv_generation", None) == req.retraction_count
                for req in batch.reqs
            ):
                if shape_key is None:
                    # MK replays unpadded inputs, so its graph must match this batch.
                    shape_key = runner._make_graph_key(
                        batch_size,
                        variant_label=runner._sampling_variant(forward_batch),
                        attention_variant=runner._resolve_attention_variant(
                            forward_batch, batch_size
                        ),
                    )
                bridge = self.npu_binding.bridge
                short = (getattr(bridge, "short_verify", False)
                         and max(int(length) for length in batch.seq_lens_cpu)
                         + self.npu_binding.steps - 1 <= bridge.index_topk)
                graph = backend.get_draft_graph(shape_key, **({"short": True} if short else {}))

        # Every rank agrees before the selected graph stages inputs or writes KV.
        if vote_mode == "replicated":
            if graph is None:
                return None
        elif not all_admit(graph is not None):
            return None

        attention = runner.draft_attn_backend.attn_backends[0]
        with forward_context(
            ForwardContext(attn_backend=attention), forward_batch=forward_batch
        ):
            tokens = backend.execute_draft_graph(graph, forward_batch, shape_key)
        if tokens.shape != (batch_size, self.npu_binding.steps):
            raise RuntimeError("Invalid NextN suffix width")
        return backend._copy_output((shape_key, "tokens"), tokens,
                                    dtype=forward_batch.spec_info.topk_index.dtype)

    def select_draft_step_forward(self, *, runner, forward_batch):
        """Bind the single-step Session to this round before any step writes KV."""
        binding = self.npu_binding
        if binding.role != "nextn" or binding.mode != "native":
            return None

        model_runner = self.worker.draft_runner
        backend = getattr(runner, "backend", None)
        unit = None
        if getattr(backend, "npu_binding", None) is binding and draft_step.eligible(
            binding, model_runner, forward_batch
        ):
            unit = draft_step.recorded_step(runner, backend, forward_batch)

        if binding.vote_mode != "replicated" and not all_admit(unit is not None):
            return None
        if unit is None:
            return None
        return partial(draft_step.run_step, model_runner, backend=backend, unit=unit)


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
