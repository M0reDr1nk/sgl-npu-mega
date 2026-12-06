"""Host binding. A model supplies its own accept, shape check, and runtime builder."""

import logging
import os
import time
from enum import IntEnum

import torch
import torch.distributed as dist

from sglang.kernels.plugin_kernels.npu.spec import Decline
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)

from .audit import write_binding, write_metadata
from .pd_decode import install_handoff_hook
from .policy import (
    DEFAULT_MODEL_CONSTRAINTS,
    ModelConstraints,
    draft_mode,
    greedy,
    linear_config_failures,
    mk_draft_enabled,
    window_fits,
)

logger = logging.getLogger(__name__)

_VOTE_TIMING = os.getenv("SGLANG_ASCEND_VOTE_TIMING") == "1"


class TargetRoute(IntEnum):
    """Execution route for a target bucket: host fallback, generic MK, or short-context."""

    HOST = 0
    GENERIC = 1
    SHORT = 2


def replicated_target_decline(
    batch,
    rows,
    capture,
    *,
    max_window: int | None = DEFAULT_MODEL_CONSTRAINTS.max_window,
):
    """A HOST decision every TP rank reaches from the same replicated inputs.

    Callers use this to skip the collective: when this is true on one rank it
    is true on all of them, so no vote is needed to agree. Two invariants
    keep that skip deadlock-free, and both must hold on every rank:

    * every input here (forward mode, batch size, greedy, window_fits) is
      replicated, so all ranks compute the same verdict;
    * a True verdict implies target_route keeps local == HOST, because each
      True branch below also fails one condition of the GENERIC route.
    """
    mode = batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return True
    if batch.batch_size < 1:
        return True
    if not capture and not greedy(batch):
        return True
    return not window_fits(batch, rows // batch.batch_size, max_window=max_window)


def _minimum_tp_vote(local):
    vote = torch.tensor(int(local), dtype=torch.int32, device="cpu")
    started = time.perf_counter()
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
    if _VOTE_TIMING:
        logger.info(
            "TP vote %.3f ms local=%s rank=%s",
            (time.perf_counter() - started) * 1e3,
            int(local),
            get_parallel().tp_rank,
        )
    return vote.item()


def agree_target_route(local):
    """Return the MIN-voted target route across all TP ranks."""
    return TargetRoute(_minimum_tp_vote(local))


def all_admit(local):
    """Return ``True`` only when every TP rank admits the step."""
    return bool(_minimum_tp_vote(local))


def _weight_storages(model):
    """Snapshot every host parameter as ``name -> (address, bytes)``."""
    return {
        name: (
            tensor.untyped_storage().data_ptr(),
            tensor.untyped_storage().nbytes(),
        )
        for name, tensor in model.state_dict(keep_vars=True).items()
    }


def _assert_host_weights_intact(model, before):
    """Fail the install when the runtime moved or released a host weight.

    Weights are handed over zero-copy. The host model keeps serving eager
    prefill and its own NPU graphs from these addresses even when the
    MegaKernel capture is later rejected, so a released storage silently
    turns into recycled device memory and the native path reads garbage.
    """
    after = _weight_storages(model)
    damaged = [
        f"{name}: {before[name]} -> {state}"
        for name, state in after.items()
        if name in before and state != before[name]
    ]
    if damaged:
        raise RuntimeError(
            "NPU megakernel runtime mutated host weight storage; the native "
            f"path would read freed memory: {damaged[:8]}"
        )


class Binding:
    """MegaKernel binding shared by Target and NextN roles.

    Holds admission constraints, TP vote mode, runtime construction and
    route/dispatch counters for one installed provider.
    """

    def __init__(
        self,
        role,
        mode,
        steps,
        bridge,
        pd_decode=False,
        *,
        shape_ok=None,
        build_runtime=None,
        constraints: ModelConstraints = DEFAULT_MODEL_CONSTRAINTS,
    ):
        self.role, self.mode, self.steps = role, mode, steps
        self.bridge = bridge
        self.pd_decode = pd_decode
        self.constraints = constraints
        # replicated (default for non-PD): skip per-step CPU gloo votes because
        # scheduler batches and captured graph availability are replicated across
        # TP ranks. auto: skip only replicated HOST declines. always: vote every
        # step (forced when PD decode is enabled).
        requested_vote = os.getenv("SGLANG_ASCEND_TP_VOTE")
        if pd_decode:
            if requested_vote is not None:
                logger.warning(
                    "SGLANG_ASCEND_TP_VOTE=%r is ignored: PD decode forces 'always'",
                    requested_vote,
                )
            self.vote_mode = "always"
        else:
            self.vote_mode = requested_vote if requested_vote is not None else "replicated"
        if self.vote_mode not in ("auto", "always", "replicated"):
            raise ValueError(
                "SGLANG_ASCEND_TP_VOTE must be auto, always or replicated"
            )
        self.shape_ok = shape_ok
        self._build_runtime = build_runtime
        self.hits = set()
        self.audit = os.getenv("SGLANG_ASCEND_AUDIT_DIR")
        self.counters = {}
        # Env-gated route counters; 0 keeps per-dispatch work at one dict update.
        self.dispatch_counts = {}
        raw_log_every = os.getenv("SGLANG_ASCEND_DISPATCH_LOG_EVERY") or "0"
        try:
            self.dispatch_log_every = int(raw_log_every)
        except ValueError:
            self.dispatch_log_every = -1
        if self.dispatch_log_every < 0:
            raise ValueError(
                "SGLANG_ASCEND_DISPATCH_LOG_EVERY must be a non-negative "
                f"integer, got {raw_log_every!r}"
            )

    def record(self, route, infos, select=None):
        """Record routed step metadata when audit output is enabled."""
        if self.audit:
            write_metadata(self, route, infos, select)

    def hit(self, route):
        """Count and log dispatches for one route."""
        counts = self.dispatch_counts
        counts[route] = counts.get(route, 0) + 1
        if self.dispatch_log_every and sum(counts.values()) % self.dispatch_log_every == 0:
            logger.info(
                "Ascend MK dispatch counts rank=%s %s",
                get_parallel().tp_rank,
                dict(counts),
            )
        if route not in self.hits:
            self.hits.add(route)
            logger.info(
                "Ascend MK dispatch=%s N=%s rank=%s",
                route,
                self.steps,
                get_parallel().tp_rank,
            )

    def build(self, model):
        """Build the MegaKernel runtime and verify host weight storage stayed intact."""
        if self._build_runtime is None:
            raise RuntimeError("NPU megakernel binding has no runtime builder")
        before = _weight_storages(model)
        self.runtime = self._build_runtime(model, draft=self.role == "nextn")
        _assert_host_weights_intact(model, before)
        if self.audit:
            write_binding(self, model)

    def draft_runtime(self, worker):
        """Create the draft runtime wrapper, installing the PD handoff hook if needed."""
        # .draft imports this module at top level, so this cannot move up.
        from .draft import NpuEagleDraftRuntime

        if self.pd_decode:
            install_handoff_hook()
        return NpuEagleDraftRuntime(worker, self)

    def graph_backend(self, runner, enable_memory_saver):
        """Return a ``MegaGraphBackend`` when this runner and mode are eligible."""
        expected = (
            DecodeCudaGraphRunner
            if self.role == "target"
            else EAGLEDraftCudaGraphRunner
        )
        if not isinstance(runner, expected) or enable_memory_saver:
            return None
        if self.role == "nextn" and self.mode != "decode_loop":
            # Stepwise MK draft: SGLang keeps its own backend and drives the
            # loop; integration/draft_step.py replaces one draft step instead.
            return None
        # .graph_backend imports this module at top level, so this cannot move up.
        from .graph_backend import MegaGraphBackend

        return MegaGraphBackend(runner, self)

    def target_route(self, batch, *, generic_ready, short_ready, capture=False):
        """Select a committed graph from SGLang's replicated request metadata."""
        mode = batch.forward_mode
        if not (mode.is_decode() or mode.is_target_verify()):
            return TargetRoute.HOST
        if self.shape_ok is None:
            raise RuntimeError("NPU megakernel binding has no shape check")
        rows = batch.input_ids.numel()
        local = TargetRoute.HOST
        if (
            generic_ready
            and getattr(batch, "input_embeds", None) is None
            and (capture or greedy(batch))
            and batch.batch_size > 0
            and batch.out_cache_loc is not None
            and batch.out_cache_loc.numel() == rows
            and self.shape_ok(batch, self.steps)
            and window_fits(
                batch,
                rows // batch.batch_size,
                max_window=self.constraints.max_window,
            )
        ):
            local = TargetRoute.GENERIC
            if (
                short_ready
                and mode.is_target_verify()
                and rows == batch.batch_size * (self.steps + 1)
                and getattr(self.bridge, "short_verify", False)
                and (capture or max(int(length) for length in batch.seq_lens_cpu) + self.steps + 1
                     <= self.bridge.index_topk)
            ):
                local = TargetRoute.SHORT
        if (
            self.vote_mode != "always"
            and local == TargetRoute.HOST
            and replicated_target_decline(
                batch, rows, capture, max_window=self.constraints.max_window
            )
        ):
            return TargetRoute.HOST
        if self.vote_mode == "replicated":
            route = local
        else:
            route = agree_target_route(local)
        if not capture:
            stage = "verify" if mode.is_target_verify() else "decode"
            self.hit(f"{'target' if route else 'host'}_{stage}")
        return route


def open_role(
    runner,
    cfg,
    role,
    *,
    accept,
    shape_ok,
    build_runtime,
    constraints: ModelConstraints = DEFAULT_MODEL_CONSTRAINTS,
):
    """Run the shared install gates, then let this model accept the weights."""
    def decline(reason, *, expected=False):
        return Decline(f"{role}: {reason}", expected=expected)

    mode = draft_mode()
    reasons = []
    # The host treats a missing graph config as the full backend.
    graph_config = getattr(cfg, "cuda_graph_config", None)
    backend = "full" if graph_config is None else graph_config.decode.backend
    if backend != "full":
        reasons.append(f"decode.backend={backend!r}, expected 'full'")
    reasons.extend(linear_config_failures(cfg, constraints=constraints))
    if not runner.physical_slots:
        reasons.append("request ids are virtual")
    if envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get():
        reasons.append("SGLANG_ENABLE_OVERLAP_PLAN_STREAM is enabled")
    if reasons:
        return decline("; ".join(reasons))
    if role == "nextn" and not mk_draft_enabled():
        return decline(
            "MK does not run the draft model; set SGLANG_NPU_MK_DRAFT_DECODE=1",
            expected=True,
        )
    model_reasons, bridge = accept(
        runner.model, runner.token_to_kv_pool, draft=role == "nextn"
    )
    if model_reasons:
        return decline("; ".join(model_reasons))

    return Binding(
        role,
        mode,
        cfg.speculative_num_steps,
        bridge,
        pd_decode=cfg.disaggregation_mode == "decode",
        shape_ok=shape_ok,
        build_runtime=build_runtime,
        constraints=constraints,
    )
