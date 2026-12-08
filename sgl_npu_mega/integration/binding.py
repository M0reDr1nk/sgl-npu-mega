"""Host binding. A model supplies its own accept, shape check, and runtime builder."""

import logging
import os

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
from .env import env_int
from .policy import (
    ModelConstraints,
    draft_mode,
    greedy,
    linear_config_failures,
    mk_draft_enabled,
    window_fits,
)
from .routing import TargetRoute, agree_target_route, all_admit

logger = logging.getLogger(__name__)

__all__ = [
    "Binding",
    "TargetRoute",
    "agree_target_route",
    "all_admit",
    "open_role",
    "replicated_target_decline",
]


def replicated_target_decline(
    batch,
    rows,
    capture,
    *,
    max_window: int | None = None,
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
        constraints: ModelConstraints,
    ):
        self.role, self.mode, self.steps = role, mode, steps
        self.bridge = bridge
        self.pd_decode = pd_decode
        self.constraints = constraints
        # replicated (default for non-PD): skip per-step CPU gloo votes because
        # scheduler batches and captured graph availability are replicated across
        # TP ranks. auto: skip only replicated HOST declines. always: vote every
        # step (forced when PD decode is enabled).
        requested_vote = os.getenv("SGLANG_NPU_MK_TP_VOTE")
        if pd_decode:
            if requested_vote is not None:
                logger.warning(
                    "SGLANG_NPU_MK_TP_VOTE=%r is ignored: PD decode forces 'always'",
                    requested_vote,
                )
            self.vote_mode = "always"
        else:
            self.vote_mode = requested_vote if requested_vote is not None else "replicated"
        if self.vote_mode not in ("auto", "always", "replicated"):
            raise ValueError(
                "SGLANG_NPU_MK_TP_VOTE must be auto, always or replicated"
            )
        self.shape_ok = shape_ok
        self._build_runtime = build_runtime
        self.hits = set()
        # Debug-only route audit; never enable during timing runs.
        self.audit = os.getenv("MK_AUDIT_DIR")
        self.counters = {}
        # Debug-only per-dispatch counter; 0 keeps hot-path work at one dict update.
        self.dispatch_counts = {}
        raw_log_every = os.getenv("MK_DISPATCH_LOG_EVERY") or "0"
        try:
            self.dispatch_log_every = env_int(
                "MK_DISPATCH_LOG_EVERY", default=0, minimum=0, strict=True
            )
        except ValueError:
            raise ValueError(
                "MK_DISPATCH_LOG_EVERY must be a non-negative "
                f"integer, got {raw_log_every!r}"
            ) from None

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
        # .graph_backend imports this module at top level, so this cannot move up.
        from .graph_backend import MegaGraphBackend

        if self.role == "nextn":
            worker = runner.eagle_worker
            if getattr(worker.draft_runtime, "npu_binding", None) is not self:
                worker.draft_runtime = self.draft_runtime(worker)
        return MegaGraphBackend(runner, self)

    def target_route(self, batch, *, generic_ready, short_ready, capture=False):
        """Return the local candidate for capture_one() or the selected replay route."""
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
                and self.bridge.supports_variant(
                    batch,
                    "target_verify" if mode.is_target_verify() else "target_decode",
                    TargetRoute.SHORT,
                    steps=self.steps,
                    capture=capture,
                )
            ):
                local = TargetRoute.SHORT
        if capture:
            # capture_one() votes on this candidate across all TP ranks.
            return local
        if (
            self.vote_mode != "always"
            and local == TargetRoute.HOST
            and replicated_target_decline(
                batch, rows, capture=False, max_window=self.constraints.max_window
            )
        ):
            return TargetRoute.HOST
        if self.vote_mode == "replicated":
            route = local
        else:
            route = agree_target_route(local)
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
    constraints: ModelConstraints,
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
    uses_mk_graph = role == "target" or (role == "nextn" and mode == "decode_loop")
    if uses_mk_graph and getattr(cfg, "enable_memory_saver", False):
        return decline(
            "MK graph replay is disabled with --enable-memory-saver",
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
