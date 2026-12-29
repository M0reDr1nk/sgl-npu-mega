"""Host binding, serving admission and the model bridge contract."""

import logging
import os
from typing import Callable, ContextManager, Protocol

from sglang.kernels.plugin_kernels.npu.spec import Decline
from sglang.srt.environ import envs  # noqa: F401 -- kept for host/test stubs that patch binding.envs
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)

from .env import env_choice, env_int
from .pd_decode import install_handoff_hook
from .policy import (
    ModelConstraints,
    draft_mode,
    sampling_supported,
    mk_draft_enabled,
    serving_config_failures,
    window_fits,
)
from .routing import TargetRoute, agree_target_route, all_admit, check_tp_routing

logger = logging.getLogger(__name__)

__all__ = [
    "Binding",
    "ModelBridge",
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

    * every input here (forward mode, batch size, sampling, window_fits) is
      replicated, so all ranks compute the same verdict;
    * a True verdict implies target_route keeps local == HOST, because each
      True branch below also fails one condition of the GENERIC route.
    """
    mode = batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return True
    if batch.batch_size < 1:
        return True
    if not capture and not sampling_supported(batch):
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


def _assert_host_weights_intact(model, before, snapshot=_weight_storages):
    """Fail the install when the runtime moved or released a host weight.

    Weights are handed over zero-copy. The host model keeps serving eager
    prefill and its own NPU graphs from these addresses even when the
    MegaKernel capture is later rejected, so a released storage silently
    turns into recycled device memory and the native path reads garbage.
    """
    after = snapshot(model)
    damaged = [
        f"{name}: {state} -> {after.get(name, 'missing')}"
        for name, state in before.items()
        if after.get(name) != state
    ]
    if damaged:
        raise RuntimeError(
            "NPU megakernel runtime mutated host weight storage; the native "
            f"path would read freed memory: {damaged[:8]}"
        )


class ModelBridge(Protocol):
    """Required model operations.

    Layout checks (``supports_batch_layout`` / ``can_use_short_context``) must
    not write to the KV pool. ``stage_capture_batch`` may zero borrowed scratch
    KV pages while they are allocated for capture/warmup.
    """

    def supports_batch_layout(self, batch, mode, *, steps, capture=False) -> bool: ...

    def can_use_short_context(
        self, batch, mode, *, steps, capture=False, seq_lens=None
    ) -> bool:
        """Return False for models without a short-context variant."""
        ...

    def stage_capture_batch(
        self, batch, *, mode, steps, borrow_kv
    ) -> ContextManager[object | None]:
        """Keep scratch KV alive through recording and warmup."""
        ...

    def make_capture_recorder(
        self, runtime, batch, *, mode, variant, steps
    ) -> Callable[[], object] | None:
        """Stage model inputs and return a zero-argument recorder."""
        ...

    def replay(self, unit, batch, *, mode, variant, steps, shape_key, copy_output):
        """Return target logits output, fused draft tokens, or one step's hidden states."""
        ...


class Binding:
    """MegaKernel binding shared by Target and NextN roles.

    Holds admission constraints, TP vote mode, runtime construction and
    dispatch counters for one installed provider.
    """

    def __init__(
        self,
        role,
        draft_mode,
        steps,
        bridge: ModelBridge,
        pd_decode=False,
        *,
        build_runtime=None,
        constraints: ModelConstraints,
    ):
        self.role = role
        self.draft_mode = draft_mode
        self.steps = steps
        self.bridge = bridge
        self.pd_decode = pd_decode
        self.constraints = constraints
        # replicated (default for non-PD): skip per-step CPU gloo votes because
        # scheduler batches and captured graph availability are replicated across
        # TP ranks. auto: skip only replicated HOST declines. always: vote every
        # step (forced when PD decode is enabled).
        requested_vote = env_choice(
            "SGLANG_NPU_MK_TP_VOTE",
            default=None,
            choices=("auto", "always", "replicated"),
        )
        if pd_decode:
            if requested_vote is not None:
                logger.warning(
                    "SGLANG_NPU_MK_TP_VOTE=%r is ignored: PD decode forces 'always'",
                    requested_vote,
                )
            self.vote_mode = "always"
        else:
            self.vote_mode = requested_vote if requested_vote is not None else "replicated"
        self._build_runtime = build_runtime
        self.hits = set()
        # Debug-only binding audit; never enable during timing runs.
        self.audit = os.getenv("MK_AUDIT_DIR")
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

    @property
    def mode(self):
        """Host SGLang preflight contract alias for ``draft_mode``."""
        return self.draft_mode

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
        # Only build runs after SGLang has admitted the binding on every TP rank.
        check_tp_routing(vote_mode=self.vote_mode, pd_decode=self.pd_decode)
        if self._build_runtime is None:
            raise RuntimeError("NPU megakernel binding has no runtime builder")
        before = self._snapshot_weights(model)
        local_error = None
        local_exc = None
        try:
            self.runtime = self._build_runtime(model, draft=self.role == "nextn")
            self._finish_build(model, before)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            local_exc = exc
            local_error = f"{type(exc).__name__}: {exc}"
        # Coordinate build outcomes across TP ranks so a single-rank failure
        # (e.g. OOM) fails every rank cleanly instead of hanging peers.
        import torch.distributed as dist

        try:
            group = get_parallel().tp_group.cpu_group
            world = dist.get_world_size(group)
        except Exception:  # pylint: disable=broad-exception-caught
            group, world = None, 1
        if group is not None and world > 1:
            outcomes = [None] * world
            dist.all_gather_object(outcomes, local_error, group=group)
            if any(err is not None for err in outcomes):
                if local_exc is not None:
                    raise local_exc
                raise RuntimeError(
                    f"NPU megakernel build failed on a peer TP rank: {outcomes}"
                )
        elif local_exc is not None:
            raise local_exc

    _snapshot_weights = staticmethod(_weight_storages)

    def _finish_build(self, model, before):
        _assert_host_weights_intact(model, before, self._snapshot_weights)
        # In-place host updates cannot refresh the runtime's derived weights.
        if getattr(model, "_derived_weight_cache_error", None) is None:
            model._derived_weight_cache_error = (
                "Online weight updates are not supported with the Ascend NPU megakernel."
            )
        if self.audit:
            self._write_audit()

    def _write_audit(self):
        import json
        from pathlib import Path

        snapshot = getattr(self.bridge, "binding_layout", None)
        if snapshot is None:
            return

        directory = Path(self.audit) / f"tp{get_parallel().tp_rank}"
        directory.mkdir(exist_ok=True, parents=True)
        (directory / f"bind-{self.role}.json").write_text(
            json.dumps(snapshot(self.runtime), indent=2), encoding="utf-8"
        )

    def draft_runtime(self, worker):
        """Create the draft runtime wrapper, installing the PD handoff hook if needed."""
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
        from .graph_backend import MegaGraphBackend

        factory = getattr(type(self.bridge), "graph_strategy", None)
        strategy = None
        if factory is not None:
            strategy = factory(self.bridge, runner, self)
            if strategy is None:
                return None
        if self.role == "nextn":
            worker = runner.eagle_worker
            if getattr(worker.draft_runtime, "npu_binding", None) is not self:
                worker.draft_runtime = self.draft_runtime(worker)
        if strategy is not None:
            return MegaGraphBackend(runner, self, strategy=strategy)
        return MegaGraphBackend(runner, self)

    def target_route(self, batch, *, generic_ready, short_ready, capture=False, local_only=False):
        """Return the local candidate for capture_one() or the selected replay route."""
        mode = batch.forward_mode
        if not (mode.is_decode() or mode.is_target_verify()):
            return TargetRoute.HOST
        rows = batch.input_ids.numel()
        local = TargetRoute.HOST
        if (
            generic_ready
            and getattr(batch, "input_embeds", None) is None
            and (capture or sampling_supported(batch))
            and batch.batch_size > 0
            and (local_only or (batch.out_cache_loc is not None and batch.out_cache_loc.numel() == rows))
            and self.bridge.supports_batch_layout(
                batch, "target_verify" if mode.is_target_verify() else "target_decode",
                steps=self.steps, capture=capture
            )
            and window_fits(
                batch,
                rows // batch.batch_size,
                max_window=self.constraints.max_window,
            )
        ):
            local = TargetRoute.GENERIC
            if (
                short_ready
                and self.bridge.can_use_short_context(
                    batch,
                    "target_verify" if mode.is_target_verify() else "target_decode",
                    steps=self.steps,
                    capture=capture,
                    seq_lens=getattr(batch, "seq_lens_cpu", None),
                )
            ):
                local = TargetRoute.SHORT
        if capture or local_only:
            # Capture and strategies with additional local checks vote separately.
            return local
        if (
            self.vote_mode == "auto"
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
    build_runtime,
    constraints: ModelConstraints,
    binding_type=Binding,
):
    """Run the shared install gates, then let this model accept the weights."""
    def decline(reason, *, expected=False):
        return Decline(f"{role}: {reason}", expected=expected)

    configured_draft_mode = (
        "none" if role == "target" and cfg.speculative_algorithm is None else draft_mode()
    )
    reasons = []
    reasons.extend(serving_config_failures(cfg, constraints=constraints, role=role))
    if not runner.physical_slots:
        reasons.append("request ids are virtual")
    if reasons:
        return decline("; ".join(reasons))
    if role == "nextn" and not mk_draft_enabled():
        return decline(
            "MK does not run the draft model; set SGLANG_NPU_MK_DRAFT_DECODE=1",
            expected=True,
        )
    # Stepwise draft also needs the graph backend to install its dispatch.
    if getattr(cfg, "enable_memory_saver", False):
        return decline(
            "MK graph replay is disabled with --enable-memory-saver",
            expected=True,
        )
    model_reasons, bridge = accept(
        runner.model, runner.token_to_kv_pool, draft=role == "nextn"
    )
    if model_reasons:
        return decline("; ".join(model_reasons))

    return binding_type(
        role,
        configured_draft_mode,
        cfg.speculative_num_steps or 0,
        bridge,
        pd_decode=cfg.disaggregation_mode == "decode",
        build_runtime=build_runtime,
        constraints=constraints,
    )
