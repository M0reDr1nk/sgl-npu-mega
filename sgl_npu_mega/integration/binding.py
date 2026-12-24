"""Host binding, serving admission and the model bridge contract."""

import logging
import os
from typing import Callable, ContextManager, Protocol

from sglang.kernels.plugin_kernels.npu.spec import Decline
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)

from .env import env_int
from .pd_decode import install_handoff_hook
from .policy import (
    ModelConstraints,
    draft_mode,
    is_plain_greedy,
    mk_draft_enabled,
    serving_config_failures,
    window_fits,
)
from .routing import TargetRoute, agree_target_route, all_admit, check_tp_routing

logger = logging.getLogger(__name__)


def _current_rank() -> int:
    try:
        return int(get_parallel().tp_rank)
    except Exception:
        import torch.distributed as dist

        return int(dist.get_rank()) if dist.is_available() and dist.is_initialized() else 0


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
    if not capture and not is_plain_greedy(batch):
        return True
    return not window_fits(batch, rows // batch.batch_size, max_window=max_window)


def _weight_storages(model):
    """Include registered buffers omitted from checkpoints as well as host weights."""
    tensors = dict(model.state_dict(keep_vars=True))
    if callable(getattr(model, "named_buffers", None)):
        tensors.update(model.named_buffers(remove_duplicate=False))
    return {
        name: (
            tensor.untyped_storage().data_ptr(),
            tensor.untyped_storage().nbytes(),
        )
        for name, tensor in tensors.items()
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
    """Required model operations. Layout checks must not write to the KV pool."""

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
    def mode(self) -> str:
        """SGLang reads this field when comparing preflight signatures across TP."""
        return self.draft_mode

    def hit(self, route, *, shape=None):
        """Count and log dispatches for one route."""
        counts = self.dispatch_counts
        counts[route] = counts.get(route, 0) + 1
        periodic = self.dispatch_log_every and sum(counts.values()) % self.dispatch_log_every == 0
        if not periodic and route in self.hits:
            return
        rank = _current_rank()
        if periodic:
            logger.info("Ascend MK dispatch counts rank=%s %s", rank, dict(counts))
        if route not in self.hits:
            self.hits.add(route)
            if shape is None:
                logger.info("Ascend MK dispatch=%s N=%s rank=%s", route, self.steps, rank)
            else:
                logger.info("Ascend MK dispatch=%s shape=%s N=%s rank=%s", route, shape, self.steps, rank)

    def build(self, model):
        """Build the MegaKernel runtime and verify host weight storage stayed intact."""
        # Only build runs after SGLang has admitted the binding on every TP rank.
        check_tp_routing(vote_mode=self.vote_mode, pd_decode=self.pd_decode)
        if self._build_runtime is None:
            raise RuntimeError("NPU megakernel binding has no runtime builder")
        before = _weight_storages(model)
        missing = object()
        previous_error = getattr(model, "_derived_weight_cache_error", missing)
        installed_error = False
        self.runtime = self._build_runtime(model, draft=self.role == "nextn")
        try:
            _assert_host_weights_intact(model, before)
            # In-place host updates cannot refresh the runtime's derived weights.
            if previous_error is missing or previous_error is None:
                model._derived_weight_cache_error = (
                    "Online weight updates are not supported with the Ascend NPU megakernel."
                )
                installed_error = True
            if self.audit:
                self._write_audit()
        except Exception:
            self.runtime = None
            if installed_error:
                if previous_error is missing:
                    del model._derived_weight_cache_error
                else:
                    model._derived_weight_cache_error = previous_error
            raise

    def _write_audit(self):
        import json
        from pathlib import Path

        snapshot = getattr(self.bridge, "binding_layout", None)
        if snapshot is None:
            return

        try:
            report = snapshot(self.runtime)
            directory = Path(self.audit) / f"tp{_current_rank()}"
            directory.mkdir(exist_ok=True, parents=True)
            (directory / f"bind-{self.role}.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
        except Exception:
            logger.exception("[sgl_npu_mega] binding audit failed")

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
            else (EAGLEDraftCudaGraphRunner, DecodeCudaGraphRunner)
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
        if self.role == "nextn" and isinstance(runner, EAGLEDraftCudaGraphRunner):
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
            and (capture or is_plain_greedy(batch))
            and batch.batch_size > 0
            and batch.out_cache_loc is not None
            and batch.out_cache_loc.numel() == rows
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
):
    """Run the shared install gates, then let this model accept the weights."""
    def decline(reason, *, expected=False):
        return Decline(f"{role}: {reason}", expected=expected)

    configured_draft_mode = draft_mode()
    reasons = []
    # The host treats a missing graph config as the full backend.
    graph_config = getattr(cfg, "cuda_graph_config", None)
    backend = "full" if graph_config is None else graph_config.decode.backend
    if backend != "full":
        reasons.append(f"decode.backend={backend!r}, expected 'full'")
    reasons.extend(serving_config_failures(cfg, constraints=constraints))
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

    return Binding(
        role,
        configured_draft_mode,
        cfg.speculative_num_steps or 0,
        bridge,
        pd_decode=cfg.disaggregation_mode == "decode",
        build_runtime=build_runtime,
        constraints=constraints,
    )
