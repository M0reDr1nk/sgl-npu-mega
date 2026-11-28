"""Host binding. A model supplies its own accept, shape check, and runtime builder."""

import logging
import os

from sglang.kernels.plugin_kernels.npu.spec import Decline

from sglang.srt.kernel_plugins.npu.admission import all_admit

from .policy import draft_mode, greedy, linear_config_failures, window_fits

logger = logging.getLogger(__name__)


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
    ):
        self.role, self.mode, self.steps = role, mode, steps
        self.bridge = bridge
        self.pd_decode = pd_decode
        self.shape_ok = shape_ok
        self._build_runtime = build_runtime
        self.hits = set()
        self.audit = os.getenv("SGLANG_ASCEND_AUDIT_DIR")
        self.counters = {}

    def record(self, route, infos, select=None):
        if self.audit:
            from sgl_npu_mega.integration.audit import write_metadata

            write_metadata(self, route, infos, select)

    def hit(self, route):
        if route not in self.hits:
            from sglang.srt.runtime_context import get_parallel

            self.hits.add(route)
            logger.info(
                "Ascend MK dispatch=%s N=%s rank=%s",
                route,
                self.steps,
                get_parallel().tp_rank,
            )

    def build(self, model):
        if self._build_runtime is None:
            raise RuntimeError("NPU megakernel binding has no runtime builder")
        before = _weight_storages(model)
        self.runtime = self._build_runtime(model, draft=self.role == "nextn")
        _assert_host_weights_intact(model, before)
        if self.audit:
            from sgl_npu_mega.integration.audit import write_binding

            write_binding(self, model)

    def supports_decode(self, batch, forward_batch, hot_token_id):
        from .draft import can_decode

        return can_decode(self, batch, forward_batch, hot_token_id)

    def graph_backend(self, runner, enable_memory_saver):
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )
        from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
            EAGLEDraftCudaGraphRunner,
        )

        expected = (
            DecodeCudaGraphRunner
            if self.role == "target"
            else EAGLEDraftCudaGraphRunner
        )
        if type(runner) is not expected or enable_memory_saver:
            return None
        from .graph_backend import MegaGraphBackend

        return MegaGraphBackend(runner, self)

    def target_supported(self, batch, embeds, proxy, *, record=True, capture=False):
        """Batch predicate shared by capture and replay.

        ``record`` only controls the hit counter. Capture passes False so a
        capture-time check is not counted as a replay. The capture batch has
        no ``sampling_info``, so greedy is checked only at replay.
        """
        mode = batch.forward_mode
        if not (mode.is_decode() or mode.is_target_verify()):
            return False
        if self.shape_ok is None:
            raise RuntimeError("NPU megakernel binding has no shape check")
        rows = batch.input_ids.numel()
        lengths = batch.seq_lens_cpu
        short_verify = (
            mode.is_target_verify()
            and rows == 8
            and getattr(self.bridge, "short_verify", False)
        )
        short_window = not short_verify or capture or (
            lengths is not None
            and len(lengths) == 1
            and int(lengths[0]) + rows < 2048
        )
        supported = all_admit(
            embeds is None
            and proxy is None
            and (True if capture else greedy(batch))
            and batch.batch_size == 1
            and batch.out_cache_loc is not None
            and batch.out_cache_loc.numel() == batch.input_ids.numel()
            and self.shape_ok(batch, self.steps)
            and short_window
            and window_fits(batch, rows)
        )
        if record:
            if supported:
                self.hit(
                    "target_verify" if mode.is_target_verify() else "target_decode"
                )
            else:
                self.hit("host_verify" if mode.is_target_verify() else "host_decode")
        return supported


def open_role(runner, cfg, role, *, accept, shape_ok, build_runtime):
    """Run the shared install gates, then let this model accept the weights."""
    from sglang.srt.environ import envs

    def decline(reason, *, expected=False):
        level = logging.INFO if expected else logging.WARNING
        logger.log(level, "Ascend MK declined %s: %s", role, reason)
        return Decline(f"{role}: {reason}", expected=expected)

    mode = draft_mode()
    reasons = []
    # The host treats a missing graph config as the full backend.
    graph_config = getattr(cfg, "cuda_graph_config", None)
    backend = "full" if graph_config is None else graph_config.decode.backend
    if backend != "full":
        reasons.append(f"decode.backend={backend!r}, expected 'full'")
    reasons.extend(linear_config_failures(cfg))
    if not runner.physical_slots:
        reasons.append("request ids are virtual")
    if envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get():
        reasons.append("SGLANG_ENABLE_OVERLAP_PLAN_STREAM is enabled")
    if reasons:
        return decline("; ".join(reasons))
    if role == "nextn" and mode == "native":
        return decline(
            "draft mode is native; set SGLANG_NPU_FUSE_DRAFT_DECODE=1 to fuse it",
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
    )
