import logging
import os

from sglang.kernels.plugin_kernels.npu.spec import MegakernelSpec

from sglang.srt.kernel_plugins.npu.admission import all_admit

from .policy import draft_mode, greedy, linear_config_failures, window_fits

logger = logging.getLogger(__name__)


class Binding:
    def __init__(self, role, mode, steps, bridge, pd_decode=False):
        self.role, self.mode, self.steps = role, mode, steps
        self.bridge = bridge
        self.pd_decode = pd_decode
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
        from .weights import build_runtime

        self.runtime = build_runtime(model, draft=self.role == "nextn")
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
        supported = all_admit(
            embeds is None
            and proxy is None
            and (True if capture else greedy(batch))
            and batch.batch_size == 1
            and batch.out_cache_loc is not None
            and batch.out_cache_loc.numel() == batch.input_ids.numel()
            and (
                (
                    mode.is_decode()
                    and batch.spec_info is None
                    and batch.input_ids.numel() == 1
                )
                or (
                    mode.is_target_verify()
                    and batch.input_ids.numel() == self.steps + 1
                )
            )
            and window_fits(batch, batch.input_ids.numel())
        )
        if record:
            if supported:
                self.hit(
                    "target_verify" if mode.is_target_verify() else "target_decode"
                )
            else:
                self.hit("host_verify" if mode.is_target_verify() else "host_decode")
        return supported


def prepare(runner, cfg, role, report=None):
    from sglang.srt.environ import envs

    if report is not None:
        report.decline_reason = None

    def decline(reason, *, level=logging.WARNING):
        if report is not None:
            report.decline_reason = f"{role}: {reason}"
        logger.log(level, "Ascend MK declined %s: %s", role, reason)
        return None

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
            level=logging.INFO,
        )
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool

    from .glm52_packed_handoff import Glm52PackedDecodeHandoff
    from .packed import NextNHandoff

    model, pool = runner.model, runner.token_to_kv_pool
    reasons = []
    model_type = getattr(model.config, "model_type", None)
    if model_type != "glm_moe_dsa":
        reasons.append(f"model_type={model_type!r}, expected 'glm_moe_dsa'")
    quant_name = None if model.quant_config is None else model.quant_config.get_name()
    if quant_name != "modelslim":
        reasons.append(f"quant={quant_name!r}, expected 'modelslim'")
    if reasons:
        return decline("; ".join(reasons))
    reasons = []
    if not isinstance(pool, NPUMLATokenToKVPool):
        reasons.append(f"kv pool is {type(pool).__name__}, expected NPUMLATokenToKVPool")
    else:
        if pool.page_size != 128:
            reasons.append(f"page_size={pool.page_size}, expected 128")
        if pool.post_capture_active:
            reasons.append("kv pool post_capture_active")
    if reasons:
        return decline("; ".join(reasons))
    dims = {
        "hidden_size": 6144,
        "kv_lora_rank": 512,
        "q_lora_rank": 2048,
        "qk_rope_head_dim": 64,
        "index_head_dim": 128,
        "vocab_size": 154880,
    }
    mismatched = [
        f"{name}={getattr(model.config, name, None)!r}, expected {size}"
        for name, size in dims.items()
        if getattr(model.config, name, None) != size
    ]
    if mismatched:
        return decline("; ".join(mismatched))
    # The model binds the host table and indexes it with global token IDs.
    if model.model.embed_tokens.weight.shape != (
        model.config.vocab_size,
        model.config.hidden_size,
    ):
        return decline(
            "input embeddings are not replicated; set SGLANG_ENABLE_EMBED_REPLICATION=1"
        )
    draft = role == "nextn"
    if draft and getattr(model.config, "num_nextn_predict_layers", 0) != 1:
        return decline(
            "num_nextn_predict_layers="
            f"{getattr(model.config, 'num_nextn_predict_layers', 0)}, expected 1"
        )
    bridge = NextNHandoff(model) if draft else Glm52PackedDecodeHandoff(model)
    try:
        bridge._validate_pool(pool, 1 if draft else model.config.num_hidden_layers)
        bridge._indexer_rope_cache(bridge._get_first_attention())
        bridge._get_shared_cache(pool)
    except (AttributeError, RuntimeError) as exc:
        return decline(f"pool check failed: {exc}")

    return Binding(
        role,
        mode,
        cfg.speculative_num_steps,
        bridge,
        pd_decode=cfg.disaggregation_mode == "decode",
    )


def prepare_target(runner, cfg):
    return prepare(runner, cfg, "target", prepare_target)


def prepare_nextn(runner, cfg):
    return prepare(runner, cfg, "nextn", prepare_nextn)


TARGET = MegakernelSpec("target", prepare_target)
NEXTN = MegakernelSpec("nextn", prepare_nextn)
