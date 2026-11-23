import logging
import os

from sglang.kernels.plugin_kernels.npu.spec import MegakernelSpec

from sglang.srt.kernel_plugins.npu.admission import all_admit

from .policy import draft_mode, greedy, linear_config, window_fits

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

    def target_supported(self, batch, embeds, proxy, *, record=True):
        """Batch predicate shared by capture and replay.

        ``record`` only controls the hit counter. Capture passes False so a
        capture-time check is not counted as a replay.
        """
        mode = batch.forward_mode
        if not (mode.is_decode() or mode.is_target_verify()):
            return False
        supported = all_admit(
            embeds is None
            and proxy is None
            and greedy(batch)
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


def prepare(runner, cfg, role):
    from sglang.srt.environ import envs

    mode = draft_mode()
    if (
        cfg.cuda_graph_config.decode.backend != "full"
        or not linear_config(cfg)
        or not runner.physical_slots
        or envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get()
    ):
        return None
    if role == "nextn" and mode == "native":
        return None
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool

    from .glm52_packed_handoff import Glm52PackedDecodeHandoff
    from .packed import NextNHandoff

    model, pool = runner.model, runner.token_to_kv_pool
    if (
        getattr(model.config, "model_type", None) != "glm_moe_dsa"
        or model.quant_config is None
        or model.quant_config.get_name() != "modelslim"
    ):
        return None
    if (
        not isinstance(pool, NPUMLATokenToKVPool)
        or pool.page_size != 128
        or pool.post_capture_active
    ):
        return None
    dims = {
        "hidden_size": 6144,
        "kv_lora_rank": 512,
        "q_lora_rank": 2048,
        "qk_rope_head_dim": 64,
        "index_head_dim": 128,
        "vocab_size": 154880,
    }
    if any(getattr(model.config, name, None) != size for name, size in dims.items()):
        return None
    # The model binds the host table and indexes it with global token IDs.
    if model.model.embed_tokens.weight.shape != (
        model.config.vocab_size,
        model.config.hidden_size,
    ):
        logger.warning(
            "Ascend MK requires replicated input embeddings (SGLANG_ENABLE_EMBED_REPLICATION=1)"
        )
        return None
    draft = role == "nextn"
    if draft and getattr(model.config, "num_nextn_predict_layers", 0) != 1:
        return None
    bridge = NextNHandoff(model) if draft else Glm52PackedDecodeHandoff(model)
    try:
        bridge._validate_pool(pool, 1 if draft else model.config.num_hidden_layers)
        bridge._indexer_rope_cache(bridge._get_first_attention())
        bridge._get_shared_cache(pool)
    except (AttributeError, RuntimeError) as exc:
        logger.warning("Ascend MK declined %s pool: %s", role, exc)
        return None

    return Binding(
        role,
        mode,
        cfg.speculative_num_steps,
        bridge,
        pd_decode=cfg.disaggregation_mode == "decode",
    )


def prepare_target(runner, cfg):
    return prepare(runner, cfg, "target")


def prepare_nextn(runner, cfg):
    return prepare(runner, cfg, "nextn")


TARGET = MegakernelSpec("target", prepare_target)
NEXTN = MegakernelSpec("nextn", prepare_nextn)
