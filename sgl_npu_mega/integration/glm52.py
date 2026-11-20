import logging
import os

from sglang.kernels.plugin_kernels.npu.spec import MegakernelSpec

from sglang.srt.kernel_plugins.npu.admission import all_admit

from .policy import blockrt_owns_graphs, draft_mode, greedy, linear_config, window_fits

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

    def run_target(self, batch):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        verify = batch.forward_mode.is_target_verify()
        build = self.bridge.build_target_verify if verify else self.bridge.build
        info, ids, positions = build(batch, batch.input_ids, batch.positions)
        result = self.target(info, ids, positions, None, None)
        logits = getattr(result, "next_token_logits", result)
        # BlockRT reuses graph output buffers. The overlap worker owns these copies.
        hidden = self.runtime.last_hidden_states.clone() if verify else None
        return LogitsProcessorOutput(
            next_token_logits=logits.clone(), hidden_states=hidden
        )

    def supports_decode(self, batch, forward_batch, hot_token_id):
        from .draft import can_decode

        return can_decode(self, batch, forward_batch, hot_token_id)

    def supports_extend(self, batch, result, hot_token_id):
        from .draft import can_fuse

        return can_fuse(self, batch, result, hot_token_id)

    def covers(self, phase, batch):
        # BlockRT can build on a cache miss for every model-admitted shape.
        return True

    def execute_decode(self, io):
        return self.suffix(
            forward_batch=io.forward_batch,
            input_ids=io.input_ids,
            positions=io.positions,
            previous_hidden_states=io.previous_hidden_states,
            per_step_out_cache_loc=io.per_step_out_cache_loc,
            num_forward_steps=self.steps - 1,
        ).token_ids

    def execute_extend(self, io):
        from sglang.kernels.plugin_kernels.npu.spec import DraftExtendOutput

        result = self.fused(io.forward_batch, io.select_index)
        return DraftExtendOutput(result.token_ids, result.first_hidden_states)

    def target_supported(self, batch, embeds, proxy):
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
        if supported:
            self.hit("target_verify" if mode.is_target_verify() else "target_decode")
        else:
            self.hit("host_verify" if mode.is_target_verify() else "host_decode")
        return supported

    def target(self, *args):
        self.record("target", (args[0],))
        return self.runtime.forward(*args)

    def suffix(
        self,
        *,
        forward_batch,
        input_ids,
        positions,
        previous_hidden_states,
        per_step_out_cache_loc,
        num_forward_steps,
    ):
        if num_forward_steps != self.steps - 1:
            raise ValueError("Suffix must contain N-1 forwards")
        first, later = self.bridge.suffix(
            forward_batch,
            input_ids,
            positions,
            previous_hidden_states,
            per_step_out_cache_loc,
        )
        self.record("suffix", (first[1], *later))
        self.hit("decode_loop")
        return self.runtime.forward_mtp_sequence(
            first[0], first[1], first[2], first[3], first[4], num_forward_steps, later
        )

    def fused(self, batch, select):
        first, stable_select, later = self.bridge.fused(batch, select, self.steps)
        self.record("fused", (first[1], *later), stable_select)
        self.hit("fused_extend")
        return self.runtime.forward_mtp_fused_extend(
            first_batch_info=first[1],
            input_ids=first[2],
            positions=first[3],
            target_hidden_states=first[4],
            token_indices_to_sample=stable_select,
            num_spec_steps=self.steps,
            next_batch_infos=later,
        )


def prepare(runner, cfg, role):
    from sglang.srt.environ import envs

    mode = draft_mode()
    if (
        not blockrt_owns_graphs(cfg)
        or not linear_config(cfg)
        or not runner.physical_slots
        or envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get()
    ):
        return None
    if role == "nextn" and (
        mode == "native"
        or (mode == "fused_extend" and cfg.disaggregation_mode != "null")
    ):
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
