"""GLM-5.3-Flash host model admission checks, shape validation, and bridge objects."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import logging

from sgl_npu_mega.integration.policy import draft_mode
from sgl_npu_mega.layers.mtp_decoder import MtpInputProjection as DraftProjection

from .glm53_flash_cache import validate_kv, validate_target_pool
from .glm53_flash_compat import standard_cann_status
from .glm53_flash_model_args import native_serving_config
from .glm53_flash_embedding import ReplicatedEmbedding
from .glm53_flash_target_logits import validate_target_logits

logger = logging.getLogger(__name__)

def target_shape_ok(batch, steps: int) -> bool:
    """Return valid Target replay width: non-MTP Decode (steps=0) or Verify (steps+1)."""
    mode = batch.forward_mode
    numel, size = batch.input_ids.numel(), batch.batch_size
    if size < 1 or getattr(batch, "ragged_verify_layout", None) is not None:
        return False
    if mode.is_decode():
        return steps == 0 and batch.spec_info is None and numel == size
    return mode.is_target_verify() and steps > 0 and numel == size * (steps + 1)


class _FlashBridge:
    def binding_layout(self, runtime):
        return {"role": runtime.role, "admitted": True, "cann_status": standard_cann_status()}

    def can_use_short_context(self, batch, mode, *, steps, capture=False, seq_lens=None):
        return False


@dataclass
class Glm53FlashTargetBridge(_FlashBridge):
    """Target bridge handle passed between ``open_role`` and ``build_runtime``."""

    model: object
    decode_mode: bool
    width: int

    def supports_batch_layout(self, batch, mode, *, steps, capture=False) -> bool:
        del capture
        expected = "target_decode" if self.decode_mode else "target_verify"
        return mode == expected and steps + 1 == self.width and target_shape_ok(batch, steps)

    def graph_strategy(self, runner, binding):
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner

        if type(runner) is not DecodeCudaGraphRunner:
            return None
        from .glm53_flash_target_graph import Glm53FlashVerifyGraphStrategy

        return Glm53FlashVerifyGraphStrategy(binding)

    @contextmanager
    def stage_capture_batch(self, batch, *, mode, steps, borrow_kv):
        # VerifyGraphBindings owns the host's persistent runner slots.
        from .glm53_flash_session import current_verify_graph_bindings

        token = current_verify_graph_bindings.set(batch)
        try:
            yield batch
        finally:
            current_verify_graph_bindings.reset(token)

    def make_capture_recorder(self, runtime, batch, *, mode, variant, steps):
        return partial(runtime.mega_model.forward, batch, use_vocab_shard=batch.use_vocab_shard)

    def replay(self, unit, batch, *, mode, variant, steps, shape_key, copy_output):
        from .glm53_flash_target_graph import replay_target

        return replay_target(unit, batch, shape_key, copy_output)


@dataclass
class DraftCapture:
    runner: object
    batch: object
    suffix_device: object = None
    tuning_enabled: bool = False
    step_plan: object = None
    step_recorder: object = None


@dataclass
class Glm53FlashNextNBridge(_FlashBridge):
    """NextN Draft bridge handle passed between ``open_role`` and ``build_runtime``."""

    model: object
    projection: DraftProjection

    def supports_batch_layout(self, batch, mode, *, steps, capture=False) -> bool:
        # Only replicated conditions here. The step planner validates local tensor views.
        return (
            mode in ("draft_decode_step", "draft_decode") and 2 <= steps <= 7
            and not getattr(batch, "num_padding", 0)
        )

    def graph_strategy(self, runner, binding):
        from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner

        if type(runner) is not EAGLEDraftCudaGraphRunner or binding.steps == 1:
            return None
        if binding.draft_mode == "stepwise":
            from .glm53_flash_mtp_runtime import Glm53FlashDraftStepStrategy

            return Glm53FlashDraftStepStrategy(self.projection, binding)
        if binding.draft_mode == "fused":
            from .glm53_flash_mtp_runtime import Glm53FlashDraftDecodeStrategy

            return Glm53FlashDraftDecodeStrategy(self.projection, binding)
        return None

    @staticmethod
    @contextmanager
    def stage_capture_batch(batch, *, mode, steps, borrow_kv):
        from .glm53_flash_mtp_runtime import _draft_capture_scope

        with _draft_capture_scope(batch.suffix_device):
            yield batch

    def make_capture_recorder(self, runtime, batch, *, mode, variant, steps):
        from .glm53_flash_mtp_runtime import Glm53FlashDraftSuffixSession

        worker = batch.runner.eagle_worker
        if mode == "draft_decode_step":
            return partial(batch.step_recorder, worker, batch.batch, batch.step_plan)
        return partial(
            Glm53FlashDraftSuffixSession.capture_native_carried,
            worker, batch.batch, self.projection, runner=batch.runner, tuning_enabled=batch.tuning_enabled,
        )

    def replay(self, unit, batch, *, mode, variant, steps, shape_key, copy_output):
        from .glm53_flash_mtp_runtime import replay_draft

        return replay_draft(unit, batch, mode=mode, steps=steps, copy_output=copy_output)


def _accept_nextn(model, pool) -> tuple[list[str], Glm53FlashNextNBridge | None]:
    selected_mode = draft_mode()
    if selected_mode not in ("fused", "stepwise"):
        return [f"Unsupported GLM-5.3-Flash Draft mode: {selected_mode}"], None
    inner = getattr(model, "model", None)
    if inner is None:
        return ["SGLang model is missing inner model.model"], None
    if not callable(getattr(inner, "_project_with_target_hidden", None)):
        return ["missing Native NextN projection entry"], None
    try:
        if pool is None or getattr(pool, "dsa_kv_cache_store_fp8", False):
            raise ValueError("NextN requires a BF16 KV pool")
        # Both logical 512-token pages and DSA-compressed 128-token physical pages are valid.
        validate_kv(pool, inner.decoder.self_attn.layer_id)
        ReplicatedEmbedding(getattr(inner, "embed_tokens", None))
        projection = DraftProjection(inner)
    except (AttributeError, ImportError, LookupError, TypeError, ValueError) as exc:
        return [f"NextN layout declined: {exc}"], None
    return [], Glm53FlashNextNBridge(
        model=model,
        projection=projection,
    )


def _accept_target(model, pool, *, steps: int) -> tuple[list[str], Glm53FlashTargetBridge | None]:
    inner = getattr(model, "model", None)
    if inner is None:
        return ["SGLang model is missing inner model.model"], None
    decode_mode = steps <= 0
    from .glm53_flash_adapter import has_compatible_mx_projection, validate_target_weights

    try:
        config = native_serving_config(inner.config)
        validate_target_pool(pool, config.full_attention_layer_ids)
        ReplicatedEmbedding(getattr(inner, "embed_tokens", None))
        validate_target_weights(model, config)
        validate_target_logits(model, config)
        from sglang.srt.layers.quantization.modelslim.schemes.modelslim_mxfp8 import ModelSlimMXFP8Scheme

        compatible = has_compatible_mx_projection(inner.layers, ModelSlimMXFP8Scheme)
    except (AttributeError, ImportError, LookupError, TypeError, ValueError) as exc:
        return [f"Target layout declined: {exc}"], None
    if not compatible:
        return ["Target has no compatible MXFP8 projection"], None
    try:
        logger.info("[sgl_npu_mega] GLM-5.3-Flash CANN runtime status: %s", standard_cann_status())
    except Exception:
        pass
    return [], Glm53FlashTargetBridge(model=model, decode_mode=decode_mode, width=1 if decode_mode else steps + 1)


def accept(model, pool, *, draft: bool, steps: int = 0):
    """Validate the host GLM-5.3-Flash model and build the role-specific bridge."""
    if draft:
        if steps == 1:
            return ["one-step Draft has no recurrent suffix to capture"], None
        return _accept_nextn(model, pool)
    return _accept_target(model, pool, steps=steps)
