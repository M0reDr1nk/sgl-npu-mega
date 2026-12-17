"""GLM-5.3-Flash checkpoint constraints, runtime bindings and SGLang admission."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import List, Optional

import torch
from torch.nn import functional as F

from sgl_npu_mega.integration.env import env_flag
from sgl_npu_mega.integration.policy import draft_mode
from sgl_npu_mega.layers.mtp_decoder import MtpInputProjection as DraftProjection
from sgl_npu_mega.layers.quant_linear import native_mx_linear_weights

from .cache import validate_kv, validate_target_pool
from .target_graph import validate_target_logits

logger = logging.getLogger(__name__)

# Align with GLM-5.3-Flash serving limits (BS=1..16, M=1..128).
MAX_SERVING_BATCH_SIZE: int = 16
MAX_VERIFY_TOKENS: int = 128

_NATIVE_FIELDS = (
    "num_hidden_layers", "hidden_size", "vocab_size", "n_routed_experts",
    "n_shared_experts", "num_experts_per_tok", "first_k_dense_replace",
    "moe_intermediate_size", "intermediate_size", "rms_norm_eps", "swiglu_limit",
    "num_attention_heads", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
    "qk_rope_head_dim", "v_head_dim", "mhc", "hc_mult", "hc_sinkhorn_iters",
    "hc_eps", "routed_scaling_factor", "scoring_func", "norm_topk_prob",
    "index_head_dim", "index_n_heads", "index_topk", "index_kpool",
    "index_kpool_compress",
)


class ModelArgsGLM5_3Flash:
    """Core GLM-5.3-Flash text-backbone architecture hyperparameters (matching config.json ``text_config``)."""

    num_hidden_layers: int = 45
    hidden_size: int = 4096
    vocab_size: int = 154880
    n_routed_experts: int = 288
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 3
    moe_intermediate_size: int = 2048
    intermediate_size: int = 12288
    rms_norm_eps: float = 1e-05
    swiglu_limit: float = 10.0
    num_attention_heads: int = 64
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 256
    qk_rope_head_dim: int = 0
    v_head_dim: int = 256
    mhc: bool = True
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-06
    routed_scaling_factor: float = 2.5
    scoring_func: str = "sigmoid"
    norm_topk_prob: bool = True
    index_head_dim: int = 128
    index_n_heads: int = 32
    index_topk: int = 2048
    index_kpool: int = 4
    index_kpool_compress: bool = True
    linear_num_heads: int = 64
    linear_head_dim: int = 128
    linear_conv_kernel_size: int = 4

    def __init__(self, *, num_hidden_layers: Optional[int] = None):
        if num_hidden_layers is not None:
            self.num_hidden_layers = num_hidden_layers
        n = self.num_hidden_layers
        self.layer_types: List[str] = [
            "deepseek_sparse_attention" if i % 4 == 3 else "linear_attention" for i in range(n)
        ]
        self.mlp_layer_types: List[str] = [
            "dense" if i < self.first_k_dense_replace else "sparse" for i in range(n)
        ]

    @property
    def linear_layer_ids(self) -> List[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def full_attention_layer_ids(self) -> List[int]:
        return [i for i, t in enumerate(self.layer_types) if t != "linear_attention"]


def validate_native_config(native, mk):
    """Validate that the host model configuration strictly matches the GLM-5.3-Flash MK contract."""
    def equal(field, actual, expected):
        if actual != expected:
            raise ValueError(f"Native/MK configuration mismatch: {field}: {actual!r}, expected {expected!r}")

    for name in _NATIVE_FIELDS:
        equal(name, getattr(native, name, None), getattr(mk, name))
    equal("KDA layer ids", list(getattr(native, "linear_layer_ids", ())), mk.linear_layer_ids)
    equal("MLA layer ids", list(getattr(native, "full_attention_layer_ids", ())), mk.full_attention_layer_ids)
    linear = getattr(native, "linear_attn_config", None) or {}
    equal("linear_attn_config.num_heads", linear.get("num_heads"), mk.linear_num_heads)
    equal("linear_attn_config.head_dim", linear.get("head_dim"), mk.linear_head_dim)
    equal("linear_attn_config.short_conv_kernel_size", linear.get("short_conv_kernel_size"), mk.linear_conv_kernel_size)
    for name in ("layer_types", "mlp_layer_types"):
        value = getattr(native, name, None)
        if value is not None:
            if name == "layer_types":
                value = ["deepseek_sparse_attention" if kind == "indexed_attention" else kind for kind in value]
            equal(name, list(value), getattr(mk, name))


def native_serving_config(native):
    depth = native.num_hidden_layers
    if not 4 <= depth <= 45:
        raise ValueError("shared GLM-5.3-Flash requires a 4- to 45-layer checkpoint")
    config = ModelArgsGLM5_3Flash(num_hidden_layers=depth)
    validate_native_config(native, config)
    # Legacy checkpoint metadata. Validate the schema without advertising runtime switches.
    for field in ("indexer_native_weight_rounding", "mxfp8_native_swiglu_rounding"):
        value = getattr(native, field, False)
        if not isinstance(value, bool):
            raise ValueError(f"{field} must be a boolean")
    return config


class ReplicatedEmbedding:
    """Borrow the full host table without a shard map or a TP reduction."""

    def __init__(self, embedding):
        weight = getattr(embedding, "weight", None)
        if (
            getattr(embedding, "tp_size", None) != 1 or not isinstance(weight, torch.Tensor)
            or weight.shape != (ModelArgsGLM5_3Flash.vocab_size, ModelArgsGLM5_3Flash.hidden_size)
            or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
            or getattr(embedding, "output_dtype", None) not in (None, torch.bfloat16)
            or type(getattr(embedding, "quant_method", None)).__name__ != "UnquantizedEmbeddingMethod"
        ):
            raise ValueError("require a replicated unquantized BF16 embedding, set SGLANG_ENABLE_EMBED_REPLICATION=1")
        self.weight = weight.detach()

    @property
    def borrowed(self):
        return (self.weight,)

    def __call__(self, tokens):
        if tokens.ndim == 1:
            return F.embedding(tokens, self.weight)
        return F.embedding(tokens.reshape(-1), self.weight).reshape(*tokens.shape, self.weight.shape[-1])


def has_compatible_mx_projection(layers, scheme_type) -> bool:
    """Return whether ``layers`` contains at least one MXFP8 linear projection compatible with MegaModel."""
    for layer in layers.modules():
        if not isinstance(getattr(layer, "scheme", None), scheme_type) or getattr(layer, "mxfp8_tp_padding", None):
            continue
        try:
            native_mx_linear_weights(layer)
        except (AttributeError, ValueError):
            continue
        return True
    return False


def target_head_weight(model):
    weight = model.lm_head.weight
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("GLM-5.3-Flash MegaModel requires contiguous BF16 lm_head.weight")
    return weight.detach()


def validate_target_weights(model, config):
    """Check all layers without constructing the runtime or preparing fused copies."""
    if target_head_weight(model).shape[1] != config.hidden_size:
        raise ValueError("incompatible lm_head width")
    layers = model.model.layers
    if len(layers) != config.num_hidden_layers:
        raise ValueError("incomplete target decoder")
    from .model import Glm53FlashDenseMLP, Glm53FlashKDA, Glm53FlashMhc, Glm53FlashMLA
    from .moe import Glm53FlashLocalMoE

    for i, layer in enumerate(layers):
        Glm53FlashMhc._extract_stage_weights(layer, "attn")
        Glm53FlashMhc._extract_stage_weights(layer, "ffn")
        if layer.is_linear_attn != (i in config.linear_layer_ids):
            raise ValueError(f"incompatible attention type at layer {i}")
        attention = Glm53FlashKDA if layer.is_linear_attn else Glm53FlashMLA
        attention.validate_weights(layer.self_attn, i)
        if layer.is_layer_sparse:
            Glm53FlashLocalMoE.validate_weights(layer.mlp)
        else:
            Glm53FlashDenseMLP(layer.mlp, layer_id=i)


class _HostWeights:
    """Keep the host storage set separate from runtime-owned fused weights."""

    def mark_host_owned_storages(self, pointers):
        self._host_owned_storages = frozenset(pointers)

    def bind_embedding(self, model):

        host = model.model.embed_tokens
        self.embedding = ReplicatedEmbedding(host)
        weight = self.embedding.weight
        if weight.data_ptr() != host.weight.data_ptr() or weight.untyped_storage().data_ptr() not in self._host_owned_storages:
            raise RuntimeError("GLM-5.3-Flash must borrow the host embedding")


class TargetBinding(_HostWeights):
    """GLM-5.3-Flash Target MegaModel runtime adapter (read-only host handover, zero host hooks)."""

    role = "target"

    def __init__(self, *, decode_mode: bool = False):
        self.decode_mode = decode_mode
        self.mega_model = None

    def build(self, model):
        from .model import Glm53FlashMegaModel

        # Build the standalone MegaModel read-only; host weights, buffers, and methods remain untouched.
        self.mega_model = Glm53FlashMegaModel.from_sglang_model(
            model,
            decode_mode=self.decode_mode,
        )


class NextNBinding(_HostWeights):
    """The bridge owns Draft projections. Binding.draft_runtime installs PD handoff."""

    role = "nextn"


def build_runtime(model, *, draft: bool, decode_mode: bool):
    from bladert.graph.native import load_native

    from sgl_npu_mega.paths import ensure_operator_home

    ensure_operator_home()
    load_native()
    runtime = NextNBinding() if draft else TargetBinding(decode_mode=decode_mode)
    runtime.mark_host_owned_storages(
        storage.data_ptr() for tensor in (*model.parameters(), *model.buffers())
        if (storage := tensor.untyped_storage()).nbytes()
    )
    runtime.bind_embedding(model)
    if not draft:
        runtime.build(model)
    return runtime


# Default OneShot ceiling outside the aligned TP8 Verify and Draft cases.
_P2P_MAX_BYTES = 192 * 1024
_P2P_TWOSHOT_MAX_BYTES = 2 * 1024 * 1024


def static_tuning_enabled() -> bool:
    """Return whether startup TP-coordinated static graph tuning is enabled."""
    return env_flag("SGLANG_GLM53_FLASH_MK_STATIC_TUNING", default=True, strict=True)


def verify_p2p_device(head, input_ids):
    """Select only the 192 KiB BF16 TP8 Verify reduction."""
    if (input_ids.device.type == "npu" and head.tp_size == 8
            and input_ids.numel() * head.weight.shape[-1] * 2 == _P2P_MAX_BYTES):
        return input_ids.device.index
    return None


def _oneshot_limit(suffix_device, verify_device):
    if verify_device is None and suffix_device is None:
        return _P2P_MAX_BYTES
    from sgl_npu_mega.operators.collectives.provider import _vector_core_count

    if verify_device is not None:
        # 98304 BF16 elements = 12 complete vectors per lane per rank.
        if _vector_core_count(verify_device) == 64 and _P2P_MAX_BYTES % (64 * 8 * 32) == 0:
            return 128 * 1024
    if suffix_device is not None:
        # The 128 KiB TP8 suffix divides evenly across 64 fixed lanes.
        if _vector_core_count(suffix_device) == 64:
            return 64 * 1024
    return _P2P_MAX_BYTES


def flash_p2p_policy(suffix_device=None, *, verify_device=None):
    """Apply GLM-5.3-Flash BF16 P2P OneShot/TwoShot payload ceilings during collective preflight."""
    from sgl_npu_mega.operators.collectives.provider import override_p2p_max_bytes

    return override_p2p_max_bytes(_oneshot_limit(suffix_device, verify_device), p2p_twoshot_max_bytes=_P2P_TWOSHOT_MAX_BYTES)


def use_flash_prepared_collectives(suffix_device=None, *, verify_device=None):
    """Pin P2P Vector lanes and apply GLM-5.3-Flash P2P byte ceilings for graph capture."""
    from sgl_npu_mega.operators.collectives.provider import use_prepared_collectives

    return use_prepared_collectives(
        p2p_fixed_lanes=True,
        p2p_max_bytes=_oneshot_limit(suffix_device, verify_device),
        p2p_twoshot_max_bytes=_P2P_TWOSHOT_MAX_BYTES,
    )


def standard_cann_status(toolkit_path: str | None = None) -> dict[str, object]:
    """Collect standard CANN compatibility status for startup diagnostics and audit reports."""
    if toolkit_path is None:
        from sgl_npu_mega.operators.native.toolkit import active_toolkit_root

        toolkit_path = active_toolkit_root()
    root = Path(toolkit_path).expanduser() if toolkit_path else None
    if root is None or not root.is_dir():
        return dict.fromkeys(("cann_root", "standard_cann_only", "clamped_gmm1_swiglu_supported",
                              "clamped_swiglu_mx_quant_supported", "fused_recurrent_kda_supported"))

    from sgl_npu_mega.operators.native.swiglu_mx_quant import supports_swiglu_mx_quant
    from sgl_npu_mega.operators.native.toolkit import toolkit_op_supports

    from .ops import _toolkit_supports_fused_recurrent_kda

    path = str(root)
    return {
        "cann_root": path,
        "standard_cann_only": True,
        "clamped_gmm1_swiglu_supported": toolkit_op_supports(
            path, "GroupedMatmulSwigluQuantV2", cfg_glob="aic-ascend950-ops-info-transformer.json",
            attrs=("swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias", "round_mode", "scale_alg", "dst_type_max"),
        ),
        "clamped_swiglu_mx_quant_supported": supports_swiglu_mx_quant(path),
        "fused_recurrent_kda_supported": _toolkit_supports_fused_recurrent_kda(path),
    }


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
        from .target_graph import Glm53FlashVerifyGraphStrategy

        return Glm53FlashVerifyGraphStrategy(binding)

    @contextmanager
    def stage_capture_batch(self, batch, *, mode, steps, borrow_kv):
        # VerifyGraphBindings owns the host's persistent runner slots.
        from .session import current_verify_graph_bindings

        token = current_verify_graph_bindings.set(batch)
        try:
            yield batch
        finally:
            current_verify_graph_bindings.reset(token)

    def make_capture_recorder(self, runtime, batch, *, mode, variant, steps):
        return partial(runtime.mega_model.forward, batch, use_vocab_shard=batch.use_vocab_shard)

    def replay(self, unit, batch, *, mode, variant, steps, shape_key, copy_output):
        from .target_graph import replay_target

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
            from .mtp_runtime import Glm53FlashDraftStepStrategy

            return Glm53FlashDraftStepStrategy(self.projection, binding)
        if binding.draft_mode == "fused":
            from .mtp_runtime import Glm53FlashDraftDecodeStrategy

            return Glm53FlashDraftDecodeStrategy(self.projection, binding)
        return None

    @staticmethod
    @contextmanager
    def stage_capture_batch(batch, *, mode, steps, borrow_kv):
        from .mtp_runtime import _draft_capture_scope

        with _draft_capture_scope(batch.suffix_device):
            yield batch

    def make_capture_recorder(self, runtime, batch, *, mode, variant, steps):
        from .mtp_runtime import Glm53FlashDraftSuffixSession

        worker = batch.runner.eagle_worker
        if mode == "draft_decode_step":
            return partial(batch.step_recorder, worker, batch.batch, batch.step_plan)
        return partial(
            Glm53FlashDraftSuffixSession.capture_native_carried,
            worker, batch.batch, self.projection, runner=batch.runner, tuning_enabled=batch.tuning_enabled,
        )

    def replay(self, unit, batch, *, mode, variant, steps, shape_key, copy_output):
        from .mtp_runtime import replay_draft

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
