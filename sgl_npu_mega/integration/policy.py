"""Serving admission policy and native-capture gating for the MegaKernel plugin."""

from dataclasses import dataclass
import os
import warnings
from functools import lru_cache


@dataclass(frozen=True)
class ModelConstraints:
    """Per-model serving admission constraints checked by integration.policy."""

    page_size: int = 128
    kv_cache_dtype: str = "fp8_e4m3"
    tp_size: int = 8
    max_window: int | None = None


DEFAULT_MODEL_CONSTRAINTS = ModelConstraints()

def open_native_capture():
    """Create a MegaCapture for native tiles, rejecting non-static/A5 setups."""
    import torch
    from blade.graph.capture import MegaCapture, UnsupportedNativeCapture
    from blade.graph.compile.scheduling import SCHEDULING_MODE
    from sgl_npu_mega.operators.native import TORCH_CAPTURE

    if SCHEDULING_MODE != "static" or not torch.npu.get_device_name().startswith("Ascend950"):
        raise UnsupportedNativeCapture("Native tiles require static scheduling on Ascend950")
    return MegaCapture(native_ops=TORCH_CAPTURE)


# Deprecated alias kept for one release cycle.
open_glm_capture = open_native_capture


@lru_cache(None)
def draft_mode():
    """Return the configured draft mode: ``decode_loop`` (fused) or ``native``."""
    for name in ("MK_FUSED_DRAFT", "SGLANG_ASCEND_DRAFT_MODE"):
        if name in os.environ:
            raise ValueError(
                f"{name} is retired; use SGLANG_NPU_FUSE_DRAFT_DECODE=0 or 1"
            )
    value = os.getenv("SGLANG_NPU_FUSE_DRAFT_DECODE", "0")
    if value not in ("0", "1"):
        raise ValueError("SGLANG_NPU_FUSE_DRAFT_DECODE must be 0 or 1")
    return "decode_loop" if value == "1" else "native"


@lru_cache(None)
def mk_draft_enabled():
    """Whether MK executes the draft model at all.

    Independent of :func:`draft_mode`, which only says whether the recurrent
    steps are fused into one graph. Unset follows the fusion switch so a
    deployment that only sets the legacy variable keeps its old behaviour.
    """
    value = os.getenv("SGLANG_NPU_MK_DRAFT_DECODE")
    if value is None:
        return os.getenv("SGLANG_NPU_FUSE_DRAFT_DECODE", "0") == "1"
    if value not in ("0", "1"):
        raise ValueError("SGLANG_NPU_MK_DRAFT_DECODE must be 0 or 1")
    if value == "0" and os.getenv("SGLANG_NPU_FUSE_DRAFT_DECODE", "0") == "1":
        raise ValueError(
            "SGLANG_NPU_FUSE_DRAFT_DECODE=1 needs SGLANG_NPU_MK_DRAFT_DECODE=1: "
            "MK cannot fuse draft steps of a model it does not run"
        )
    return value == "1"


def stepwise_mk_draft():
    """MK runs each draft step, SGLang still drives the loop and the sampler."""
    return mk_draft_enabled() and draft_mode() == "native"


def linear_config_failures(
    args,
    *,
    constraints: ModelConstraints = DEFAULT_MODEL_CONSTRAINTS,
):
    """Every serving gate that rejects this process, in check order."""
    failures = []
    if args.device != "npu":
        failures.append(f"device={args.device!r}, expected 'npu'")
    if args.page_size != constraints.page_size:
        failures.append(
            f"page_size={args.page_size}, expected {constraints.page_size}"
        )
    if args.kv_cache_dtype != constraints.kv_cache_dtype:
        failures.append(
            f"kv_cache_dtype={args.kv_cache_dtype!r}, expected {constraints.kv_cache_dtype!r}"
        )
    if args.disaggregation_mode not in ("null", "decode"):
        failures.append(
            f"disaggregation_mode={args.disaggregation_mode!r}, expected 'null' or 'decode'"
        )
    if args.disable_overlap_schedule:
        failures.append("disable_overlap_schedule is set")
    for name in (
        "attn_dp_size",
        "dwdp_size",
        "pp_size",
        "dp_size",
        "ep_size",
        "attn_cp_size",
        "moe_dp_size",
        "dcp_size",
    ):
        value = getattr(args, name)
        if value != 1:
            failures.append(f"{name}={value}, expected 1")
    if args.tp_size != constraints.tp_size:
        failures.append(f"tp_size={args.tp_size}, expected {constraints.tp_size}")
    for name in (
        "enable_return_hidden_states",
        "enable_return_routed_experts",
        "enable_return_indexer_topk",
        "enable_hisparse",
        "enable_hierarchical_cache",
        "enable_watermark",
        "enable_lora",
        "enable_two_batch_overlap",
        "speculative_adaptive",
        "enable_multi_layer_eagle",
        "speculative_use_rejection_sampling",
    ):
        if getattr(args, name):
            failures.append(f"{name} is enabled")
    if args.return_hidden_states_mode is not None:
        failures.append(
            f"return_hidden_states_mode={args.return_hidden_states_mode!r}"
        )
    algorithm = args.speculative_algorithm
    if algorithm is not None and not (
        algorithm in ("NEXTN", "EAGLE")
        and args.speculative_eagle_topk == 1
        and (args.speculative_num_steps or 0) > 1
        and args.speculative_num_draft_tokens == args.speculative_num_steps + 1
    ):
        failures.append(
            "speculative "
            f"algorithm={algorithm!r} topk={args.speculative_eagle_topk} "
            f"steps={args.speculative_num_steps} "
            f"draft_tokens={args.speculative_num_draft_tokens}"
        )
    return failures


def linear_config(
    args,
    *,
    constraints: ModelConstraints = DEFAULT_MODEL_CONSTRAINTS,
):
    """Return ``True`` when the linear layout passes the model's admission checks."""
    return not linear_config_failures(args, constraints=constraints)


def greedy(batch):
    """Return ``True`` when the batch is greedy-only and has no logit edits."""
    sampling = batch.sampling_info
    if (
        sampling is None
        or getattr(batch, "mm_input_embeds", None) is not None
        or getattr(batch, "replace_embeds", None) is not None
        or batch.return_logprob
        or getattr(batch, "has_grammar", False)
    ):
        return False

    facts = getattr(sampling, "facts", None)
    if facts is not None:
        return (
            facts.all_greedy
            and not facts.edits_logits
            and sampling.sampling_mask_batch_indices is None
        )

    return (
        sampling.is_all_greedy
        and not any(getattr(sampling, "return_sampling_masks", None) or ())
        and not getattr(sampling, "grammars", None)
        and not getattr(sampling, "has_custom_logit_processor", False)
        and getattr(sampling, "logit_bias", None) is None
        and getattr(sampling, "acc_additive_penalties", None) is None
        and getattr(sampling, "acc_scaling_penalties", None) is None
        and not getattr(
            getattr(sampling, "penalizer_orchestrator", None), "is_required", False
        )
    )


def _round_pow2(value):
    return 1 << max(0, int(value) - 1).bit_length()


DEFAULT_PAGE_SIZE = 128
DEFAULT_CONTEXT_LENGTH = 0


@lru_cache(None)
def _warn_missing_server_args(reason: str) -> None:
    warnings.warn(
        "SGLang global server args are unavailable "
        f"({reason}); falling back to page_size={DEFAULT_PAGE_SIZE}, "
        f"context_length={DEFAULT_CONTEXT_LENGTH}. Set "
        "SGLANG_NPU_MK_PAGE_SLOTS to choose the page-table width explicitly.",
        RuntimeWarning,
        stacklevel=4,
    )


# Last geometry read from a live server. A failed read must not be stored:
# page_slots() is consulted before set_server_args() during import and tests,
# and caching that fallback permanently pins every graph to 128 pages.
_resolved_geometry: tuple[int, int] | None = None  # pylint: disable=invalid-name


def _slots_for(page: int, context: int) -> int:
    if context <= 0 or page <= 0:
        return DEFAULT_PAGE_SIZE
    return max(DEFAULT_PAGE_SIZE, _round_pow2(-(-context // page)))


def _read_server_args():
    from sglang.srt.runtime_context import get_server_args

    return get_server_args()


def _server_geometry() -> tuple[int, int] | None:
    """Return ``(page_slots, page_size)`` from server args.

    A missing server is not cached. Once a live read succeeds, that geometry is
    cached so hot-path calls (e.g. ``window_fits`` per decode step) do not
    re-query SGLang on every step.
    """
    global _resolved_geometry
    if _resolved_geometry is not None:
        return _resolved_geometry
    try:
        args = _read_server_args()
        if args is None:
            raise RuntimeError("Global server args is None")
    except Exception as exc:  # not initialized, older SGLang, or import failure
        _warn_missing_server_args(str(exc))
        return None
    page = int(getattr(args, "page_size", DEFAULT_PAGE_SIZE) or DEFAULT_PAGE_SIZE)
    context = int(getattr(args, "context_length", DEFAULT_CONTEXT_LENGTH) or 0)
    _resolved_geometry = (
        _slots_for(page, context),
        page if page > 0 else DEFAULT_PAGE_SIZE,
    )
    return _resolved_geometry


def _reset_page_geometry_cache() -> None:
    global _resolved_geometry
    _resolved_geometry = None
    _warn_missing_server_args.cache_clear()


def _override_page_slots() -> int | None:
    override = os.getenv("SGLANG_NPU_MK_PAGE_SLOTS")
    if not override:
        return None
    value = int(override)
    if value <= 0 or value & (value - 1):
        raise ValueError("SGLANG_NPU_MK_PAGE_SLOTS must be a positive power of two")
    return value


def page_slots():
    """Block-table width the MK graphs are built with, in pages.

    Every captured graph carries a fixed-width page table, so the reachable
    context is ``page_slots() * page_size``.  The default follows the server's
    context length (rounded up to a power of two, which the staging kernel's
    ``tl.arange`` needs); ``SGLANG_NPU_MK_PAGE_SLOTS`` overrides it for
    experiments.  Without server args the defaults above are used and a
    ``RuntimeWarning`` is emitted once.  That fallback is not cached.
    """
    override = _override_page_slots()
    if override is not None:
        return override
    geometry = _server_geometry()
    if geometry is None:
        return DEFAULT_PAGE_SIZE
    return geometry[0]


def window_fits(
    batch,
    ahead,
    *,
    positive=False,
    max_window: int | None = DEFAULT_MODEL_CONSTRAINTS.max_window,
):
    """Return ``True`` when every sequence fits the paged window after ``ahead`` tokens."""
    lengths = batch.seq_lens_cpu
    if lengths is None or len(lengths) == 0:
        return False
    if max_window is None:
        max_window = page_slots() * _page_size()
    return all(
        int(positive) <= int(length) and int(length) + ahead <= max_window
        for length in lengths
    )


def _page_size():
    geometry = _server_geometry()
    if geometry is None:
        return DEFAULT_PAGE_SIZE
    return geometry[1]
