"""Serving admission policy and native-capture gating for the MegaKernel plugin."""

from dataclasses import dataclass
import os
import warnings
from functools import lru_cache


@dataclass(frozen=True)
class ModelConstraints:
    """Per-model serving admission constraints checked by integration.policy.

    Every model states its own values; there is no shared default. The arg-time
    gate reads them from ``integration.supported_models`` because it cannot
    import a model module.
    """

    page_size: int
    kv_cache_dtype: str | tuple[str, ...]
    tp_size: int
    max_window: int | None = None
    tp_sizes: tuple[int, ...] | None = None
    min_spec_steps: int = 2
    max_spec_steps: int | None = None
    speculative_algorithms: tuple[str, ...] = ("NEXTN", "EAGLE")


def open_native_capture(*, extra_native_ops=None):
    """Capture native tiles with static or dynamic scheduling on Ascend950."""
    import torch
    from bladert.graph.capture import MegaCapture, UnsupportedNativeCapture
    from bladert.graph.compile.scheduling import SCHEDULING_MODE
    from sgl_npu_mega.operators.native import TORCH_CAPTURE

    if SCHEDULING_MODE not in ("static", "dynamic") or not torch.npu.get_device_name().startswith("Ascend950"):
        raise UnsupportedNativeCapture("Native tiles require static or dynamic scheduling on Ascend950")
    native_ops = TORCH_CAPTURE if extra_native_ops is None else {**TORCH_CAPTURE, **extra_native_ops}
    return MegaCapture(native_ops=native_ops)


# Deprecated alias kept for one release cycle.
open_glm_capture = open_native_capture


@lru_cache(None)
def draft_mode():
    """Return the configured MK draft mode, either ``fused`` or ``stepwise``."""
    for name in ("MK_FUSED_DRAFT", "SGLANG_ASCEND_DRAFT_MODE"):
        if name in os.environ:
            raise ValueError(
                f"{name} is retired; use SGLANG_NPU_FUSE_DRAFT_DECODE=0 or 1"
            )
    value = os.getenv("SGLANG_NPU_FUSE_DRAFT_DECODE", "0")
    if value not in ("0", "1"):
        raise ValueError("SGLANG_NPU_FUSE_DRAFT_DECODE must be 0 or 1")
    return "fused" if value == "1" else "stepwise"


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


def serving_config_failures(
    args,
    *,
    constraints: ModelConstraints,
):
    """Return configuration rejections shared by argument resolution and binding."""
    failures = []
    if args.device != "npu":
        failures.append(f"device={args.device!r}, expected 'npu'")
    if args.page_size != constraints.page_size:
        failures.append(
            f"page_size={args.page_size}, expected {constraints.page_size}"
        )
    allowed_kv = (
        constraints.kv_cache_dtype
        if isinstance(constraints.kv_cache_dtype, tuple)
        else (constraints.kv_cache_dtype,)
    )
    if args.kv_cache_dtype not in allowed_kv:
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
    if constraints.tp_sizes is not None:
        if args.tp_size not in constraints.tp_sizes:
            failures.append(
                f"tp_size={args.tp_size}, expected one of {constraints.tp_sizes}"
            )
    elif args.tp_size != constraints.tp_size:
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
    steps = getattr(args, "speculative_num_steps", None) or 0
    draft_tokens = getattr(args, "speculative_num_draft_tokens", None) or 0
    eagle_ok = (
        algorithm in ("NEXTN", "EAGLE")
        and algorithm in constraints.speculative_algorithms
        and args.speculative_eagle_topk == 1
        and steps >= constraints.min_spec_steps
        and (constraints.max_spec_steps is None or steps <= constraints.max_spec_steps)
        and draft_tokens == steps + 1
    )
    dspark_ok = (
        algorithm == "DSPARK"
        and algorithm in constraints.speculative_algorithms
        and args.speculative_eagle_topk in (None, 1)
        and steps >= constraints.min_spec_steps
        and (constraints.max_spec_steps is None or steps <= constraints.max_spec_steps)
        and draft_tokens >= 2
    )
    if algorithm is not None and not (eagle_ok or dspark_ok):
        failures.append(
            "speculative "
            f"algorithm={algorithm!r} topk={args.speculative_eagle_topk} "
            f"steps={args.speculative_num_steps} "
            f"draft_tokens={args.speculative_num_draft_tokens}"
        )
    return failures


def is_plain_greedy(batch):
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
MIN_PAGE_SLOTS = 128
DEFAULT_CONTEXT_LENGTH = 0


@lru_cache(None)
def _warn_missing_server_args(reason: str) -> None:
    warnings.warn(
        "SGLang global server args are unavailable "
        f"({reason}); falling back to page_size={DEFAULT_PAGE_SIZE}, "
        f"page_slots={MIN_PAGE_SLOTS}. MK coverage is limited to "
        f"{MIN_PAGE_SLOTS * DEFAULT_PAGE_SIZE} tokens until server args "
        "become available; longer requests fall back to the host.",
        RuntimeWarning,
        stacklevel=4,
    )


# Last geometry read from a live server. A failed read must not be stored:
# page_slots() is consulted before set_server_args() during import and tests,
# and caching that fallback permanently pins every graph to 128 pages.
_resolved_geometry: tuple[int, int] | None = None  # pylint: disable=invalid-name


def _slots_for(page: int, context: int) -> int:
    if context <= 0 or page <= 0:
        return MIN_PAGE_SLOTS
    return max(MIN_PAGE_SLOTS, _round_pow2(-(-context // page)))


def _read_server_args():
    from sglang.srt.runtime_context import get_server_args

    args = get_server_args()
    if args is None:
        return None
    try:
        from sglang.srt.arg_groups.model_override_base import resolved_view

        return resolved_view(args)
    except Exception:
        return args


def _model_context_length(args) -> int:
    model_path = getattr(args, "model_path", None)
    if not model_path:
        return 0
    try:
        import json
        from pathlib import Path

        cfg_path = Path(model_path) / "config.json"
        if not cfg_path.is_file():
            return 0
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        for key in ("max_position_embeddings", "max_seq_len", "n_positions"):
            value = data.get(key)
            if isinstance(value, int) and value > 0:
                return value
    except (OSError, ValueError, TypeError):
        return 0
    return 0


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
    raw_context = getattr(args, "context_length", DEFAULT_CONTEXT_LENGTH)
    context = int(raw_context) if raw_context else _model_context_length(args)
    _resolved_geometry = (
        _slots_for(page, context),
        page if page > 0 else DEFAULT_PAGE_SIZE,
    )
    return _resolved_geometry


def _reset_page_geometry_cache() -> None:
    global _resolved_geometry
    _resolved_geometry = None
    _warn_missing_server_args.cache_clear()


def page_slots():
    """Block-table width the MK graphs are built with, in pages.

    Every captured graph carries a fixed-width page table, so the reachable
    context is ``page_slots() * page_size``.  The value follows the server's
    context length, rounded up to a power of two because the staging kernel's
    ``tl.arange`` needs that.  Without server args the defaults above are used
    and a ``RuntimeWarning`` is emitted once.  That fallback is not cached.
    """
    geometry = _server_geometry()
    if geometry is None:
        return MIN_PAGE_SLOTS
    return geometry[0]


def window_fits(
    batch,
    ahead,
    *,
    positive=False,
    max_window: int | None = None,
):
    """Return ``True`` when every sequence fits the paged window after ``ahead`` tokens."""
    lengths = batch.seq_lens_cpu
    if lengths is None or len(lengths) == 0:
        return False
    if max_window is None:
        geometry = _server_geometry()
        max_window = (
            MIN_PAGE_SLOTS * DEFAULT_PAGE_SIZE
            if geometry is None
            else geometry[0] * geometry[1]
        )
    values = lengths.reshape(-1).tolist() if hasattr(lengths, "reshape") else (
        lengths.tolist() if hasattr(lengths, "tolist") else lengths
    )
    low = int(positive)
    high = max_window - ahead
    return all(low <= length <= high for length in values)


def _page_size():
    geometry = _server_geometry()
    if geometry is None:
        return DEFAULT_PAGE_SIZE
    return geometry[1]
