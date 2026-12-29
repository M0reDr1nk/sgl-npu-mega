"""Serving admission policy and native-capture gating for the MegaKernel plugin."""

from dataclasses import dataclass
import json
import os
import re
import warnings
from functools import lru_cache

from .env import env_flag


@dataclass(frozen=True)
class ModelConstraints:
    """Per-model serving admission constraints checked by integration.policy.

    Every model states its own values; there is no shared default. The arg-time
    gate reads them from ``integration.supported_models`` because it cannot
    import a model module.
    """

    page_size: int
    kv_cache_dtype: str
    tp_size: int
    max_window: int | None = None
    min_spec_steps: int = 2
    max_spec_steps: int | None = None
    tp_sizes: tuple[int, ...] = ()
    max_batch_size: int | None = None
    max_verify_tokens: int | None = None
    draft_min_spec_steps: int | None = None
    draft_max_spec_steps: int | None = None

    def __post_init__(self) -> None:
        # One source of truth: the declared set must contain the declared size,
        # otherwise the gate would admit sizes the launch arguments never use.
        if self.tp_sizes and self.tp_size not in self.tp_sizes:
            raise ValueError(
                f"tp_size={self.tp_size} is not in declared tp_sizes={self.tp_sizes}"
            )

    def declared_tp_sizes(self) -> tuple[int, ...]:
        """Every TP size this model admits; ``tp_size`` is one of them."""
        if self.tp_sizes:
            return self.tp_sizes
        return (self.tp_size,)

    def spec_step_bounds(self, role: str | None = None) -> tuple[int, int | None]:
        """Speculative step range for a role; draft may narrow the target range."""
        if role == "nextn":
            minimum = (
                self.min_spec_steps
                if self.draft_min_spec_steps is None
                else self.draft_min_spec_steps
            )
            maximum = (
                self.max_spec_steps
                if self.draft_max_spec_steps is None
                else self.draft_max_spec_steps
            )
            return minimum, maximum
        return self.min_spec_steps, self.max_spec_steps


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


def expert_pool_config(*, steps: int | None = None, config: str | None = None) -> tuple[int, int] | None:
    """Resolve the launcher's JSON option or the plugin's compact environment value."""
    if config is not None:
        name = "--speculative-expert-pool-config"
        try:
            obj = json.loads(config)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name} requires valid JSON: {exc.msg}") from None
        if not isinstance(obj, dict) or obj.keys() != {"protected_positions", "suffix_experts"}:
            raise ValueError(f"{name} requires exactly protected_positions and suffix_experts")
        p, e = obj["protected_positions"], obj["suffix_experts"]
    else:
        name = "SGLANG_NPU_MK_EXPERT_POOL"
        value = os.getenv(name, "0").strip().lower()
        if value == "0":
            return None
        match = re.fullmatch(r"p([1-9][0-9]*)e([0-9])", "p2e2" if value == "1" else value)
        if not match:
            raise ValueError(f"{name} must be 0, 1 or PxEy, got {value!r}")
        p, e = int(match[1]), int(match[2])
    if type(p) is not int or p < 1 or (steps is not None and p > steps + 1):
        limit = f"1..{steps + 1}" if steps is not None else ">= 1"
        raise ValueError(f"{name} requires integer protected_positions {limit}, got {p!r}")
    if type(e) is not int or not 0 <= e <= 8:
        raise ValueError(f"{name} requires integer suffix_experts 0..8, got {e!r}")
    return p, e


@lru_cache(None)
def draft_mode():
    """Return the configured MK draft mode, either ``fused`` or ``stepwise``."""
    for name in ("MK_FUSED_DRAFT", "SGLANG_ASCEND_DRAFT_MODE"):
        if name in os.environ:
            raise ValueError(
                f"{name} is retired; use SGLANG_NPU_FUSE_DRAFT_DECODE=0 or 1"
            )
    return (
        "fused"
        if env_flag("SGLANG_NPU_FUSE_DRAFT_DECODE", default=True, strict=True)
        else "stepwise"
    )


@lru_cache(None)
def mk_draft_enabled():
    """Whether MK executes the draft model at all.

    Independent of :func:`draft_mode`, which only says whether the recurrent
    steps are fused into one graph. Both switches default to on. Set this to
    ``0`` only together with ``SGLANG_NPU_FUSE_DRAFT_DECODE=0``.
    """
    enabled = env_flag("SGLANG_NPU_MK_DRAFT_DECODE", default=True, strict=True)
    if not enabled and env_flag("SGLANG_NPU_FUSE_DRAFT_DECODE", default=True, strict=True):
        raise ValueError(
            "SGLANG_NPU_FUSE_DRAFT_DECODE=1 needs SGLANG_NPU_MK_DRAFT_DECODE=1: "
            "MK cannot fuse draft steps of a model it does not run"
        )
    return enabled


def serving_config_failures(
    args,
    *,
    constraints: ModelConstraints,
    role: str | None = None,
):
    """Check resolved NPU arguments shared by argument resolution and binding.

    SGLang resolves DWDP into attention DP and EP, and hidden-state flags
    into return_hidden_states_mode before either caller runs.
    """
    failures = []
    page_size = getattr(args, "page_size", None)
    if page_size != constraints.page_size:
        failures.append(
            f"page_size={page_size}, expected {constraints.page_size}"
        )
    kv_cache_dtype = getattr(args, "kv_cache_dtype", None)
    if kv_cache_dtype != constraints.kv_cache_dtype:
        failures.append(
            f"kv_cache_dtype={kv_cache_dtype!r}, expected {constraints.kv_cache_dtype!r}"
        )
    disaggregation_mode = getattr(args, "disaggregation_mode", "null")
    if disaggregation_mode not in ("null", "decode"):
        failures.append(
            f"disaggregation_mode={disaggregation_mode!r}, expected 'null' or 'decode'"
        )
    # These two depend only on the resolved arguments and the environment, so
    # they belong to the same check the argument gate and the binding share:
    # warn early instead of declining after the weights are loaded.
    graph_config = getattr(args, "cuda_graph_config", None)
    backend = "full" if graph_config is None else graph_config.decode.backend
    if backend != "full":
        failures.append(f"decode.backend={backend!r}, expected 'full'")
    try:
        plan_stream_on = env_flag("SGLANG_ENABLE_OVERLAP_PLAN_STREAM", strict=True)
    except ValueError as exc:
        # Fail closed: an unparsable switch must not silently admit MK.
        failures.append(str(exc))
    else:
        if plan_stream_on:
            failures.append("SGLANG_ENABLE_OVERLAP_PLAN_STREAM is enabled")
    for name in (
        "attn_dp_size",
        "pp_size",
        "dp_size",
        "ep_size",
        "attn_cp_size",
        "moe_dp_size",
        "dcp_size",
    ):
        value = getattr(args, name, 1)
        if value != 1:
            failures.append(f"{name}={value}, expected 1")
    tp_size = getattr(args, "tp_size", None)
    tp_sizes = constraints.declared_tp_sizes()
    if tp_size not in tp_sizes:
        if len(tp_sizes) == 1:
            failures.append(f"tp_size={tp_size}, expected {constraints.tp_size}")
        else:
            failures.append(
                f"tp_size={tp_size}, expected one of {sorted(tp_sizes)}"
            )
    for name in (
        "enable_return_routed_experts",
        "enable_return_indexer_topk",
        "enable_hisparse",
        "enable_hierarchical_cache",
        "enable_lora",
        "enable_two_batch_overlap",
        "speculative_adaptive",
        "enable_multi_layer_eagle",
        "speculative_use_rejection_sampling",
    ):
        if getattr(args, name, False):
            failures.append(f"{name} is enabled")
    return_hidden = getattr(args, "return_hidden_states_mode", None)
    if return_hidden is not None:
        failures.append(
            f"return_hidden_states_mode={return_hidden!r}"
        )
    algorithm = getattr(args, "speculative_algorithm", None)
    topk = getattr(args, "speculative_eagle_topk", None)
    num_steps = getattr(args, "speculative_num_steps", None)
    num_draft_tokens = getattr(args, "speculative_num_draft_tokens", None)
    steps = num_steps or 0
    min_steps, max_steps = constraints.spec_step_bounds(role)
    if algorithm is not None and not (
        algorithm in ("NEXTN", "EAGLE")
        and topk == 1
        and steps >= min_steps
        and (max_steps is None or steps <= max_steps)
        and num_draft_tokens == steps + 1
    ):
        failures.append(
            "speculative "
            f"algorithm={algorithm!r} topk={topk} "
            f"steps={num_steps} "
            f"draft_tokens={num_draft_tokens}"
        )
    elif algorithm is not None:
        try:
            expert_pool_config(steps=args.speculative_num_steps)
        except ValueError as exc:
            failures.append(str(exc))
    return failures


def _configured_batch_limit(args) -> tuple[int | None, str | None]:
    """Return the largest configured decode batch and where it came from."""
    candidates: list[tuple[int, str]] = []
    max_running = getattr(args, "max_running_requests", None)
    if isinstance(max_running, int) and max_running > 0:
        candidates.append((max_running, "max_running_requests"))
    graph_config = getattr(args, "cuda_graph_config", None)
    decode = None if graph_config is None else getattr(graph_config, "decode", None)
    if decode is not None:
        max_bs = getattr(decode, "max_bs", None)
        if isinstance(max_bs, int) and max_bs > 0:
            candidates.append((max_bs, "cuda_graph_config.decode.max_bs"))
        bs = getattr(decode, "bs", None)
        if isinstance(bs, int):
            bs = [bs]
        if isinstance(bs, (list, tuple)):
            for value in bs:
                if isinstance(value, int) and value > 0:
                    candidates.append((value, "cuda_graph_config.decode.bs"))
    if not candidates:
        return None, None
    value, source = max(candidates, key=lambda item: item[0])
    return value, source


def serving_batch_warnings(
    args,
    *,
    constraints: ModelConstraints,
    role: str | None = None,
) -> list[str]:
    """Warn about configured batches that fall back to the host graph.

    These are not binding failures: batches within the declared limits keep
    using the megakernel, while only the oversized shapes fall back.
    """
    batch, batch_source = _configured_batch_limit(args)
    if batch is None:
        return []
    warnings = []
    if constraints.max_batch_size is not None and batch > constraints.max_batch_size:
        warnings.append(
            f"{batch_source}={batch} exceeds max_batch_size={constraints.max_batch_size}; "
            f"batches above {constraints.max_batch_size} fall back to the host graph"
        )
    max_tokens = constraints.max_verify_tokens
    steps = getattr(args, "speculative_num_steps", None) or 0
    if (
        max_tokens is not None
        and getattr(args, "speculative_algorithm", None) is not None
        and steps > 0
        and role != "nextn"
    ):
        tokens = batch * (steps + 1)
        if tokens > max_tokens:
            warnings.append(
                f"target verify tokens={batch_source}*(steps+1)={batch}*{steps + 1}={tokens} "
                f"exceeds max_verify_tokens={max_tokens}; those shapes fall back to the host graph"
            )
    return warnings


def sampling_supported(batch):
    """Return ``True`` when MK may serve this batch and SGLang samples its logits.

    MK replays the whole network and hands full logits back, so the host
    sampler runs unchanged: temperature, top-k / top-p / min-p and per-row
    seeds all work, and a non-greedy batch is admitted like a greedy one.
    What stays declined is everything MK does not stage or produce: embedding
    overrides, logprobs, sampling masks, and the stages that edit logits before
    the sampler reads them (grammar, watermark, penalties, logit_bias, custom
    logit processors).
    """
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
            not facts.edits_logits
            and sampling.sampling_mask_batch_indices is None
        )

    return (
        not any(getattr(sampling, "return_sampling_masks", None) or ())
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
        if not isinstance(data, dict):
            return 0
        for source in (data, data.get("text_config")):
            if not isinstance(source, dict):
                continue
            for key in ("max_position_embeddings", "max_seq_len", "n_positions"):
                value = source.get(key)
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


def _page_size():
    geometry = _server_geometry()
    if geometry is None:
        return DEFAULT_PAGE_SIZE
    return geometry[1]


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
