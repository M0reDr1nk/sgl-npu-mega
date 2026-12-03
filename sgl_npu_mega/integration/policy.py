import os
from functools import lru_cache

def open_glm_capture():
    import torch
    from blade.graph.capture import MegaCapture, UnsupportedNativeCapture
    from blade.graph.compile.scheduling import SCHEDULING_MODE
    from sgl_npu_mega.operators.native import TORCH_CAPTURE

    if SCHEDULING_MODE != "static" or not torch.npu.get_device_name().startswith("Ascend950"):
        raise UnsupportedNativeCapture("GLM native tiles require static scheduling on Ascend950")
    return MegaCapture(native_ops=TORCH_CAPTURE)


@lru_cache(None)
def draft_mode():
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


def linear_config_failures(args):
    """Every serving gate that rejects this process, in check order."""
    failures = []
    if args.device != "npu":
        failures.append(f"device={args.device!r}, expected 'npu'")
    if args.page_size != 128:
        failures.append(f"page_size={args.page_size}, expected 128")
    if args.kv_cache_dtype != "fp8_e4m3":
        failures.append(f"kv_cache_dtype={args.kv_cache_dtype!r}, expected 'fp8_e4m3'")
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
    if args.tp_size != 8:
        failures.append(f"tp_size={args.tp_size}, expected 8")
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


def linear_config(args):
    return not linear_config_failures(args)


def greedy(batch):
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


@lru_cache(None)
def identity_hadamard():
    """Skip the indexer rotation on both sides.

    The proper fix applies ``pool.indexer_hadamard_128`` inside MK, but the
    matrix has to be materialized on the device before capture; today it is
    created under Blade's meta tracing and aborts with "Cannot copy out of
    meta tensor". Until that is solved (KI-005), prefill and MK both run
    unrotated, which keeps the scores self-consistent.
    """
    return os.getenv("SGLANG_NPU_MK_IDENTITY_HADAMARD", "0") == "1"


@lru_cache(None)
def page_slots():
    """Block-table width the MK graphs are built with, in pages.

    Every captured graph carries a fixed-width page table, so the reachable
    context is ``page_slots() * page_size``.  The default follows the server's
    context length (rounded up to a power of two, which the staging kernel's
    ``tl.arange`` needs); ``SGLANG_NPU_MK_PAGE_SLOTS`` overrides it for
    experiments.
    """
    override = os.getenv("SGLANG_NPU_MK_PAGE_SLOTS")
    if override:
        value = int(override)
        if value <= 0 or value & (value - 1):
            raise ValueError("SGLANG_NPU_MK_PAGE_SLOTS must be a positive power of two")
        return value
    from sglang.srt.runtime_context import get_server_args

    args = get_server_args()
    page = int(getattr(args, "page_size", 128) or 128)
    context = int(getattr(args, "context_length", 0) or 0)
    if context <= 0 or page <= 0:
        return 128
    return max(128, _round_pow2(-(-context // page)))


def window_fits(batch, ahead, *, positive=False):
    lengths = batch.seq_lens_cpu
    if lengths is None or not len(lengths):
        return False
    limit = page_slots() * _page_size()
    return all(int(positive) <= int(length) and int(length) + ahead <= limit
               for length in lengths)


@lru_cache(None)
def _page_size():
    from sglang.srt.runtime_context import get_server_args

    return int(getattr(get_server_args(), "page_size", 128) or 128)
