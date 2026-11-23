import os
from functools import lru_cache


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


def linear_config(args):
    return (
        args.device == "npu"
        and args.max_running_requests == 1
        and args.page_size == 128
        and args.kv_cache_dtype == "fp8_e4m3"
        and args.disaggregation_mode in ("null", "decode")
        and not args.disable_overlap_schedule
        and args.attn_dp_size == 1
        and args.tp_size == 8
        and args.dwdp_size == 1
        and args.pp_size == 1
        and args.dp_size == 1
        and args.ep_size == 1
        and args.attn_cp_size == 1
        and args.moe_dp_size == 1
        and args.dcp_size == 1
        and not args.enable_return_hidden_states
        and not args.enable_return_routed_experts
        and not args.enable_return_indexer_topk
        and args.return_hidden_states_mode is None
        and not args.enable_hisparse
        and not args.enable_hierarchical_cache
        and not args.enable_watermark
        and not args.enable_lora
        and not args.enable_two_batch_overlap
        and not args.speculative_adaptive
        and not args.enable_multi_layer_eagle
        and not args.speculative_use_rejection_sampling
        and (
            args.speculative_algorithm is None
            or (
                args.speculative_algorithm in ("NEXTN", "EAGLE")
                and args.speculative_eagle_topk == 1
                and (args.speculative_num_steps or 0) > 1
                and args.speculative_num_draft_tokens == args.speculative_num_steps + 1
            )
        )
    )


def greedy(batch):
    sampling = batch.sampling_info
    return (
        sampling is not None
        and sampling.is_all_greedy
        and getattr(batch, "mm_input_embeds", None) is None
        and getattr(batch, "replace_embeds", None) is None
        and not any(getattr(sampling, "return_sampling_masks", None) or ())
        and not batch.return_logprob
        and not getattr(batch, "has_grammar", False)
        and not getattr(sampling, "grammars", None)
        and not getattr(sampling, "has_custom_logit_processor", False)
        and getattr(sampling, "logit_bias", None) is None
        and getattr(sampling, "acc_additive_penalties", None) is None
        and getattr(sampling, "acc_scaling_penalties", None) is None
        and not getattr(
            getattr(sampling, "penalizer_orchestrator", None), "is_required", False
        )
    )


def window_fits(batch, ahead, *, positive=False):
    lengths = batch.seq_lens_cpu
    if lengths is None or len(lengths) != 1:
        return False
    length = int(lengths[0])
    return int(positive) <= length and length + ahead <= 128 * 128
