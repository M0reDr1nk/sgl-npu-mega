"""Normalize rank-local vLLM Ascend weights for the handwritten GLM model.

Recovered from personal/k00930096/glm52_vllm (6d4bac2d6), using the
current model's common layout validation instead of the old logical NZ ABI.
No checkpoint reads or changes to framework-owned tensors happen here.
"""

import torch


@torch.inference_mode(False)
def alias_vllm_cache_for_capture(cache):
    """Borrow inference-cache storage with ordinary, view-tracked tensors.

    Disabling inference_mode does not restore view tracking on an existing
    inference tensor. A new TensorImpl keeps the same storage/address while
    allowing scatter outputs and their reshaped consumers to share DAG IDs.
    """
    if not cache.is_inference():
        return cache
    return torch.empty(0, dtype=cache.dtype, device=cache.device).set_(
        cache.untyped_storage(), cache.storage_offset(), cache.shape, cache.stride(),
    )


def borrow_vllm_indexer_cache(cache, head_dim, block_size):
    """Validate the native C8 ABI before sharing its K and scale storage.

    A BF16 cache has no quantization scales. Fabricating scales for it would
    make the quantized indexer interpret BF16 bytes as FP8 and read stale
    prefix scales when physical blocks are reused by another request.
    """
    if len(cache) != 2:
        raise ValueError("MegaKernel indexer requires native C8 K/scale caches; check sparse LI C8 layer selection")
    key, scale = cache
    if key.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32:
        raise ValueError("MegaKernel indexer requires FP8 K and FP32 scale caches")
    if (key.ndim != 4 or tuple(key.shape[1:]) != (block_size, 1, head_dim)
            or tuple(scale.shape) != (*key.shape[:-1], 1)):
        raise ValueError("MegaKernel indexer K/scale cache shapes do not match the paged C8 ABI")
    if not key.is_contiguous() or not scale.is_contiguous():
        raise ValueError("MegaKernel indexer requires contiguous C8 caches for zero-copy sharing")
    return (alias_vllm_cache_for_capture(key).reshape(-1, head_dim),
            alias_vllm_cache_for_capture(scale).reshape(-1, 1))


def convert_vllm_mla_cache_layout(cache, kv_lora_rank, rope_head_dim, *, to_megakernel):
    """Permute only BF16 RoPE bytes at a native/Mega ownership boundary.

    Native Ascend stores [even, odd] halves; handwritten MLA kernels store
    adjacent pairs. FP8 latent values and FP32 scale metadata stay in place.
    The graph keeps the same cache address across every transition.
    """
    if cache.dtype != torch.float8_e4m3fn or cache.shape[-1] % 2 or rope_head_dim % 2:
        raise ValueError("MLA layout conversion requires packed FP8 storage and even RoPE width")
    start = kv_lora_rank // 2
    end = start + rope_head_dim
    if end * 2 > cache.shape[-1]:
        raise ValueError("RoPE payload exceeds packed MLA cache row")
    # vLLM allocates its cache under inference_mode. Mutating those aliases
    # must stay inside inference_mode even though MK capture uses normal views.
    with torch.inference_mode():
        rows = cache.view(torch.bfloat16).reshape(-1, cache.shape[-1] // 2)
        rope = rows[:, start:end]
        if to_megakernel:
            source = rope.reshape(-1, 2, rope_head_dim // 2).transpose(1, 2)
        else:
            source = rope.reshape(-1, rope_head_dim // 2, 2).transpose(1, 2)
        rope.copy_(source.reshape(-1, rope_head_dim))


def normalize_vllm_weights(weights, model_args):
    result = {}
    for name, tensor in weights.items():
        name = name.replace(".mlp.experts.routed_experts.", ".mlp.experts.")
        name = name.replace(".fused_qkv_a_proj.", ".fused_qkv_a_proj_with_mqa.")
        if ".indexer.wk_weights_proj." in name:
            if not name.endswith(".weight") or tensor.ndim != 2:
                raise ValueError(f"Unsupported fused indexer tensor: {name}")
            split = int(model_args.index_head_dim)
            expected = split + int(model_args.index_n_heads)
            if tensor.shape[0] != expected:
                raise ValueError(f"Fused indexer {name}: expected {expected} rows, got {tensor.shape}")
            key_name = name.replace(".wk_weights_proj.", ".wk.")
            projection_name = name.replace(".wk_weights_proj.", ".weights_proj.")
            for normalized in (key_name, projection_name):
                if normalized in result:
                    raise ValueError(f"Duplicate normalized vLLM weight: {normalized}")
            result[key_name] = tensor[:split].clone()
            result[projection_name] = tensor[split:].clone()
            continue
        # Ascend MXFP8 post-load hooks store [K,N], including contiguous
        # square matrices. Shape/stride inference alone cannot recover TP8
        # Q-B [2048,2048]. KV-B is deliberately excluded: the wrapper saves
        # that tensor before Ascend disposes it during attention preparation.
        is_linear = name.endswith((
            ".q_b_proj.weight", ".o_proj.weight", ".indexer.wq_b.weight",
            ".gate_up_proj.weight", ".down_proj.weight",
        ))
        if is_linear and tensor.ndim == 2 and tensor.dtype == torch.float8_e4m3fn:
            logical_bytes = tensor.numel() * tensor.element_size()
            if tensor.untyped_storage().nbytes() == logical_bytes:
                tensor = tensor.transpose(0, 1).contiguous()
        if name in result:
            raise ValueError(f"Duplicate normalized vLLM weight: {name}")
        result[name] = tensor
    return result
