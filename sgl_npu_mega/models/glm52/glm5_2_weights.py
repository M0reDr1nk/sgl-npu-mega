"""Weight layout adaptation helpers for the GLM-5.2 MegaKernel runtime.

Shared by the target and MTP ``load_weights`` paths, including selection of
the runtime projection layout before strict state-dict installation.
"""

import torch
import torch_npu

from sgl_npu_mega.layers.quant_linear import MX_BLOCK_SIZE


def _is_full_transposed_nd(tensor):
    return (
        tensor.device.type == "npu"
        and torch_npu.get_npu_format(tensor) == 2  # ACL_FORMAT_ND
        and tensor.storage_offset() == 0
        and tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
        and tensor.transpose(0, 1).is_contiguous()
    )


def prepare_qkv_a_weights(model, weights_dict, *, share_host):
    """Borrow only the contiguous Q-A prefix. Keep KV-A on its original NZ path."""
    target_sd = model.state_dict()
    shared = set()
    for name, attention in model.named_modules():
        if not name.endswith(".self_attn"):
            continue
        attention.q_a_proj.trans_b = False
        if not share_host:
            continue
        prefix = f"{name}.fused_qkv_a_proj_with_mqa"
        weight = weights_dict.get(f"{prefix}.weight")
        scale = weights_dict.get(f"{prefix}.weight_scale_inv")
        hidden = attention.hidden_size
        width = attention.q_lora_rank + attention.kv_a_dim
        if (
            weight is None or scale is None or f"{prefix}.bias" in weights_dict
            or f"{prefix}.weight_scale" in weights_dict
            or hidden % (2 * MX_BLOCK_SIZE)
            or weight.shape != (hidden, width) or weight.dtype != torch.float8_e4m3fn
            or scale.shape != (hidden // (2 * MX_BLOCK_SIZE), width, 2)
            or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
            or scale.device != weight.device
            or not _is_full_transposed_nd(weight)
            or not _is_full_transposed_nd(scale)
        ):
            continue
        attention.q_a_proj.trans_b = True
        shared.add(name)

    expand_sglang_fused_qkv_a_weights(weights_dict, target_sd, shared_q=shared)
    return target_sd


def expand_sglang_fused_qkv_a_weights(weights_dict, target_sd, *, shared_q=()):
    """Split SGLang fused q_a/kv_a tensors into separate MegaKernel keys."""
    marker = ".fused_qkv_a_proj_with_mqa."
    fused_keys = [key for key in list(weights_dict) if marker in key]
    print(
        f"[MegaKernel][unfuse-qkv-a] found {len(fused_keys)} fused state tensors",
        flush=True,
    )

    for fused_key in fused_keys:
        weight = weights_dict[fused_key]
        prefix, suffix = fused_key.split(marker, 1)
        q_key = f"{prefix}.q_a_proj.{suffix}"
        kv_key = f"{prefix}.kv_a_proj_with_mqa.{suffix}"
        # ``weight_scale_inv`` is the SGLang/ModelSlim name for the target's
        # ``weight_scale``; the split writes the original suffix and the
        # caller's normalize_scale_inv_names renames it afterwards.
        target_suffix = "weight_scale" if suffix == "weight_scale_inv" else suffix
        q_target_key = f"{prefix}.q_a_proj.{target_suffix}"
        kv_target_key = f"{prefix}.kv_a_proj_with_mqa.{target_suffix}"
        if q_target_key not in target_sd and kv_target_key not in target_sd:
            continue
        if q_target_key not in target_sd or kv_target_key not in target_sd:
            raise RuntimeError(
                f"Incomplete q_a/kv_a target pair for {fused_key}"
            )

        q_meta = target_sd[q_target_key]
        kv_meta = target_sd[kv_target_key]
        q_size = int(q_meta.shape[0])
        kv_size = int(kv_meta.shape[0])
        fused_size = q_size + kv_size

        if suffix == "weight":
            if weight.ndim != 2:
                raise RuntimeError(
                    "SGLang fused q_a/kv_a projection weight must be "
                    f"2-D: key={fused_key}, shape={tuple(weight.shape)}"
                )

            if int(weight.shape[-1]) == fused_size:
                qkv_a_proj_weight = weight
            elif int(weight.shape[0]) == fused_size:
                qkv_a_proj_weight = weight.transpose(0, 1)
            else:
                raise RuntimeError(
                    "Unable to identify fused q_a/kv_a weight layout: "
                    f"key={fused_key}, source_shape={tuple(weight.shape)}, "
                    f"q_size={q_size}, kv_size={kv_size}"
                )

            # Only the zero-offset Q prefix can safely alias host storage.
            # The KV tail needs independent storage for its NZ format cast.
            q_weight = qkv_a_proj_weight.narrow(-1, 0, q_size)
            kv_weight = qkv_a_proj_weight.narrow(
                -1, q_size, kv_size
            ).clone()
            weights_dict[q_key] = (
                q_weight.t() if prefix in shared_q
                else prepare_mxfp8_linear_weight(q_weight.clone(), q_meta, q_key)
            )
            weights_dict[kv_key] = prepare_mxfp8_linear_weight(
                kv_weight, kv_meta, kv_key
            )
            continue

        if suffix not in ("weight_scale", "weight_scale_inv"):
            continue

        if weight.ndim == 2 and int(weight.shape[0]) == fused_size:
            q_scale = weight.narrow(0, 0, q_size).clone()
            kv_scale = weight.narrow(0, q_size, kv_size).clone()
        elif (
            weight.ndim == 3
            and int(weight.shape[-1]) == 2
            and int(weight.shape[-2]) == fused_size
        ):
            q_scale = weight.narrow(
                -2, 0, q_size
            ).transpose(-3, -2)
            if prefix not in shared_q:
                q_scale = q_scale.clone()
            kv_scale = weight.narrow(
                -2, q_size, kv_size
            ).transpose(-3, -2).clone()
        elif (
            weight.ndim == 3
            and int(weight.shape[-1]) == 2
            and int(weight.shape[0]) == fused_size
        ):
            q_scale = weight.narrow(0, 0, q_size).clone()
            kv_scale = weight.narrow(0, q_size, kv_size).clone()
        else:
            raise RuntimeError(
                "Unable to identify fused q_a/kv_a scale layout: "
                f"key={fused_key}, source_shape={tuple(weight.shape)}, "
                f"q_shape={tuple(q_meta.shape)}, "
                f"kv_shape={tuple(kv_meta.shape)}"
            )

        weights_dict[q_key] = q_scale
        weights_dict[kv_key] = kv_scale

def prepare_mxfp8_linear_weight(weight, meta_t, key):
    """Match a logical [K, N] split to MxFp8Linear's ND [N, K].

    Keep the result in ND format. ``MxFp8Linear.forward`` owns the one
    and only ND -> FRACTAL_NZ conversion. Converting here as well makes
    forward reinterpret an already-NZ tensor with ND strides and corrupts
    the Q-A/KV-A projection weights.
    """
    if tuple(weight.shape) == tuple(meta_t.shape):
        target_weight = weight
    elif (
        weight.ndim == 2
        and tuple(weight.transpose(0, 1).shape) == tuple(meta_t.shape)
    ):
        # Compatibility with older MegaKernel revisions whose state_dict
        # still declares Linear-style [N, K] parameters. New MLA-Prolog
        # modules should take the first branch and retain [K, N].
        target_weight = weight.transpose(0, 1).contiguous()
    else:
        raise RuntimeError(
            "MLA-Prolog split does not match the MegaKernel target: "
            f"key={key}, split_shape={tuple(weight.shape)}, "
            f"target_shape={tuple(meta_t.shape)}"
        )

    if target_weight.device.type == "npu":
        if torch_npu.get_npu_format(target_weight) == 29:
            # Do not call contiguous() on framework-owned internal-format
            # storage: even an apparently contiguous logical view may be
            # materialized by torch_npu.
            return target_weight
        # Normalize other NPU views to a dense logical matrix.
        target_weight = torch_npu.npu_format_cast(target_weight, 2)
    return target_weight.contiguous()

def to_dense_target_layout(weight, meta_t):
    """Adapt a dense source tensor to the packed target layout."""
    if tuple(weight.shape) == tuple(meta_t.shape):
        return weight

    if not (
        weight.ndim >= 2
        and meta_t.ndim == weight.ndim + 2
        and tuple(meta_t.shape[-2:]) == (16, 32)
        and tuple(weight.shape[:-2]) == tuple(meta_t.shape[:-4])
    ):
        raise RuntimeError(
            "Cannot adapt dense tensor layout: "
            f"source_shape={tuple(weight.shape)}, "
            f"source_dtype={weight.dtype}, "
            f"source_numel={weight.numel()}, "
            f"target_shape={tuple(meta_t.shape)}, "
            f"target_dtype={meta_t.dtype}, "
            f"target_numel={meta_t.numel()}"
        )

    batch_shape = tuple(weight.shape[:-2])
    batch_ndim = len(batch_shape)
    outer_0 = int(meta_t.shape[-4])
    outer_1 = int(meta_t.shape[-3])

    # ModelSlim may expose a post-processed W4 tensor as logical [K, N]
    # while its storage remains FP4x2 packed. Rebind that storage to the
    # explicit physical MegaKernel shape without copying it. A real W8
    # tensor has twice the physical storage and is rejected here; its
    # module must have been constructed as MxFp8Linear by the plan above.
    processed_fp4_shape = (
        *batch_shape,
        outer_0 * 64,
        outer_1 * 16,
    )
    if tuple(weight.shape) == processed_fp4_shape:
        required_bytes = int(meta_t.numel()) * int(meta_t.element_size())
        source_storage = weight.untyped_storage()
        source_bytes = int(source_storage.nbytes())
        storage_offset = int(weight.storage_offset())
        if (
            meta_t.dtype != torch.uint8
            or storage_offset != 0
            or source_bytes != required_bytes
        ):
            raise RuntimeError(
                "The logical [K, N] source is not a zero-copy packed-FP4 "
                "storage match for the MegaKernel target: "
                f"source_shape={tuple(weight.shape)}, "
                f"source_dtype={weight.dtype}, "
                f"source_stride={tuple(weight.stride())}, "
                f"source_storage_offset={storage_offset}, "
                f"source_storage_bytes={source_bytes}, "
                f"target_shape={tuple(meta_t.shape)}, "
                f"target_dtype={meta_t.dtype}, "
                f"required_target_bytes={required_bytes}."
            )

        packed = torch.empty(
            (0,), dtype=meta_t.dtype, device=weight.device
        )
        packed.set_(
            source_storage,
            0,
            tuple(meta_t.shape),
            tuple(meta_t.stride()),
        )
        if packed.untyped_storage().data_ptr() != source_storage.data_ptr():
            raise RuntimeError(
                "Creating the MegaKernel packed-FP4 view unexpectedly "
                "changed the source storage pointer."
            )
        return packed

    if weight.numel() != meta_t.numel():
        raise RuntimeError(
            "Cannot adapt dense tensor layout without copying or "
            "requantizing: "
            f"source_shape={tuple(weight.shape)}, "
            f"source_dtype={weight.dtype}, "
            f"source_numel={weight.numel()}, "
            f"source_storage_bytes={weight.untyped_storage().nbytes()}, "
            f"target_shape={tuple(meta_t.shape)}, "
            f"target_dtype={meta_t.dtype}, "
            f"target_numel={meta_t.numel()}"
        )

    def supported_logical_shape(matrix_shape):
        return matrix_shape in (
            (outer_1 * 16, outer_0 * 32),
            (outer_1 * 32, outer_0 * 16),
            (outer_0 * 16, outer_1 * 32),
        )

    source_matrix_shape = tuple(weight.shape[-2:])
    restored = weight.transpose(-2, -1)

    if supported_logical_shape(tuple(restored.shape[-2:])):
        # ModelSlim performs format_cast before exposing a transposed view.
        # Undo the view and retain the already-retiled storage.
        return restored.reshape(meta_t.shape)

    if source_matrix_shape == (outer_1 * 16, outer_0 * 32):
        return (
            weight.reshape(*batch_shape, outer_1, 16, outer_0, 32)
            .permute(
                *range(batch_ndim),
                batch_ndim + 2,
                batch_ndim,
                batch_ndim + 1,
                batch_ndim + 3,
            )
            .contiguous()
        )

    if source_matrix_shape == (outer_1 * 32, outer_0 * 16):
        return (
            weight.reshape(*batch_shape, outer_1, 32, outer_0, 16)
            .permute(
                *range(batch_ndim),
                batch_ndim + 2,
                batch_ndim,
                batch_ndim + 3,
                batch_ndim + 1,
            )
            .contiguous()
        )

    if source_matrix_shape == (outer_0 * 16, outer_1 * 32):
        return (
            weight.reshape(*batch_shape, outer_0, 16, outer_1, 32)
            .permute(
                *range(batch_ndim),
                batch_ndim,
                batch_ndim + 2,
                batch_ndim + 1,
                batch_ndim + 3,
            )
            .contiguous()
        )

    raise RuntimeError(
        "Cannot adapt dense tensor layout: "
        f"source_shape={tuple(weight.shape)}, "
        f"target_shape={tuple(meta_t.shape)}"
    )

def adapt_scale_layout(weight, meta_t):
    """Normalize raw and ModelSlim-transposed MX block scales."""
    if tuple(weight.shape) == tuple(meta_t.shape):
        return weight
    if weight.numel() != meta_t.numel():
        return weight

    if weight.ndim >= 3 and int(weight.shape[-1]) == 2:
        output_major = weight.transpose(-3, -2)
        if tuple(output_major.shape) == tuple(meta_t.shape):
            return output_major

        if (
            meta_t.ndim == output_major.ndim - 1
            and tuple(output_major.shape[:-2])
            == tuple(meta_t.shape[:-1])
            and int(output_major.shape[-2])
            * int(output_major.shape[-1])
            == int(meta_t.shape[-1])
        ):
            return output_major.reshape(meta_t.shape)

        if (
            meta_t.ndim == weight.ndim - 1
            and tuple(weight.shape[:-2]) == tuple(meta_t.shape[:-1])
            and int(weight.shape[-2]) * int(weight.shape[-1])
            == int(meta_t.shape[-1])
        ):
            return weight.reshape(meta_t.shape)

    if (
        meta_t.ndim == weight.ndim + 1
        and int(meta_t.shape[-1]) == 2
        and tuple(weight.shape[:-1]) == tuple(meta_t.shape[:-2])
        and int(weight.shape[-1])
        == int(meta_t.shape[-2]) * int(meta_t.shape[-1])
    ):
        return weight.reshape(meta_t.shape)

    if (
        weight.ndim == 2
        and meta_t.ndim == 3
        and int(meta_t.shape[-1]) == 2
    ):
        output_major = weight.transpose(0, 1)
        if (
            int(output_major.shape[0]) == int(meta_t.shape[0])
            and int(output_major.shape[1])
            == int(meta_t.shape[1]) * int(meta_t.shape[2])
        ):
            return output_major.reshape(meta_t.shape)

    return weight

def adapt_dtype(weight, meta_t):
    """Adapt dtype without numerically recasting FP4/FP8 payload bytes."""
    if weight.dtype == meta_t.dtype:
        return weight

    float_dtypes = {torch.float16, torch.bfloat16, torch.float32}
    if weight.dtype in float_dtypes and meta_t.dtype in float_dtypes:
        return weight.to(dtype=meta_t.dtype)

    byte_dtypes = {torch.int8, torch.uint8}
    for dtype_name in (
        "float8_e4m3fn",
        "float8_e8m0fnu",
        "float4_e2m1fn_x2",
    ):
        dtype = getattr(torch, dtype_name, None)
        if dtype is not None:
            byte_dtypes.add(dtype)

    if (
        weight.dtype in byte_dtypes
        and meta_t.dtype in byte_dtypes
        and weight.element_size() == meta_t.element_size()
    ):
        try:
            return weight.view(meta_t.dtype)
        except (RuntimeError, TypeError):
            if {weight.dtype, meta_t.dtype} <= {torch.int8, torch.uint8}:
                return weight.to(dtype=meta_t.dtype)
            # Never numerically cast FP4/FP8 payload bytes. Leave the
            # mismatch visible if this torch_npu build cannot reinterpret
            # the dtype without changing the encoded values.
            return weight

    return weight

def view_mxfp8_expert(key, source, target):
    """Return a view of ``source`` sharing storage with an MXFP8 expert target."""
    value = source
    if target.ndim == 3 and value.ndim == 4 and key.endswith("_weight_scale"):
        # ModelSlim exposes [E, K/64, N, 2] over contiguous [E, N, K/32].
        value = value.transpose(1, 2)
        if value.is_contiguous():
            value = value.flatten(-2)
    elif target.ndim == value.ndim == 3 and not value.is_contiguous():
        # SGLang passes a logical [E, K, N] view over the ND [E, N, K] bytes.
        value = value.transpose(1, 2)

    value = adapt_dtype(value, target)
    if not source.is_npu or torch_npu.get_npu_format(source) != 2:  # ACL_FORMAT_ND
        raise ValueError(f"{key} requires resident ND NPU weights for shared MXFP8")
    if (
        value.shape != target.shape or value.dtype != target.dtype
        or not value.is_contiguous() or value.data_ptr() != source.data_ptr()
    ):
        raise ValueError(
            f"{key} cannot share MXFP8 storage: {source.shape}/{source.dtype} "
            f"for {target.shape}/{target.dtype}"
        )
    return value

def adapt_weight(key, weight, meta_t):
    """Adapt a checkpoint tensor to the target parameter layout and dtype."""
    if ".mlp.experts." in key and meta_t.dtype in (
        torch.float8_e4m3fn, torch.float8_e8m0fnu,
    ):
        return view_mxfp8_expert(key, weight, meta_t)

    adapted = weight

    if tuple(adapted.shape) != tuple(meta_t.shape):
        if (
            adapted.ndim == 2
            and tuple(adapted.transpose(0, 1).shape)
            == tuple(meta_t.shape)
        ):
            adapted = adapted.transpose(0, 1)
        elif (
            ".mlp." in key
            and adapted.ndim >= 2
            and meta_t.ndim == adapted.ndim + 2
            and tuple(meta_t.shape[-2:]) == (16, 32)
            and tuple(adapted.shape[:-2])
            == tuple(meta_t.shape[:-4])
        ):
            adapted = to_dense_target_layout(adapted, meta_t)
        elif key.endswith((".weight_scale", "_weight_scale")):
            adapted = adapt_scale_layout(adapted, meta_t)

    if tuple(adapted.shape) == tuple(meta_t.shape):
        adapted = adapt_dtype(adapted, meta_t)
    return adapted
