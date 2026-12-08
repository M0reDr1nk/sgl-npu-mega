"""Shared state-dict normalization, adaptation and installation for GLM-5.2.

The target and MTP runtimes load the same ModelSlim/SGLang-shaped state
dicts. This module centralizes the shared part of that path: scale-name
normalization, per-tensor adaptation via ``glm5_2_weights``, validation and
``load_state_dict(assign=True)``. Runtime-specific key mapping stays in the
callers; tensor representation adapters stay in ``glm5_2_weights``.
"""

from sgl_npu_mega.models.glm52 import glm5_2_weights

# Per-runtime labels used for diagnostics and the final error message.
_STYLES = {
    "target": (
        "SGLang ModelSlim-processed weights are not compatible with Glm52MegaModel",
        "Weight",
    ),
    "mtp": (
        "SGLang NextN weights are not compatible with Glm52MTPMegaKernel",
        "MTP Weight",
    ),
}


def normalize_scale_inv_names(weights_dict):
    """Rename ``weight_scale_inv`` keys to ``weight_scale`` in place.

    Returns ``weights_dict`` so callers can keep using the same mapping.
    """
    for key in list(weights_dict):
        if key.endswith("weight_scale_inv"):
            mapped = key[:-len("_inv")]
            if mapped not in weights_dict:
                weights_dict[mapped] = weights_dict.pop(key)
    return weights_dict


def fix_q_b_square_orientation(
    key, source_weight, meta_t, postprocessed_keys, log_label=None
):
    """Restore the canonical [out, in] orientation for TP-square q_b weights.

    SGLang/ModelSlim TP square shards can reach MegaKernel as [in, out]
    views; a transpose view restores the orientation without touching FP8
    payload bytes. Only apply it when the key is a q_b_proj weight, square,
    matches the target shape, and the source is either post-processed or
    already a transposed view. Runtime-specific enable/FP8 gating stays in
    the caller.
    """
    if not key.endswith(".self_attn.q_b_proj.weight"):
        return source_weight
    if source_weight.ndim != 2 or source_weight.shape[0] != source_weight.shape[1]:
        return source_weight
    if tuple(source_weight.shape) != tuple(meta_t.shape):
        return source_weight
    is_transposed_view = (
        source_weight.stride(0) == 1
        and source_weight.stride(1) == source_weight.shape[0]
    )
    if key not in postprocessed_keys and not is_transposed_view:
        return source_weight
    if log_label is not None:
        print(
            f"[{log_label}] restored SGLang [in,out] to "
            f"[out,in]: key={key} shape={tuple(source_weight.shape)}",
            flush=True,
        )
    return source_weight.transpose(0, 1)


def _report_weight_mismatches(missing, shape_mismatch, dtype_mismatch, log_prefix):
    for key, shape, dtype in missing:
        print(
            f"[{log_prefix} Missing] {key} target shape is {shape}, "
            f"target dtype is {dtype}",
            flush=True,
        )
    for key, expected, actual in shape_mismatch:
        print(
            f"[{log_prefix} Shape Mismatch] {key} target shape is "
            f"{expected}, but get {actual}",
            flush=True,
        )
    for key, expected, actual in dtype_mismatch:
        print(
            f"[{log_prefix} dtype Mismatch] {key} target dtype is "
            f"{expected}, but get {actual}",
            flush=True,
        )


def install_state_dict(
    model, weights_dict, target_sd, *, style="target", q_b_hook=None
):
    """Adapt ``weights_dict`` onto ``model``'s parameters and assign them.

    Normalizes scale names, adapts each tensor through ``adapt_weight``,
    then validates missing/shape/dtype before ``load_state_dict(assign=True)``.
    ``style`` selects the target/MTP diagnostic labels; ``q_b_hook`` is an
    optional callable applied to the source tensor first.
    """
    weights_dict = dict(weights_dict)
    normalize_scale_inv_names(weights_dict)

    new_sd = {}
    missing = []
    shape_mismatch = []
    dtype_mismatch = []

    for key, meta_t in target_sd.items():
        if key not in weights_dict:
            missing.append((key, tuple(meta_t.shape), meta_t.dtype))
            continue
        source_weight = weights_dict[key]
        if q_b_hook is not None:
            source_weight = q_b_hook(key, source_weight, meta_t)
        weight = glm5_2_weights.adapt_weight(key, source_weight, meta_t)
        if tuple(meta_t.shape) != tuple(weight.shape):
            shape_mismatch.append(
                (key, tuple(meta_t.shape), tuple(weight.shape))
            )
            continue
        if meta_t.dtype != weight.dtype:
            dtype_mismatch.append((key, meta_t.dtype, weight.dtype))
            continue
        new_sd[key] = weight

    if missing or shape_mismatch or dtype_mismatch:
        error_context, log_prefix = _STYLES[style]
        _report_weight_mismatches(
            missing, shape_mismatch, dtype_mismatch, log_prefix
        )
        raise RuntimeError(
            f"{error_context} after adaptation: "
            f"missing={len(missing)}, "
            f"shape_mismatch={len(shape_mismatch)}, "
            f"dtype_mismatch={len(dtype_mismatch)}"
        )

    # With assign=True, no data copy or buffer allocation is performed.
    model.load_state_dict(new_sd, strict=True, assign=True)
