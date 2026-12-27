"""Pad odd MXFP4/MXFP8 TP intermediate shards before SGLang reshapes scales.

DeepSeek-V4.1-Flash TP8 shards the 2304-wide expert intermediate to 288.
- Routed MXFP4 experts have ``K/32 = 9``, which the installed SGLang reshape
  rejects because ``[E, K/64, N, 2]`` needs an even ``K/32``.
- Shared-expert MXFP8 ``down_proj`` has ``K = 288`` (divisible by 32, not 64),
  which the installed Ascend 950 UE8M0 layout rejects because
  ``[K/64, N, 2]`` needs ``K % 64 == 0``.

This module installs both pads from the plugin without editing SGLang:
1. Zero-pad odd MXFP4 expert shards (288 -> 320) before
   ``process_npu_fp4_expert_weights``.
2. Zero-pad odd MXFP8 UE8M0 linear weights/scales (288 -> 320) in
   ``_layout_npu_arch35_ue8m0_weights``, and zero-pad the matching activation
   in ``Fp8LinearMethod.apply`` using a plugin-private attribute so an
   already-patched host never double-pads.

Plugin ``register()`` runs while SGLang is still importing, so this hook
does not import the host quantization helpers itself. It wraps them if they
are already loaded, otherwise it waits until those modules finish importing.
"""

from __future__ import annotations

import importlib.abc
import logging
import sys
from typing import Any, Callable, Optional, Sequence

logger = logging.getLogger(__name__)

_PROCESS_ATTR = "process_npu_fp4_expert_weights"
_UE8M0_LAYOUT_ATTR = "_layout_npu_arch35_ue8m0_weights"
_FP8_LINEAR_CLS = "Fp8LinearMethod"
_SYMM_WORKSPACE_ATTR = "is_symm_workspace_supported"
_WRAP_FLAG = "_sgl_npu_mega_mxfp4_pad"
_MXFP8_LAYOUT_WRAP_FLAG = "_sgl_npu_mega_mxfp8_layout_pad"
_MXFP8_APPLY_WRAP_FLAG = "_sgl_npu_mega_mxfp8_apply_pad"
_SYMM_WORKSPACE_WRAP_FLAG = "_sgl_npu_mega_symm_workspace_npu_guard"
_MXFP8_PAD_K_ATTR = "_sgl_npu_mega_mxfp8_pad_k"
_MXFP8_GROUP_SIZE = 32

_MOE_UTILS_MOD = "sglang.srt.hardware_backend.npu.quantization.moe_utils"
_FP4_MOE_MOD = "sglang.srt.hardware_backend.npu.quantization.fp4_moe_methods"
_LINEAR_UTILS_MOD = "sglang.srt.hardware_backend.npu.quantization.linear_utils"
_FP8_MOD = "sglang.srt.layers.quantization.fp8"
_SYMM_WORKSPACE_MOD = "sglang.srt.distributed.device_communicators.symm_workspace"

_DSV4_MOD = "sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend"
_QSLI_PKG = "sgl_kernel_npu.operators.indexer"
_QSLI_MOD = "sgl_kernel_npu.operators.indexer.quant_sparse_lightning_indexer_dsl"
_QSLI_IMPL = (
    "sgl_kernel_npu.implementation.cannbot-dsl.indexer.quant_sparse_lightning_indexer"
)
_QSLI_ATTR = "quant_sparse_lightning_indexer_dsl"
_QSLI_WRAP_FLAG = "_sgl_npu_mega_qsli_packed_k"
_MHC_PKG = "sgl_kernel_npu.operators.hyper_conn"
_MHC_MOD = "sgl_kernel_npu.operators.hyper_conn.mhc_pre_dpskv4"
_MHC_ATTR = "mhc_pre_dpskv4"
_MHC_WRAP_FLAG = "_sgl_npu_mega_mhc_pre_v2"
_MHC_V2_IMPL = "cann_recipes_infer_cann920"
_HOST_MODULES = (
    _DSV4_MOD,
    _MOE_UTILS_MOD,
    _FP4_MOE_MOD,
    _LINEAR_UTILS_MOD,
    _FP8_MOD,
    _SYMM_WORKSPACE_MOD,
    _QSLI_PKG,
    _QSLI_MOD,
    _MHC_PKG,
    _MHC_MOD,
)
_mxfp4_installed = False  # pylint: disable=invalid-name
_mxfp8_layout_installed = False  # pylint: disable=invalid-name
_mxfp8_apply_installed = False  # pylint: disable=invalid-name
_symm_workspace_installed = False  # pylint: disable=invalid-name
_qsli_installed = False  # pylint: disable=invalid-name
_qsli_legacy: Optional[bool] = None  # pylint: disable=invalid-name
_mhc_installed = False  # pylint: disable=invalid-name
_finder: "_HostModuleFinder | None" = None  # pylint: disable=invalid-name


def pad_odd_mxfp4_tp_intermediate(layer: Any) -> None:
    """Zero-pad odd MXFP4 K/32 intermediate shards (e.g. 2304/8=288 -> 320)."""
    w2_sc = layer.w2_weight_scale_inv.data
    if w2_sc.dim() != 3 or (w2_sc.shape[-1] % 2) == 0:
        return

    import torch

    w13_w = layer.w13_weight.data
    w13_sc = layer.w13_weight_scale_inv.data
    w2_w = layer.w2_weight.data
    layer._mxfp4_original_shapes = {
        "w13_weight": tuple(w13_w.shape),
        "w2_weight": tuple(w2_w.shape),
    }
    n_half = w13_w.shape[1] // 2
    pad_n = 32  # 1 extra 32-elem MXFP group -> makes k32 even for [E, K/64, N, 2]
    g_w, u_w = w13_w[:, :n_half], w13_w[:, n_half:]
    g_s, u_s = w13_sc[:, :n_half], w13_sc[:, n_half:]
    layer.w13_weight.data = torch.cat(
        [
            torch.nn.functional.pad(g_w, (0, 0, 0, pad_n)),
            torch.nn.functional.pad(u_w, (0, 0, 0, pad_n)),
        ],
        dim=1,
    ).contiguous()
    layer.w13_weight_scale_inv.data = torch.cat(
        [
            torch.nn.functional.pad(g_s, (0, 0, 0, pad_n)),
            torch.nn.functional.pad(u_s, (0, 0, 0, pad_n)),
        ],
        dim=1,
    ).contiguous()
    layer.w2_weight.data = torch.nn.functional.pad(w2_w, (0, pad_n // 2)).contiguous()
    layer.w2_weight_scale_inv.data = torch.nn.functional.pad(w2_sc, (0, 1)).contiguous()


def layout_npu_arch35_ue8m0_odd_k_weights(
    layer: Any,
    weight_block_size: Sequence[int],
    *,
    batch_wo_a_fn: Optional[Callable[[Any], None]] = None,
) -> None:
    """Layout UE8M0 MXFP8 linear weights when K is divisible by 32 but not 64."""
    import torch

    block_n, block_k = weight_block_size
    group_size = _MXFP8_GROUP_SIZE
    n_dim, k_dim = layer.weight.shape
    if block_k % group_size != 0:
        raise ValueError(
            f"UE8M0 block K size must be divisible by {group_size}, got {block_k}."
        )
    if k_dim % group_size != 0:
        raise ValueError(
            "NPU Ascend 950 MXFP8 linear requires K to be divisible by "
            f"{group_size}, got {k_dim}."
        )
    pad_k = (2 * group_size - (k_dim % (2 * group_size))) % (2 * group_size)

    expected_scale_shape = (
        (n_dim + block_n - 1) // block_n,
        (k_dim + block_k - 1) // block_k,
    )
    checkpoint_scale = layer.weight_scale_inv.data
    if tuple(checkpoint_scale.shape) != expected_scale_shape:
        raise ValueError(
            "Unexpected UE8M0 scale shape: "
            f"got {tuple(checkpoint_scale.shape)}, expected {expected_scale_shape}."
        )

    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    if e8m0_dtype is not None and checkpoint_scale.dtype == e8m0_dtype:
        scale_u8 = checkpoint_scale.view(torch.uint8)
    elif checkpoint_scale.dtype == torch.uint8:
        scale_u8 = checkpoint_scale
    elif checkpoint_scale.dtype == torch.float32:
        scale_u8 = ((checkpoint_scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    else:
        raise TypeError(
            "UE8M0 checkpoint scales must be float8_e8m0fnu, uint8, or float32, "
            f"got {checkpoint_scale.dtype}."
        )

    scale_u8 = scale_u8.repeat_interleave(block_n, dim=0)[:n_dim]
    scale_u8 = scale_u8.repeat_interleave(block_k // group_size, dim=1)
    scale_u8 = scale_u8[:, : k_dim // group_size]
    if pad_k > 0:
        layer.weight.data = torch.nn.functional.pad(
            layer.weight.data, (0, pad_k)
        ).contiguous()
        scale_u8 = torch.nn.functional.pad(
            scale_u8, (0, pad_k // group_size)
        ).contiguous()
        k_dim += pad_k
        setattr(layer, _MXFP8_PAD_K_ATTR, pad_k)

    # Keep transpose views: Ascend 950 scans the row-major source K-major.
    layer.weight.data = layer.weight.data.transpose(0, 1)
    layer.weight_scale_inv.data = scale_u8.reshape(
        n_dim, k_dim // (2 * group_size), 2
    ).transpose(0, 1)
    layer.weight_scale_inv.format_ue8m0 = True

    if getattr(layer, "_dsv4_npu_arch35_mxfp8_wo_a", False) and batch_wo_a_fn is not None:
        batch_wo_a_fn(layer)


def pad_mxfp8_linear_input(x: Any, pad_k: int) -> Any:
    """Zero-pad activation (or (q, scale) tuple) along K for padded MXFP8 linear."""
    import torch

    if isinstance(x, tuple):
        return (
            torch.nn.functional.pad(x[0], (0, pad_k)),
            torch.nn.functional.pad(x[1], (0, pad_k // _MXFP8_GROUP_SIZE)),
        )
    return torch.nn.functional.pad(x, (0, pad_k))


def _wrap_process(original):
    if getattr(original, _WRAP_FLAG, False):
        return original

    def wrapped(layer, *args, **kwargs):
        pad_odd_mxfp4_tp_intermediate(layer)
        return original(layer, *args, **kwargs)

    setattr(wrapped, _WRAP_FLAG, True)
    wrapped.__wrapped__ = original
    return wrapped


def _wrap_ue8m0_layout(original, batch_wo_a_fn):
    if getattr(original, _MXFP8_LAYOUT_WRAP_FLAG, False):
        return original

    def wrapped(layer, weight_block_size, *args, **kwargs):
        k_dim = int(layer.weight.shape[1])
        if k_dim % (2 * _MXFP8_GROUP_SIZE) != 0 and k_dim % _MXFP8_GROUP_SIZE == 0:
            layout_npu_arch35_ue8m0_odd_k_weights(
                layer, weight_block_size, batch_wo_a_fn=batch_wo_a_fn
            )
            return None
        return original(layer, weight_block_size, *args, **kwargs)

    setattr(wrapped, _MXFP8_LAYOUT_WRAP_FLAG, True)
    wrapped.__wrapped__ = original
    return wrapped


def _wrap_fp8_linear_apply(original):
    if getattr(original, _MXFP8_APPLY_WRAP_FLAG, False):
        return original

    def wrapped(self, layer, x, *args, **kwargs):
        pad_k = getattr(layer, _MXFP8_PAD_K_ATTR, 0)
        if pad_k > 0:
            x = pad_mxfp8_linear_input(x, pad_k)
        return original(self, layer, x, *args, **kwargs)

    setattr(wrapped, _MXFP8_APPLY_WRAP_FLAG, True)
    wrapped.__wrapped__ = original
    return wrapped


def _wrap_symm_workspace_supported(original):
    if getattr(original, _SYMM_WORKSPACE_WRAP_FLAG, False):
        return original

    def wrapped(group, device, *args, **kwargs):
        if getattr(device, "type", None) != "cuda":
            return False
        return original(group, device, *args, **kwargs)

    setattr(wrapped, _SYMM_WORKSPACE_WRAP_FLAG, True)
    wrapped.__wrapped__ = original
    return wrapped


def _bind(module: Any, wrapped) -> None:
    if module is None or not hasattr(module, _PROCESS_ATTR):
        return
    current = getattr(module, _PROCESS_ATTR)
    if current is wrapped or getattr(current, _WRAP_FLAG, False):
        return
    setattr(module, _PROCESS_ATTR, wrapped)


def _fully_loaded(name: str, attr: str):
    module = sys.modules.get(name)
    if module is None or not hasattr(module, attr):
        return None
    return module


def _try_wrap_mxfp4() -> bool:
    global _mxfp4_installed
    moe_utils = _fully_loaded(_MOE_UTILS_MOD, _PROCESS_ATTR)
    if moe_utils is None:
        return False
    original = getattr(moe_utils, _PROCESS_ATTR)
    wrapped = _wrap_process(original)
    _bind(moe_utils, wrapped)
    for name in (_FP4_MOE_MOD, _FP8_MOD):
        _bind(sys.modules.get(name), wrapped)
    for module in list(sys.modules.values()):
        current = getattr(module, _PROCESS_ATTR, None) if module is not None else None
        if current is original:
            _bind(module, wrapped)
    if not _mxfp4_installed:
        logger.info("[sgl_npu_mega] MXFP4 odd-K pad installed on %s", _PROCESS_ATTR)
    _mxfp4_installed = True
    return True


def _try_wrap_mxfp8_layout() -> bool:
    global _mxfp8_layout_installed
    linear_utils = _fully_loaded(_LINEAR_UTILS_MOD, _UE8M0_LAYOUT_ATTR)
    if linear_utils is None:
        return False
    original = getattr(linear_utils, _UE8M0_LAYOUT_ATTR)
    batch_wo_a_fn = getattr(linear_utils, "batch_npu_arch35_wo_a_weights", None)
    wrapped = _wrap_ue8m0_layout(original, batch_wo_a_fn)
    if getattr(linear_utils, _UE8M0_LAYOUT_ATTR) is not wrapped:
        setattr(linear_utils, _UE8M0_LAYOUT_ATTR, wrapped)
    if not _mxfp8_layout_installed:
        logger.info(
            "[sgl_npu_mega] MXFP8 odd-K pad installed on %s", _UE8M0_LAYOUT_ATTR
        )
    _mxfp8_layout_installed = True
    return True


def _try_wrap_mxfp8_apply() -> bool:
    global _mxfp8_apply_installed
    fp8_mod = _fully_loaded(_FP8_MOD, _FP8_LINEAR_CLS)
    if fp8_mod is None:
        return False
    cls = getattr(fp8_mod, _FP8_LINEAR_CLS)
    original = getattr(cls, "apply", None)
    if original is None:
        return False
    wrapped = _wrap_fp8_linear_apply(original)
    if cls.apply is not wrapped:
        cls.apply = wrapped
    if not _mxfp8_apply_installed:
        logger.info(
            "[sgl_npu_mega] MXFP8 odd-K input pad installed on %s.apply",
            _FP8_LINEAR_CLS,
        )
    _mxfp8_apply_installed = True
    return True


def _try_wrap_symm_workspace() -> bool:
    global _symm_workspace_installed
    symm_mod = _fully_loaded(_SYMM_WORKSPACE_MOD, _SYMM_WORKSPACE_ATTR)
    if symm_mod is None:
        return False
    original = getattr(symm_mod, _SYMM_WORKSPACE_ATTR)
    wrapped = _wrap_symm_workspace_supported(original)
    if getattr(symm_mod, _SYMM_WORKSPACE_ATTR) is not wrapped:
        setattr(symm_mod, _SYMM_WORKSPACE_ATTR, wrapped)
    if not _symm_workspace_installed:
        logger.info(
            "[sgl_npu_mega] NPU guard installed on %s", _SYMM_WORKSPACE_ATTR
        )
    _symm_workspace_installed = True
    return True


def _install_q_head_pad(module):
    """Backport A5 MQSMLA's fixed 64-head ABI only on the legacy backend."""
    if module is None:
        return
    cls = getattr(module, "DeepseekV4AscendAttnBackend", None)
    if cls is None or hasattr(cls, "_dsv4_q_head_num"):
        return
    code = getattr(cls.__init__, "__code__", None)
    if not code or not any(
        isinstance(s, str) and "needs all 64 query heads" in s for s in code.co_consts
    ):
        return
    original = cls._forward_low_ratio_attention

    # The constructor assigns the local count before it identifies V4.1.
    # Both eager and graph metadata read this same field after identification.
    def kernel_heads(self):
        heads = self._mega_local_q_heads
        if (heads in (8, 16, 32)
                and getattr(self, "_dsv4_is_v41_model", False)
                and module.is_npu_arch35()):
            return 64
        return heads

    def set_heads(self, heads):
        self._mega_local_q_heads = heads

    def forward(self, q, layer, forward_batch, attn_sink, compress_ratio):
        heads = self._mega_local_q_heads
        kernel_heads = self._dsv4_q_head_num
        extra = kernel_heads - heads
        if not extra:
            return original(self, q, layer, forward_batch, attn_sink, compress_ratio)
        from torch.nn.functional import pad

        q_heads = int(q.shape[1]) if q.ndim >= 2 else -1
        sink_heads = None if attn_sink is None else int(attn_sink.numel())
        # Newer SGLang already pads V4.1 A5 queries and sinks to the 64-head ABI.
        if q_heads == kernel_heads and (sink_heads is None or sink_heads == kernel_heads):
            return original(self, q, layer, forward_batch, attn_sink, compress_ratio)
        if q_heads != heads or (sink_heads is not None and sink_heads != heads):
            raise ValueError(
                f"Expected {heads} local or {kernel_heads} kernel MQSMLA query and sink heads, "
                f"got q={tuple(q.shape)} sink="
                f"{None if attn_sink is None else tuple(attn_sink.shape)}"
            )
        q = pad(q, (0, 0, 0, extra))
        if attn_sink is not None:
            attn_sink = pad(attn_sink.reshape(-1).float(), (0, extra))
        out = original(self, q, layer, forward_batch, attn_sink, compress_ratio)
        return out[:, :heads, :].contiguous()

    cls._dsv4_q_head_num = property(kernel_heads, set_heads)
    cls._forward_low_ratio_attention = forward
    logger.info("[sgl_npu_mega] Installed legacy A5 V4.1 MQSMLA head padding")


def pack_qsli_pa_bbnd_k(k, descale_k):
    """Pack separate PA index K/scale rows into the legacy 544-byte QSLI block.

    The older A5 QSLI kernel stores each 8-token candidate block as K[512]
    followed by scale[32], and rejects a separate ``descale_k``. Newer kernels
    keep the two PA_ND buffers apart; this helper is only used for the old ABI.
    """
    import torch

    k_u8 = k if getattr(k, "dtype", None) == torch.uint8 else k.view(torch.uint8)
    if descale_k is None:
        return k_u8, None
    if k_u8.ndim == 3 and int(k_u8.shape[-1]) == 544:
        return k_u8.contiguous(), None
    scale_u8 = (
        descale_k
        if getattr(descale_k, "dtype", None) == torch.uint8
        else descale_k.view(torch.uint8)
    )
    pages = int(k_u8.shape[0])
    k_tok = k_u8.reshape(pages, -1, 64)
    s_tok = scale_u8.reshape(pages, -1, 4)
    if tuple(k_tok.shape[:2]) != tuple(s_tok.shape[:2]):
        raise ValueError(
            "QSLI index K/scale page rows differ: "
            f"k={tuple(k_u8.shape)} scale={tuple(scale_u8.shape)}"
        )
    rows = int(k_tok.shape[1])
    if rows <= 0 or rows % 8:
        raise ValueError(f"QSLI PA rows must be a positive multiple of 8, got {rows}")
    packed = torch.cat(
        (
            k_tok.reshape(pages, rows // 8, 512),
            s_tok.reshape(pages, rows // 8, 32),
        ),
        dim=-1,
    )
    return packed, None


def _qsli_legacy_packed_abi() -> bool:
    """True when the installed A5 QSLI kernel wants packed PA K and no descale_k."""
    global _qsli_legacy
    if _qsli_legacy is not None:
        return _qsli_legacy
    try:
        import importlib

        impl = importlib.import_module(_QSLI_IMPL)
        code = getattr(getattr(impl, "quant_sparse_lightning_indexer", None), "__code__", None)
        _qsli_legacy = bool(
            code
            and any(
                isinstance(item, str) and "PA_BBND stores scales in packed k" in item
                for item in code.co_consts
            )
        )
    except Exception:
        _qsli_legacy = False
    return _qsli_legacy


def _wrap_qsli_dsl(original):
    if getattr(original, _QSLI_WRAP_FLAG, False):
        return original

    def wrapped(q, k, *args, **kwargs):
        layout_k = kwargs.get("layout_k", "TND")
        descale_k = kwargs.get("descale_k")
        if (
            layout_k == "PA_BBND"
            and descale_k is not None
            and _qsli_legacy_packed_abi()
        ):
            kwargs = dict(kwargs)
            packed, _ = pack_qsli_pa_bbnd_k(k, descale_k)
            kwargs["descale_k"] = None
            return original(q, packed, *args, **kwargs)
        return original(q, k, *args, **kwargs)

    setattr(wrapped, _QSLI_WRAP_FLAG, True)
    wrapped.__wrapped__ = original
    return wrapped


def _bind_qsli(module) -> bool:
    if module is None or not hasattr(module, _QSLI_ATTR):
        return False
    current = getattr(module, _QSLI_ATTR)
    wrapped = _wrap_qsli_dsl(current)
    if current is not wrapped:
        setattr(module, _QSLI_ATTR, wrapped)
    return True


def _try_wrap_qsli() -> bool:
    global _qsli_installed
    bound = _bind_qsli(sys.modules.get(_QSLI_PKG)) or _bind_qsli(sys.modules.get(_QSLI_MOD))
    # _ds41_ops imports the dsl name from the package on every call, so both
    # the package export and the defining module must see the wrapper.
    if bound:
        _bind_qsli(sys.modules.get(_QSLI_PKG))
        _bind_qsli(sys.modules.get(_QSLI_MOD))
    if not bound:
        return False
    if not _qsli_installed:
        logger.info("[sgl_npu_mega] Legacy A5 QSLI packed-K adapter installed")
    _qsli_installed = True
    return True


def _mhc_auto_rejects_premix(fn) -> bool:
    code = getattr(fn, "__code__", None)
    return bool(
        code
        and any(
            isinstance(item, str) and "pre_mix and return_pre require impl" in item
            for item in code.co_consts
        )
    )


def _wrap_mhc_pre(original):
    if getattr(original, _MHC_WRAP_FLAG, False):
        return original
    if not _mhc_auto_rejects_premix(original):
        return original

    def wrapped(*args, **kwargs):
        needs_pre = kwargs.get("pre_mix") is not None or kwargs.get("return_pre")
        if needs_pre and kwargs.get("impl", "auto") == "auto":
            kwargs = dict(kwargs)
            kwargs["impl"] = _MHC_V2_IMPL
        return original(*args, **kwargs)

    setattr(wrapped, _MHC_WRAP_FLAG, True)
    wrapped.__wrapped__ = original
    return wrapped


def _bind_mhc(module) -> bool:
    if module is None or not hasattr(module, _MHC_ATTR):
        return False
    current = getattr(module, _MHC_ATTR)
    wrapped = _wrap_mhc_pre(current)
    if current is not wrapped:
        setattr(module, _MHC_ATTR, wrapped)
    return getattr(getattr(module, _MHC_ATTR), _MHC_WRAP_FLAG, False) or wrapped is current


def _try_wrap_mhc() -> bool:
    global _mhc_installed
    bound = _bind_mhc(sys.modules.get(_MHC_PKG)) or _bind_mhc(sys.modules.get(_MHC_MOD))
    if not bound:
        return False
    _bind_mhc(sys.modules.get(_MHC_PKG))
    _bind_mhc(sys.modules.get(_MHC_MOD))
    if not _mhc_installed:
        logger.info("[sgl_npu_mega] DSV4.1 mHC pre_mix routed to %s", _MHC_V2_IMPL)
    _mhc_installed = True
    return True


def _all_installed() -> bool:
    return (
        _mxfp4_installed
        and _mxfp8_layout_installed
        and _mxfp8_apply_installed
        and _symm_workspace_installed
        and _qsli_installed
        and _mhc_installed
        and hasattr(sys.modules.get(_DSV4_MOD), "DeepseekV4AscendAttnBackend")
    )


def _try_wrap() -> bool:
    """Wrap any loaded host FP4/MXFP8/symm helpers; return True if any are active."""
    _install_q_head_pad(sys.modules.get(_DSV4_MOD))
    mxfp4 = _try_wrap_mxfp4()
    mxfp8_layout = _try_wrap_mxfp8_layout()
    mxfp8_apply = _try_wrap_mxfp8_apply()
    symm = _try_wrap_symm_workspace()
    qsli = _try_wrap_qsli()
    mhc = _try_wrap_mhc()
    return mxfp4 or mxfp8_layout or mxfp8_apply or symm or qsli or mhc


class _WrapLoader(importlib.abc.Loader):
    """Load the host module, then wrap its FP4/MXFP8 helpers."""

    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        create = getattr(self._loader, "create_module", None)
        return None if create is None else create(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _try_wrap()


class _HostModuleFinder(importlib.abc.MetaPathFinder):
    """Defer the pad wraps until SGLang imports the quantization helpers."""

    def find_spec(self, fullname, path=None, target=None):
        if _all_installed() or fullname not in _HOST_MODULES:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        spec.loader = _WrapLoader(spec.loader)
        return spec


def _ensure_finder() -> None:
    global _finder
    if _finder is not None:
        return
    _finder = _HostModuleFinder()
    sys.meta_path.insert(0, _finder)


def install_mxfp4_odd_k_pad() -> bool:
    """Wrap SGLang's FP4 expert and MXFP8 linear helpers for odd TP shards.

    Never raises and never imports the host quantization helpers during plugin
    registration. A host without those helpers keeps serving as before.
    """
    try:
        _try_wrap()
        if not _all_installed():
            _ensure_finder()
    except Exception:
        logger.exception("[sgl_npu_mega] MXFP4/MXFP8 odd-K pad is not installed")
        return False
    return True


def reset_for_tests() -> None:
    """Reset module-level pad-hook state (test isolation only)."""
    global _mxfp4_installed, _mxfp8_layout_installed, _mxfp8_apply_installed, _symm_workspace_installed, _qsli_installed, _qsli_legacy, _mhc_installed, _finder
    _mxfp4_installed = False
    _mxfp8_layout_installed = False
    _mxfp8_apply_installed = False
    _symm_workspace_installed = False
    _qsli_installed = False
    _qsli_legacy = None
    _mhc_installed = False
    if _finder is not None:
        try:
            sys.meta_path.remove(_finder)
        except ValueError:
            pass
        _finder = None
