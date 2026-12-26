"""Pad odd MXFP4 TP intermediate shards before SGLang reshapes expert scales.

DeepSeek-V4.1-Flash TP8 shards the 2304-wide expert intermediate to 288.
MXFP4 scales then have ``K/32 = 9``, which the installed SGLang reshape
rejects because ``[E, K/64, N, 2]`` needs an even ``K/32``. The working
DSV4.1 SGLang tree zero-pads that shard to 320 before the reshape.

This module installs the same pad from the plugin, without editing SGLang.
The pad is a no-op when ``K/32`` is already even, so a host that already
pads stays unchanged.

Plugin ``register()`` runs while SGLang is still importing, so this hook
does not import the host FP4 helpers itself. It wraps them if they are
already loaded, otherwise it waits until those modules finish importing.
"""

from __future__ import annotations

import importlib.abc
import logging
import sys
from typing import Any

logger = logging.getLogger(__name__)

_PROCESS_ATTR = "process_npu_fp4_expert_weights"
_WRAP_FLAG = "_sgl_npu_mega_mxfp4_pad"
_HOST_MODULES = (
    "sglang.srt.hardware_backend.npu.quantization.moe_utils",
    "sglang.srt.hardware_backend.npu.quantization.fp4_moe_methods",
    "sglang.srt.layers.quantization.fp8",
)
_installed = False  # pylint: disable=invalid-name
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


def _wrap_process(original):
    if getattr(original, _WRAP_FLAG, False):
        return original

    def wrapped(layer, *args, **kwargs):
        pad_odd_mxfp4_tp_intermediate(layer)
        return original(layer, *args, **kwargs)

    setattr(wrapped, _WRAP_FLAG, True)
    wrapped.__wrapped__ = original
    return wrapped


def _bind(module: Any, wrapped) -> None:
    if module is None or not hasattr(module, _PROCESS_ATTR):
        return
    current = getattr(module, _PROCESS_ATTR)
    if current is wrapped or getattr(current, _WRAP_FLAG, False):
        return
    setattr(module, _PROCESS_ATTR, wrapped)


def _fully_loaded(name: str):
    module = sys.modules.get(name)
    if module is None or not hasattr(module, _PROCESS_ATTR):
        return None
    return module


def _try_wrap() -> bool:
    """Wrap host FP4 post-load if ``moe_utils`` has finished importing."""
    global _installed
    moe_utils = _fully_loaded(_HOST_MODULES[0])
    if moe_utils is None:
        return False
    original = getattr(moe_utils, _PROCESS_ATTR)
    wrapped = _wrap_process(original)
    _bind(moe_utils, wrapped)
    for name in _HOST_MODULES[1:]:
        _bind(sys.modules.get(name), wrapped)
    for module in list(sys.modules.values()):
        current = getattr(module, _PROCESS_ATTR, None) if module is not None else None
        if current is original:
            _bind(module, wrapped)
    if not _installed:
        logger.info("[sgl_npu_mega] MXFP4 odd-K pad installed on %s", _PROCESS_ATTR)
    _installed = True
    return True


class _WrapLoader(importlib.abc.Loader):
    """Load the host module, then wrap its FP4 post-load helper."""

    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        create = getattr(self._loader, "create_module", None)
        return None if create is None else create(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _try_wrap()


class _HostModuleFinder(importlib.abc.MetaPathFinder):
    """Defer the pad wrap until SGLang imports the FP4 helpers."""

    def find_spec(self, fullname, path=None, target=None):
        if _installed or fullname not in _HOST_MODULES:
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
    """Wrap SGLang's FP4 expert post-load so odd TP shards are padded first.

    Never raises and never imports the host FP4 helpers during plugin
    registration. A host without those helpers keeps serving as before.
    """
    try:
        if _try_wrap():
            return True
        _ensure_finder()
    except Exception:
        logger.exception("[sgl_npu_mega] MXFP4 odd-K pad is not installed")
        return False
    return True


def reset_for_tests() -> None:
    """Reset module-level pad-hook state (test isolation only)."""
    global _installed, _finder
    _installed = False
    if _finder is not None:
        try:
            sys.meta_path.remove(_finder)
        except ValueError:
            pass
        _finder = None
