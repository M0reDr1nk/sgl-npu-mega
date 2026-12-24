# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash Attention Pre-Stage SuperKernel (Ascend 950DT, 32-core MIX).

Compiles ``src/dsv41_attn_pre_sk.asc`` on demand via ``bisheng --npu-arch=dav-3510 -O2``,
enforces the <= 16 KiB/stage ICache gate via ``readelf -sW``, and records ONE BladeRT
``OpNode`` fusing:
  Stage 1 (AIV): HcCollapse + RMSNorm(5120) + SituMxQuant(FP8+E8M0)
  Stage 2 (AIC): Concurrent 20c q_a_proj (5120->1280) + 12c kv_proj (5120->512)
  Stage 3 (AIV): Parallel q_a_layernorm+MxQuant || k_nope_norm(448)+k_rope(64)
  Stage 4 (AIC): q_b_proj (1280->4096)
  Stage 5 (AIV): Interleaved Q-RoPE(64) + zero-head pad (8->16 heads)
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import torch

from .dsv41_moe_layer_sk import _check_icache_budget, _find_bisheng

logger = logging.getLogger(__name__)

_ASC_PATH = Path(__file__).with_name("src") / "dsv41_attn_pre_sk.asc"
_CACHE_DIR = Path(
    os.environ.get("MK_DSV41_ATTN_PRE_SK_CACHE", "/root/.cache/megakernel/dsv41_attn_pre_sk_v1")
)
_WORKSPACE_BYTES = 393_216  # 384 KiB L2-resident

_OBJ_CACHE: dict[str, Path] = {}
_META_CACHE: dict[tuple, torch.Tensor] = {}
_BUNDLE_CACHE: dict[tuple, object] = {}
_ZERO_BUF_CACHE: dict[torch.device, torch.Tensor] = {}


def get_dsv41_attn_pre_sk_obj() -> Path | None:
    """Return path to compiled mk_dsv41_attn_pre_sk.o, compiling on demand if needed."""
    override = os.environ.get("MK_DSV41_ATTN_PRE_SK_OBJ", "").strip()
    if override and Path(override).is_file():
        return Path(override)
    if not _ASC_PATH.is_file():
        return None

    digest = hashlib.sha256(_ASC_PATH.read_bytes()).hexdigest()[:16]
    cached = _OBJ_CACHE.get(digest)
    if cached is not None and cached.is_file():
        return cached

    versioned = _CACHE_DIR / f"mk_dsv41_attn_pre_sk_{digest}.o"
    if versioned.is_file():
        _OBJ_CACHE[digest] = versioned
        return versioned

    bisheng = _find_bisheng()
    if not bisheng:
        return None

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(_CACHE_DIR), prefix=f".dsv41_attn_pre_{digest}_") as tmp:
        out_o = Path(tmp) / "mk_dsv41_attn_pre_sk.o"
        subprocess.run(
            [
                bisheng,
                "--npu-arch=dav-3510",
                "--cce-aicore-only",
                "-c",
                "-O2",
                "-Wno-deprecated-declarations",
                "-x",
                "asc",
                str(_ASC_PATH),
                "-o",
                str(out_o),
            ],
            check=True,
        )
        _check_icache_budget(out_o)
        tmp_dst = _CACHE_DIR / f".mk_dsv41_attn_pre_sk_{digest}.{os.getpid()}.tmp"
        shutil.copyfile(out_o, tmp_dst)
        os.replace(tmp_dst, versioned)

    _OBJ_CACHE[digest] = versioned
    return versioned


def record_dsv41_attn_pre_sk(
    capture,
    *,
    layer,
    x_hc: torch.Tensor,
    hc_pre: torch.Tensor,
    in_norm_w: torch.Tensor,
    wq_a: torch.Tensor,
    wq_a_sc: torch.Tensor,
    qa_norm_w: torch.Tensor,
    wq_b: torch.Tensor,
    wq_b_sc: torch.Tensor,
    wkv: torch.Tensor,
    wkv_sc: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    has_hc: bool = True,
    do_kv: bool = True,
    orig_heads: int = 8,
    target_heads: int = 16,
    rms_norm_eps: float = 1e-20,
    blocks: int = 32,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Record a single 32-core MIX SuperKernel for the full Attention pre-MLA pipeline."""
    obj_path = get_dsv41_attn_pre_sk_obj()
    if obj_path is None:
        return None

    from torch.utils._mode_utils import no_dispatch

    T = int(x_hc.shape[0] // 4) if has_hc else int(x_hc.shape[0])
    if T <= 0 or T > 16 or int(x_hc.shape[1]) != 5120:
        return None

    eps_bits = struct.unpack("<I", struct.pack("<f", float(rms_norm_eps)))[0]
    meta_vals = (
        T,
        1 if has_hc else 0,
        1 if do_kv else 0,
        int(orig_heads),
        int(target_heads),
        eps_bits,
        int(blocks),
    )
    m_key = ("dsv41_attn_pre_sk_v1", meta_vals, x_hc.device)
    meta = _META_CACHE.get(m_key)
    if meta is None:
        with no_dispatch():
            meta = torch.tensor(list(meta_vals), dtype=torch.int64, device=x_hc.device)
        _META_CACHE[m_key] = meta

    zero_gm = _ZERO_BUF_CACHE.get(x_hc.device)
    if zero_gm is None:
        with no_dispatch():
            zero_gm = torch.zeros((4096,), dtype=torch.uint8, device=x_hc.device)
        _ZERO_BUF_CACHE[x_hc.device] = zero_gm

    sync_buf = getattr(layer, "_mk_dsv41_attn_pre_sync_buf", None)
    if sync_buf is None or sync_buf.device != x_hc.device:
        with no_dispatch():
            sync_buf = torch.zeros((1024,), dtype=torch.int32, device=x_hc.device)
        layer._mk_dsv41_attn_pre_sync_buf = sync_buf

    from bladert.graph.capture.node import OpNode
    from bladert.graph.compile.native_child import native_kernel_bundle

    b_key = ("dsv41_attn_pre_sk_v1", str(obj_path), T, target_heads, blocks)
    bundle = _BUNDLE_CACHE.get(b_key)
    if bundle is None:
        plan = {
            "version": 1,
            "inputs": [
                "meta",
                "x_hc",
                "hc_pre",
                "in_norm_w",
                "wq_a",
                "wq_a_sc",
                "qa_norm_w",
                "wq_b",
                "wq_b_sc",
                "wkv",
                "wkv_sc",
                "k_norm_w",
                "cos_tab",
                "sin_tab",
                "zero_gm",
                "sync_buf",
            ],
            "repeat": blocks,
            "outputs": [
                {
                    "name": "q_out",
                    "dtype": "bfloat16",
                    "shape": [T, target_heads, 512],
                    "sizes": [T, target_heads, 512],
                },
                {
                    "name": "kv_out",
                    "dtype": "bfloat16",
                    "shape": [T, 512],
                    "sizes": [T, 512],
                },
            ],
        }
        bundle = native_kernel_bundle(
            str(obj_path),
            {
                "abi": 4,
                "tile_plan": plan,
                "kernel": {
                    "name": "mk_dsv41_attn_pre_sk",
                    "kernel_type": "mix",
                    "blocks": blocks,
                    "workspace_sizes": [_WORKSPACE_BYTES],
                    "sync_all": False,
                    "no_dcci": True,
                },
            },
        )
        _BUNDLE_CACHE[b_key] = bundle

    with no_dispatch():
        q_out = torch.empty((T, target_heads, 512), dtype=torch.bfloat16, device=x_hc.device)
        kv_out = torch.empty((T, 512), dtype=torch.bfloat16, device=x_hc.device)

    capture.record(
        OpNode.from_capture(
            "mk_dsv41_attn_pre_sk",
            [
                meta,
                x_hc,
                hc_pre,
                in_norm_w,
                wq_a,
                wq_a_sc,
                qa_norm_w,
                wq_b,
                wq_b_sc,
                wkv,
                wkv_sc,
                k_norm_w,
                cos_tab,
                sin_tab,
                zero_gm,
                sync_buf,
            ],
            [q_out, kv_out],
            bundle,
        )
    )
    return q_out, kv_out
