# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash 3-Stage Single-SuperKernel MoE Layer (Ascend 950DT, 32-core MIX).

Compiles ``src/dsv41_moe_layer_sk.asc`` on demand via ``bisheng --npu-arch=dav-3510 -O2``,
verifies every ``noinline`` stage is <= 16 KiB via ``readelf -sW``, and records a single
BladeRT ``OpNode`` replacing the entire MoE block:
  Stage 1A (AIV): HcCollapse + RMSNorm(eps=1e-20) + SituMxQuant(FP8+E8M0)
  Stage 1B (AIV || AIC): Router GEMV + SqrtSoftplus TopK + ChunkPack || SharedExpert MXFP8
  Stage 2  (MIX 32c): Symmetric TP8 W4A8MXFP Routed MoE (on-the-fly token gather)
  Stage 3  (AIV): Weighted Finalize + Shared Add + 1-RTT P2P AllReduce + 4x4 HcPost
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

logger = logging.getLogger(__name__)

_ASC_PATH = Path(__file__).with_name("src") / "dsv41_moe_layer_sk.asc"
_CACHE_DIR = Path(
    os.environ.get("MK_DSV41_MOE_LAYER_SK_CACHE", "/root/.cache/megakernel/dsv41_moe_layer_sk_v1")
)
_WORKSPACE_BYTES = 2_228_224  # ~2.125 MiB L2-resident
_ICACHE_LIMIT_BYTES = 16_384  # Ascend 950DT Sub-AIV L1 ICache hard cliff

_OBJ_CACHE: dict[str, Path] = {}
_META_CACHE: dict[tuple, torch.Tensor] = {}
_BUNDLE_CACHE: dict[tuple, object] = {}
_ZERO_BUF_CACHE: dict[torch.device, torch.Tensor] = {}
_SYNC_BUF_CACHE: dict[torch.device, torch.Tensor] = {}


def _find_bisheng() -> str | None:
    for cand in (
        "/usr/local/Ascend/cann-9.3.0/tools/bisheng_compiler/bin/bisheng",
        "/usr/local/Ascend/cann-9.2.0/bin/bisheng",
        "/usr/local/Ascend/cann/tools/bisheng_compiler/bin/bisheng",
        shutil.which("bisheng"),
    ):
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def _check_icache_budget(obj_path: Path) -> None:
    readelf = shutil.which("readelf")
    if not readelf:
        return
    proc = subprocess.run([readelf, "-sW", str(obj_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return
    overs = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[3] == "FUNC":
            try:
                sz = int(parts[2], 0)
            except ValueError:
                continue
            if sz > _ICACHE_LIMIT_BYTES:
                overs.append((parts[7], sz))
    if overs:
        msg = ", ".join(f"{name}={sz}B ({sz / 1024:.2f} KiB)" for name, sz in overs)
        logger.warning("[dsv41_moe_layer_sk] ICache >16 KiB stages: %s", msg)
        if os.environ.get("MK_STRICT_ICACHE_16K", "0") == "1":
            raise RuntimeError(f"ICache >16 KiB gate failed: {msg}")


def get_dsv41_moe_layer_sk_obj() -> Path | None:
    """Return path to compiled mk_dsv41_moe_layer_sk.o, compiling on demand if needed."""
    override = os.environ.get("MK_DSV41_MOE_LAYER_SK_OBJ", "").strip()
    if override and Path(override).is_file():
        return Path(override)
    if not _ASC_PATH.is_file():
        return None

    digest = hashlib.sha256(_ASC_PATH.read_bytes()).hexdigest()[:16]
    cached = _OBJ_CACHE.get(digest)
    if cached is not None and cached.is_file():
        return cached

    versioned = _CACHE_DIR / f"mk_dsv41_moe_layer_sk_{digest}.o"
    if versioned.is_file():
        _OBJ_CACHE[digest] = versioned
        return versioned

    bisheng = _find_bisheng()
    if not bisheng:
        return None

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(_CACHE_DIR), prefix=f".dsv41_moe_layer_{digest}_") as tmp:
        out_o = Path(tmp) / "mk_dsv41_moe_layer_sk.o"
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
        tmp_dst = _CACHE_DIR / f".mk_dsv41_moe_layer_sk_{digest}.{os.getpid()}.tmp"
        shutil.copyfile(out_o, tmp_dst)
        os.replace(tmp_dst, versioned)

    _OBJ_CACHE[digest] = versioned
    return versioned


def pack_mxfp8_scale_l0b(w_scale_u8: torch.Tensor) -> torch.Tensor:
    """Pack UE8M0 weight scale into contiguous [N//16, K//64, 16, 2] L0B_MX layout.

    Accepts either 2D [N, K//32] or SGLang Ascend950 3D [K//64, N, 2] layout.
    """
    if w_scale_u8.dim() == 3 and int(w_scale_u8.shape[2]) == 2:
        K64, N = int(w_scale_u8.shape[0]), int(w_scale_u8.shape[1])
        return w_scale_u8.reshape(K64, N // 16, 16, 2).permute(1, 0, 2, 3).contiguous()
    N, K32 = int(w_scale_u8.shape[0]), int(w_scale_u8.shape[1])
    K64 = (K32 + 1) // 2
    if K32 < K64 * 2:
        w_scale_u8 = torch.nn.functional.pad(w_scale_u8, (0, K64 * 2 - K32))
    return w_scale_u8.reshape(N // 16, 16, K64, 2).permute(0, 2, 1, 3).contiguous()


def pack_w4a8_w13_tiles(
    w13_packed_u8: torch.Tensor,
    *,
    H: int,
    N_real_groups: int,
    N_half_groups: int,
) -> torch.Tensor:
    """Pre-tile [E, N_half_groups*64, H//2] packed FP4 w13 into exact L0B NZ fractal tiles
    [E, N_real_groups, H//1024, 32(K32), 4(N16), 16, 16] (32 KB per tile, 1 contiguous MTE2 DMA)."""
    E = int(w13_packed_u8.shape[0])
    k1_tiles = H // 1024
    g = w13_packed_u8[:, : N_real_groups * 32, :].reshape(E, N_real_groups, 2, 16, k1_tiles, 32, 16)
    u = w13_packed_u8[:, N_half_groups * 32 : (N_half_groups + N_real_groups) * 32, :].reshape(
        E, N_real_groups, 2, 16, k1_tiles, 32, 16
    )
    # [E, N_real_groups, 4(N16: gate0,gate1,up0,up1), 16, k1_tiles, 32(K32), 16]
    gu = torch.cat([g, u], dim=2)
    return gu.permute(0, 1, 4, 5, 2, 3, 6).contiguous()


def pack_w4a8_w2_tiles(
    w2_packed_u8: torch.Tensor,
    *,
    H: int,
    K2_pad: int,
) -> torch.Tensor:
    """Pre-tile [E, H, K2_pad//2] packed FP4 w2 into exact L0B NZ fractal tiles
    [E, H//160, K2_pad//32, 10(N16), 16, 16] (25.6 KB per tile)."""
    E = int(w2_packed_u8.shape[0])
    return (
        w2_packed_u8.reshape(E, H // 160, 10, 16, K2_pad // 32, 16)
        .permute(0, 1, 4, 2, 3, 5)
        .contiguous()
    )


def pack_w4a8_moe_scales(
    w13_sc_u8: torch.Tensor,
    w2_sc_u8: torch.Tensor,
    *,
    H: int,
    N_real_groups: int,
    N_half_groups: int,
    K2_pad: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack routed W4A8MXFP scales once per layer into exact L0B_MX fractal layout."""
    E = int(w13_sc_u8.shape[0])
    k1_tiles = H // 1024
    g13 = w13_sc_u8[:, : N_real_groups * 32, :, :].reshape(E, N_real_groups, 2, 16, k1_tiles, 16, 2)
    u13 = w13_sc_u8[:, N_half_groups * 32 : (N_half_groups + N_real_groups) * 32, :, :].reshape(
        E, N_real_groups, 2, 16, k1_tiles, 16, 2
    )
    w13_sc_mx = torch.cat([g13, u13], dim=2).permute(0, 1, 4, 2, 5, 3, 6).contiguous()
    w2_sc_mx = w2_sc_u8.reshape(E, H // 160, 10, 16, K2_pad // 64, 2).permute(0, 1, 2, 4, 3, 5).contiguous()
    return w13_sc_mx, w2_sc_mx


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def record_dsv41_moe_layer_sk(
    capture,
    *,
    layer,
    x_hc: torch.Tensor,
    hc_pre: torch.Tensor,
    hc_post: torch.Tensor,
    hc_comb: torch.Tensor,
    norm_w: torch.Tensor,
    router_w: torch.Tensor,
    router_bias: torch.Tensor,
    shd_w13: torch.Tensor,
    shd_w13_sc: torch.Tensor,
    shd_w2: torch.Tensor,
    shd_w2_sc: torch.Tensor,
    w13_nz: torch.Tensor,
    w13_sc_mx: torch.Tensor,
    w2_nz: torch.Tensor,
    w2_sc_mx: torch.Tensor,
    peer_ptrs: torch.Tensor,
    top_k: int = 6,
    N_real_groups: int = 9,
    N_half_groups: int = 10,
    K2_pad: int = 320,
    clamp_limit: float = 10.0,
    routed_scaling_factor: float = 1.5,
    rms_norm_eps: float = 1e-20,
    has_hc: bool = True,
    has_shared: bool = True,
    world_size: int = 8,
    rank: int = 0,
    blocks: int = 32,
) -> torch.Tensor | None:
    """Record a single 32-core MIX SuperKernel for the full DeepSeek-V4.1-Flash MoE layer."""
    obj_path = get_dsv41_moe_layer_sk_obj()
    if obj_path is None:
        return None

    from torch.utils._mode_utils import no_dispatch

    T = int(x_hc.shape[0] // 4) if has_hc else int(x_hc.shape[0])
    H = int(x_hc.shape[1])
    E = int(router_w.shape[0])
    shd_n = int(shd_w2.shape[1]) if has_shared else 0
    if T <= 0 or T > 16 or H != 5120 or E <= 0 or E > 384:
        return None

    meta_vals = (
        T,
        E,
        int(top_k),
        H,
        int(N_real_groups),
        int(N_half_groups),
        int(K2_pad),
        _f32_bits(clamp_limit),
        _f32_bits(routed_scaling_factor),
        _f32_bits(rms_norm_eps),
        1 if has_hc else 0,
        1 if has_shared else 0,
        shd_n,
        int(world_size),
        int(rank),
        int(blocks),
    )
    m_key = ("dsv41_moe_layer_sk_v1", meta_vals, x_hc.device)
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

    # Share ONE monotonic epoch sync_buf per device across all layers sharing the 6 MiB P2P buffer!
    sync_buf = _SYNC_BUF_CACHE.get(x_hc.device)
    if sync_buf is None:
        with no_dispatch():
            sync_buf = torch.zeros((1024,), dtype=torch.int32, device=x_hc.device)
        _SYNC_BUF_CACHE[x_hc.device] = sync_buf

    out_rows = T * 4 if has_hc else T

    from bladert.graph.capture.node import OpNode
    from bladert.graph.compile.native_child import native_kernel_bundle

    b_key = ("dsv41_moe_layer_sk_v1", str(obj_path), out_rows, H, blocks)
    bundle = _BUNDLE_CACHE.get(b_key)
    if bundle is None:
        plan = {
            "version": 1,
            "inputs": [
                "meta",
                "x_hc",
                "hc_pre",
                "hc_post",
                "hc_comb",
                "norm_w",
                "router_w",
                "router_bias",
                "shd_w13",
                "shd_w13_sc",
                "shd_w2",
                "shd_w2_sc",
                "w13_nz",
                "w13_sc_mx",
                "w2_nz",
                "w2_sc_mx",
                "peer_ptrs",
                "zero_gm",
                "sync_buf",
            ],
            "repeat": blocks,
            "outputs": [
                {
                    "name": "out_hc",
                    "dtype": "bfloat16",
                    "shape": [out_rows, H],
                    "sizes": [out_rows, H],
                }
            ],
        }
        bundle = native_kernel_bundle(
            str(obj_path),
            {
                "abi": 4,
                "tile_plan": plan,
                "kernel": {
                    "name": "mk_dsv41_moe_layer_sk",
                    "kernel_type": "mix",
                    "blocks": blocks,
                    "workspace_sizes": [_WORKSPACE_BYTES],
                    "sync_all": False,
                    "no_dcci": False,
                },
            },
        )
        _BUNDLE_CACHE[b_key] = bundle

    with no_dispatch():
        out_hc = torch.empty((out_rows, H), dtype=torch.bfloat16, device=x_hc.device)

    capture.record(
        OpNode.from_capture(
            "mk_dsv41_moe_layer_sk",
            [
                meta,
                x_hc,
                hc_pre,
                hc_post,
                hc_comb,
                norm_w,
                router_w,
                router_bias,
                shd_w13,
                shd_w13_sc,
                shd_w2,
                shd_w2_sc,
                w13_nz,
                w13_sc_mx,
                w2_nz,
                w2_sc_mx,
                peer_ptrs,
                zero_gm,
                sync_buf,
            ],
            [out_hc],
            bundle,
        )
    )
    try:
        capture.retain_output(out_hc)
    except RuntimeError:
        pass
    return out_hc
