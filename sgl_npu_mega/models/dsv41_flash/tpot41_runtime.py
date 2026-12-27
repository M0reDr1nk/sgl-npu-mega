# SPDX-License-Identifier: Apache-2.0
"""Native Ascend C TPOT41 runtime bridge for DeepSeek-V4.1-Flash in SGLang.

Integrates the compiled TPOT41 native Ascend C operators (``libmoe.so`` for
Pure-TP8 sym-288 zero-skew MXFP4 Mega-MoE + Stage-1 mHC + inline 1-RTT UB_MEM
AllReduce, and ``libhc.so`` for Dual-BF16 Cube Stage-0 mHC + Sinkhorn) directly
into SGLang's native ``torch.npu.NPUGraph`` without BladeRT or TorchDispatchMode.
"""

from __future__ import annotations

import ctypes as ct
import gc
import hashlib
import json
import logging
import math
import os
import struct
import subprocess
import time
import types
from collections import deque
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

logger = logging.getLogger(__name__)

WORLD = 8
D = 5120
H = 2304
H_LOCAL = H // WORLD  # 288
E_TARGET = 384
E_DRAFT = 128
_ROOT_BYTES = 4108
_PTR = ct.c_void_p
_WIN_ARRAY = _PTR * WORLD

_SAFETENSOR_DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F8_E8M0": torch.uint8,
    "F8_E4M3": torch.uint8,
    "I8": torch.int8,
    "U8": torch.uint8,
    "F16": torch.float16,
}

_FFN_ARGTYPES = [
    ct.POINTER(_PTR),
    ct.c_uint,
    ct.c_uint,
    ct.c_float,
    ct.c_float,
    ct.c_float,
    ct.c_float,
    _PTR,
]

_DIRECT_REDUCE_SINGLETON: Tpot41DirectReduce | None = None
_ATTACHED_RUNTIME_ATTR = "_sgl_npu_mega_tpot41_rt"
_ATTACHED_DRAFT_RUNTIME_ATTR = "_sgl_npu_mega_tpot41_draft_rt"
_MTE64_EMBED_MARKERS: dict[int, torch.Tensor] = {}
_MTE64_EXPAND_HC_HOOKED: bool = False
_LR_K_FUSED_SENTINEL = object()


def resolve_tpot41_build_dir() -> Path:
    """Locate (or build) the directory containing compiled TPOT41 ``lib*.so`` kernels."""
    candidates: list[Path] = []
    env_dir = os.environ.get("MK_TPOT41_BUILD_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    vendored_csrc = (
        Path(__file__).resolve().parents[2]
        / "operators"
        / "ascendc"
        / "tpot41_csrc"
    )
    candidates.append(vendored_csrc / "build")
    candidates.append(Path("/home/xupengpeng/dsv41-sglang-mk/tpot41/csrc/build"))

    for cand in candidates:
        if (cand / "libmoe.so").is_file() and (cand / "libhc.so").is_file():
            return cand.resolve()

    build_sh = vendored_csrc / "build.sh"
    if build_sh.is_file():
        logger.info("[sgl_npu_mega][tpot41] Compiling native Ascend C kernels via %s", build_sh)
        subprocess.run(["/bin/bash", str(build_sh)], cwd=str(vendored_csrc), check=True)
        out_dir = vendored_csrc / "build"
        if (out_dir / "libmoe.so").is_file() and (out_dir / "libhc.so").is_file():
            return out_dir.resolve()

    raise FileNotFoundError(
        f"TPOT41 libmoe.so/libhc.so not found in {[str(c) for c in candidates]}"
    )


def _alloc_aligned(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, align: int = 64
) -> torch.Tensor:
    elem = torch.empty((), dtype=dtype).element_size()
    pad_elems = align // elem + 1
    numel = 1
    for s in shape:
        numel *= s
    raw = torch.empty((numel + pad_elems,), dtype=dtype, device=device)
    rem = raw.data_ptr() % align
    off = 0 if rem == 0 else (align - rem) // elem
    return raw[off : off + numel].view(shape)


def _mx4_lut(device: torch.device) -> torch.Tensor:
    pos = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cpu")
    codes = torch.cat((pos, -pos)).to(torch.float8_e4m3fn).view(torch.uint8)
    byte = torch.arange(256, device="cpu")
    return torch.stack((codes[byte & 15], codes[byte >> 4])).to(device).contiguous()


def _mx4_hybrid_lut(device: torch.device) -> torch.Tensor:
    """25x256B LUT for Wave-9 Single-Weight Hybrid W13 (FP8 + lossless 6-way FP4):
      [0..1]   : legacy dec_lo / dec_hi (FP4x2 -> FP8, used by W2 & native W13 FP8 unpack)
      [2..7]   : split6_lo[0..5] (FP8 -> FP4 nibble bits 0..3)
      [8..13]  : split6_hi[0..5] (FP8 -> FP4 nibble bits 4..7)
      [14..15] : idx_even, idx_odd (pack 256B -> 128B even/odd bytes)
      [16..21] : shift_lut[0..5] (E8M0 scale offsets -8,-5,-2,+1,+4,+7 clamped to [0,254])
      [22..24] : idx_even_k32, idx_odd_k32, even_byte_flag (native MX4Code -> FP8 fractal unpack)
    """
    dec = _mx4_lut(torch.device("cpu")).reshape(2, 256)
    val_to_code = {v: i for i, v in enumerate((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))}
    lut_lo = [[0] * 256 for _ in range(6)]
    lut_hi = [[0] * 256 for _ in range(6)]
    for b in range(256):
        sgn = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 15 and man == 7:
            continue
        v = sgn * ((man / 8.0) * (2.0 ** -6) if exp == 0 else (1.0 + man / 8.0) * (2.0 ** (exp - 7)))
        neg = v < 0.0
        rem = int(round(abs(v) * 512.0))
        digits = [0] * 6
        for k in range(5):
            r = rem & 7
            rem >>= 3
            if r <= 4:
                digits[k] = r
            else:
                digits[k] = r - 8
                rem += 1
        if rem in (5, 7):
            digits[5] = rem + 1
            digits[4] -= 8
        else:
            digits[5] = rem
        for k in range(6):
            d = -digits[k] if neg else digits[k]
            c = 0 if d == 0 else ((8 if d < 0 else 0) | val_to_code[abs(d) * 0.5])
            lut_lo[k][b] = c
            lut_hi[k][b] = c << 4

    idx_e = [((2 * i) if i < 128 else 0) for i in range(256)]
    idx_o = [((2 * i + 1) if i < 128 else 0) for i in range(256)]
    shift_luts = [[max(0, min(254, b + off)) for b in range(256)] for off in (-8, -5, -2, 1, 4, 7)]
    idx_even_k32 = [32 * (i >> 5) + ((i & 31) >> 1) for i in range(256)]
    idx_odd_k32 = [32 * (i >> 5) + 16 + ((i & 31) >> 1) for i in range(256)]
    even_flag = [i & 1 for i in range(256)]
    rows_23 = torch.tensor(
        lut_lo + lut_hi + [idx_e, idx_o] + shift_luts + [idx_even_k32, idx_odd_k32, even_flag],
        dtype=torch.uint8,
    )
    out = _alloc_aligned((25, 256), torch.uint8, device, 512)
    out.copy_(torch.cat([dec, rows_23], dim=0))
    return out


def _quantize_e2m1_e8m0(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize FP32 [N, K] (K%32==0) to hardware MXFP4 (packed E2M1 + E8M0), matching vocab.asc:vf_mx4_encode_256."""
    y = x.float().contiguous().unflatten(-1, (-1, 32))
    mag = y.abs()
    peak = mag.amax(-1, keepdim=True).clamp_min_(1.0e-4)
    q_bits = (peak * (1.0 / 6.0)).view(torch.int32)
    exps = (q_bits + 0x7FFFFF) >> 23
    inv = ((254 - exps) << 23).view(torch.float32)
    a = mag * inv
    c = (
        (a >= 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a >= 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a >= 2.5).to(torch.uint8)
        + (a >= 3.5).to(torch.uint8)
        + (a >= 5.0).to(torch.uint8)
    )
    sign = (y < 0.0).to(torch.uint8) << 3
    nib = (c | sign).reshape(x.shape[0], -1, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
    return packed, exps.squeeze(-1).to(torch.uint8).contiguous()


def _quantize_e4m3_e8m0(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    y = x.float().contiguous().unflatten(-1, (-1, 32))
    mag = y.abs()
    peak = mag.amax(-1, keepdim=True).clamp_min_(1.0e-4).view(torch.int32)
    scale = (peak >> 23) - 8 + ((peak & 0x7FFFFF) > 0x600000).int()
    bits = mag.view(torch.int32)
    nearest = (bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20
    normal = nearest - ((scale - 7) << 3)
    spacing = ((scale - 9) << 23).view(torch.float32)
    small = (mag / spacing).round().int()
    code = torch.where((bits >> 23) < scale - 6, small, normal)
    sign = (y.view(torch.int32) >> 24) & 128
    return (code | sign).to(torch.uint8).reshape_as(x), scale.squeeze(-1).to(torch.uint8)


@torch.no_grad()
def _pack_codes_scales_nz(
    raw: torch.Tensor, scales: torch.Tensor, tn: int
) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = raw.shape
    nt, kt, n16 = n // tn, k // 256, tn // 16
    b = (
        raw.reshape(nt, n16, 16, kt, 8, 32)
        .permute(0, 3, 4, 1, 2, 5)
        .contiguous()
        .view(nt, kt, tn * 256)
    )
    sb = (
        scales.reshape(nt, n16, 16, kt, 4, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
        .view(nt, kt, (tn * 256) // 32)
    )
    return b, sb


def _build_rope_table(
    cfg: Any, compressed: bool, max_len: int, device: torch.device
) -> torch.Tensor:
    d = int(getattr(cfg, "qk_rope_head_dim", 64))
    theta = float(
        getattr(cfg, "compress_rope_theta", 160000.0)
        if compressed
        else getattr(cfg, "rope_theta", 10000.0)
    )
    lane = torch.arange(d // 2, dtype=torch.float32, device=device)
    freq = 1.0 / (theta ** (lane * 2.0 / d))
    rs = getattr(cfg, "rope_scaling", None) or {}
    orig_len = int(rs.get("original_max_position_embeddings", 0)) if isinstance(rs, dict) else 0
    if compressed and orig_len > 0:
        factor = float(rs.get("factor", 16.0))
        beta_fast = float(rs.get("beta_fast", 32.0))
        beta_slow = float(rs.get("beta_slow", 1.0))

        def _cutoff(turns: float) -> float:
            return d * math.log(orig_len / (2.0 * math.pi * turns)) / (2.0 * math.log(theta))

        lo = max(math.floor(_cutoff(beta_fast)), 0)
        hi = min(math.ceil(_cutoff(beta_slow)), d - 1)
        ramp = ((lane - lo) / max(hi - lo, 1e-3)).clamp(0.0, 1.0)
        freq = freq * (1.0 - ramp) + (freq / factor) * ramp
    pos = torch.arange(int(max_len) + 8, dtype=torch.float32, device=device)
    phase = torch.outer(pos, freq)
    return torch.stack((phase.cos(), phase.sin()), dim=1).contiguous()


@torch.no_grad()
def _pack_fn_dual(fn: torch.Tensor) -> torch.Tensor:
    f32 = fn.float().contiguous()
    hi = f32.to(torch.bfloat16)
    lo = (f32 - hi.float()).to(torch.bfloat16)
    return torch.cat([hi, lo], dim=0).contiguous()


def _dequant_fp8_slice(raw: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = raw.shape
    r, c = scale.shape
    block = n // r
    if block not in (32, 128) or n != r * block or k != c * block:
        raise ValueError(f"Unsupported FP8 block geometry: raw={tuple(raw.shape)}, scale={tuple(scale.shape)}")
    factors = torch.exp2(scale.float() - 127.0).masked_fill_(scale == 255, float("nan"))
    x = raw.view(torch.float8_e4m3fn).float().reshape(r, block, c, block)
    return (x * factors[:, None, :, None]).reshape(n, k).to(torch.bfloat16).contiguous()


@torch.no_grad()
def redistribute_sym288(
    w13_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    group: Any,
    *,
    native_mx4_w13: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Redistribute 48 rank-local experts into uniform 288-channel TP8 sym-288 NZ panels (8x less disk I/O)."""
    ep = int(w13_q.shape[0])  # 48
    u8_13, s8_13 = w13_q.view(torch.uint8), w13_s.view(torch.uint8)
    wq2 = u8_13.view(ep, 2, WORLD, H_LOCAL, D // 2).permute(2, 0, 1, 3, 4).contiguous()
    ws2 = s8_13.view(ep, 2, WORLD, H_LOCAL, D // 32).permute(2, 0, 1, 3, 4).contiguous()

    if native_mx4_w13:
        bm_s = wq2[:, :, :, :256, :].reshape(WORLD * ep * 4, 8, 16, 10, 8, 32).permute(0, 3, 4, 1, 2, 5).reshape(WORLD, -1).contiguous()
        bm_r = torch.empty_like(bm_s)
        dist.all_to_all_single(bm_r, bm_s, group=group)
        del bm_s

        bt_s = wq2[:, :, :, 256:, :].reshape(WORLD * ep, 4, 16, 10, 8, 32).permute(0, 3, 4, 1, 2, 5).reshape(WORLD, -1).contiguous()
        del wq2
        bt_r = torch.empty_like(bt_s)
        dist.all_to_all_single(bt_r, bt_s, group=group)
        del bt_s
        b = torch.cat([bm_r.reshape(-1), bt_r.reshape(-1)], dim=0).view(ep, 2 * H // 64, D // 256, 8192).contiguous()
        del bm_r, bt_r

        sbm_s = ws2[:, :, :, :256, :].reshape(WORLD, ep, 4, 8, 16, 10, 8, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(WORLD, -1).contiguous()
        sbm_r = torch.empty_like(sbm_s)
        dist.all_to_all_single(sbm_r, sbm_s, group=group)
        del sbm_s
        sbt_s = ws2[:, :, :, 256:, :].reshape(WORLD, ep, 1, 4, 16, 10, 8, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(WORLD, -1).contiguous()
        del ws2
        sbt_r = torch.empty_like(sbt_s)
        dist.all_to_all_single(sbt_r, sbt_s, group=group)
        del sbt_s
        sb = torch.cat([sbm_r.reshape(-1), sbt_r.reshape(-1)], dim=0).view(ep, 2 * H // 64, D // 256, 512).contiguous()
        del sbm_r, sbt_r
    else:
        wqm = wq2[:, :, :, :256, :].reshape(WORLD * ep * 4, 8, 2, 8, 20, 8, 16).permute(0, 4, 5, 1, 3, 6, 2).contiguous()
        lo, hi = wqm[..., 0], wqm[..., 1]
        bm_s = torch.stack(((lo & 15) | ((hi & 15) << 4), ((lo >> 4) & 15) | (hi & 240)), dim=-1).reshape(WORLD, -1).contiguous()
        del wqm, lo, hi
        bm_r = torch.empty_like(bm_s)
        dist.all_to_all_single(bm_r, bm_s, group=group)
        del bm_s

        wqt = wq2[:, :, :, 256:, :].reshape(WORLD * ep, 4, 2, 8, 20, 8, 16).permute(0, 4, 5, 1, 3, 6, 2).contiguous()
        del wq2
        lot, hit = wqt[..., 0], wqt[..., 1]
        bt_s = torch.stack(((lot & 15) | ((hit & 15) << 4), ((lot >> 4) & 15) | (hit & 240)), dim=-1).reshape(WORLD, -1).contiguous()
        del wqt, lot, hit
        bt_r = torch.empty_like(bt_s)
        dist.all_to_all_single(bt_r, bt_s, group=group)
        del bt_s
        b = torch.cat([bm_r.reshape(-1), bt_r.reshape(-1)], dim=0).view(ep, 2 * H // 64, D // 256, 8192).contiguous()
        del bm_r, bt_r

        sbm_s = ws2[:, :, :, :256, :].reshape(WORLD, ep, 4, 8, 16, 20, 4, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(WORLD, -1).contiguous()
        sbm_r = torch.empty_like(sbm_s)
        dist.all_to_all_single(sbm_r, sbm_s, group=group)
        del sbm_s
        sbt_s = ws2[:, :, :, 256:, :].reshape(WORLD, ep, 1, 4, 16, 20, 4, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(WORLD, -1).contiguous()
        del ws2
        sbt_r = torch.empty_like(sbt_s)
        dist.all_to_all_single(sbt_r, sbt_s, group=group)
        del sbt_s
        sb = torch.cat([sbm_r.reshape(-1), sbt_r.reshape(-1)], dim=0).view(ep, 2 * H // 64, D // 256, 512).contiguous()
        del sbm_r, sbt_r

    u8_2, s8_2 = w2_q.view(torch.uint8), w2_s.view(torch.uint8)
    w2q = u8_2.view(ep, 64, 5, 2, 8, WORLD, 9, 16).permute(5, 0, 1, 6, 2, 4, 7, 3).contiguous()
    lo2, hi2 = w2q[..., 0], w2q[..., 1]
    db_s = torch.stack(((lo2 & 15) | ((hi2 & 15) << 4), ((lo2 >> 4) & 15) | (hi2 & 240)), dim=-1).reshape(WORLD, -1).contiguous()
    del w2q, lo2, hi2
    db_r = torch.empty_like(db_s)
    dist.all_to_all_single(db_r, db_s, group=group)
    del db_s
    db = db_r.view(ep, D // 64, H // 256, 8192).contiguous()

    w2s = F.pad(s8_2.view(ep, D, WORLD, 9).permute(2, 0, 1, 3), (0, 1), value=127).contiguous()
    dsb_s = w2s.view(WORLD, ep, 64, 5, 16, 5, 2).permute(0, 1, 2, 3, 5, 4, 6).reshape(WORLD, -1).contiguous()
    del w2s
    dsb_r = torch.empty_like(dsb_s)
    dist.all_to_all_single(dsb_r, dsb_s, group=group)
    del dsb_s
    dsb = dsb_r.view(ep * WORLD, 64, 800).contiguous()
    return b, sb, db, dsb


@torch.no_grad()
def pack_sym288_local(
    w13_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    *,
    native_mx4_w13: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack rank-local Pure-TP8 MXFP4 slices directly into TPOT41 sym-288 NZ layout (zero all_to_all).

    Args:
        w13_q: uint8 [E, 2, 288, 2560]  (w1 then w3, rank's 288-channel slice)
        w13_s: uint8 [E, 2, 288, 160]   (E8M0 scales for w1 then w3)
        w2_q:  uint8 [E, 5120, 144]     (w2, rank's 288/2-byte slice)
        w2_s:  uint8 [E, 5120, 9]       (E8M0 scales for w2, 288/32=9 groups)
    """
    e = int(w13_q.shape[0])
    assert w13_q.shape == (e, 2, H_LOCAL, D // 2), f"bad w13_q shape {tuple(w13_q.shape)}"
    assert w13_s.shape == (e, 2, H_LOCAL, D // 32), f"bad w13_s shape {tuple(w13_s.shape)}"
    assert w2_q.shape == (e, D, H_LOCAL // 2), f"bad w2_q shape {tuple(w2_q.shape)}"
    assert w2_s.shape == (e, D, H_LOCAL // 32), f"bad w2_s shape {tuple(w2_s.shape)}"

    if native_mx4_w13:
        bm = (
            w13_q[:, :, :256, :]
            .reshape(e * 4, 8, 16, 10, 8, 32)
            .permute(0, 3, 4, 1, 2, 5)
            .reshape(-1)
        )
        bt = (
            w13_q[:, :, 256:, :]
            .reshape(e, 4, 16, 10, 8, 32)
            .permute(0, 3, 4, 1, 2, 5)
            .reshape(-1)
        )
        b = torch.cat([bm, bt], dim=0).view(e // 8, 2 * H // 64, D // 256, 8192).contiguous()
        del bm, bt

        sbm = (
            w13_s[:, :, :256, :]
            .reshape(e, 4, 8, 16, 10, 8, 2)
            .permute(0, 1, 4, 2, 5, 3, 6)
            .reshape(-1)
        )
        sbt = (
            w13_s[:, :, 256:, :]
            .reshape(e, 1, 4, 16, 10, 8, 2)
            .permute(0, 1, 4, 2, 5, 3, 6)
            .reshape(-1)
        )
        sb = torch.cat([sbm, sbt], dim=0).view(e // 8, 2 * H // 64, D // 256, 512).contiguous()
        del sbm, sbt
    else:
        wqm = (
            w13_q[:, :, :256, :]
            .reshape(e * 4, 8, 2, 8, 20, 8, 16)
            .permute(0, 4, 5, 1, 3, 6, 2)
            .contiguous()
        )
        lo, hi = wqm[..., 0], wqm[..., 1]
        bm = torch.stack(
            ((lo & 15) | ((hi & 15) << 4), ((lo >> 4) & 15) | (hi & 240)), dim=-1
        ).reshape(-1)
        del wqm, lo, hi

        wqt = (
            w13_q[:, :, 256:, :]
            .reshape(e, 4, 2, 8, 20, 8, 16)
            .permute(0, 4, 5, 1, 3, 6, 2)
            .contiguous()
        )
        lot, hit = wqt[..., 0], wqt[..., 1]
        bt = torch.stack(
            ((lot & 15) | ((hit & 15) << 4), ((lot >> 4) & 15) | (hit & 240)), dim=-1
        ).reshape(-1)
        del wqt, lot, hit
        b = torch.cat([bm, bt], dim=0).view(e // 8, 2 * H // 64, D // 256, 8192).contiguous()
        del bm, bt

        sbm = (
            w13_s[:, :, :256, :]
            .reshape(e, 4, 8, 16, 20, 4, 2)
            .permute(0, 1, 4, 2, 5, 3, 6)
            .reshape(-1)
        )
        sbt = (
            w13_s[:, :, 256:, :]
            .reshape(e, 1, 4, 16, 20, 4, 2)
            .permute(0, 1, 4, 2, 5, 3, 6)
            .reshape(-1)
        )
        sb = torch.cat([sbm, sbt], dim=0).view(e // 8, 2 * H // 64, D // 256, 512).contiguous()
        del sbm, sbt

    w2q = (
        w2_q.view(e, 64, 5, 2, 8, 9, 16)
        .permute(0, 1, 5, 2, 4, 6, 3)
        .contiguous()
    )
    lo2, hi2 = w2q[..., 0], w2q[..., 1]
    db = (
        torch.stack(
            ((lo2 & 15) | ((hi2 & 15) << 4), ((lo2 >> 4) & 15) | (hi2 & 240)), dim=-1
        )
        .reshape(e // 8, D // 64, H // 256, 8192)
        .contiguous()
    )
    del w2q, lo2, hi2

    w2s = F.pad(w2_s, (0, 1), value=127).contiguous()
    dsb = (
        w2s.view(e, 64, 5, 16, 5, 2)
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(e, 64, 800)
        .contiguous()
    )
    del w2s
    return b, sb, db, dsb


class _SafetensorSliceReader:
    """Minimal mmap reader pulling only a rank's TP8 slice from safetensors."""

    def __init__(self, model_dir: str | Path):
        self.root = Path(model_dir)
        idx_path = self.root / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing {idx_path}")
        raw_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        # Canonicalize keys (strip optional 'model.', unify 'mlp' -> 'ffn', 'weight_scale_inv' -> 'scale')
        self.key_map: dict[str, tuple[str, str]] = {}
        for orig_k, fname in raw_map.items():
            ck = (
                orig_k.removeprefix("model.")
                .replace("self_attn", "attn")
                .replace("mlp", "ffn")
                .replace("weight_scale_inv", "scale")
            )
            self.key_map[ck] = (fname, orig_k)
        self._files: dict[str, torch.Tensor] = {}
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}

    def _open(self, fname: str) -> None:
        if fname in self._files:
            return
        p = self.root / fname
        size = p.stat().st_size
        with p.open("rb") as fp:
            (hlen,) = struct.unpack("<Q", fp.read(8))
            header = json.loads(fp.read(hlen))
        header.pop("__metadata__", None)
        self._headers[fname] = (8 + hlen, header)
        self._files[fname] = torch.from_file(str(p), shared=False, size=size, dtype=torch.uint8)

    def get(self, canonical_key: str) -> tuple[torch.Tensor, str]:
        fname, orig_k = self.key_map[canonical_key]
        self._open(fname)
        offset, header = self._headers[fname]
        entry = header[orig_k]
        typ, shape = entry["dtype"], entry["shape"]
        start, end = entry["data_offsets"]
        t = self._files[fname][offset + start : offset + end].view(_SAFETENSOR_DTYPES[typ]).view(shape)
        return t, typ

    def load_layer_tp8_moe(
        self,
        layer_id: int,
        rank: int,
        device: torch.device,
        group: Any = None,
        *,
        native_mx4_w13: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load one layer's TP8 MXFP4 sym-288 experts (48 local experts + all_to_all -> 8x less disk I/O) + shared expert."""
        lo = rank * H_LOCAL
        hi = lo + H_LOCAL
        pfx = f"layers.{layer_id}.ffn.experts."

        if group is not None:
            ep = E_TARGET // WORLD  # 48
            first_e = rank * ep
            w13_q_cpu = torch.empty((ep, 2, H, D // 2), dtype=torch.uint8)
            w13_s_cpu = torch.empty((ep, 2, H, D // 32), dtype=torch.uint8)
            w2_q_cpu = torch.empty((ep, D, H // 2), dtype=torch.uint8)
            w2_s_cpu = torch.empty((ep, D, H // 32), dtype=torch.uint8)
            for j in range(ep):
                e = first_e + j
                t1, _ = self.get(f"{pfx}{e}.w1.weight")
                t3, _ = self.get(f"{pfx}{e}.w3.weight")
                s1, _ = self.get(f"{pfx}{e}.w1.scale")
                s3, _ = self.get(f"{pfx}{e}.w3.scale")
                t2, _ = self.get(f"{pfx}{e}.w2.weight")
                s2, _ = self.get(f"{pfx}{e}.w2.scale")
                w13_q_cpu[j, 0].copy_(t1.view(torch.uint8))
                w13_q_cpu[j, 1].copy_(t3.view(torch.uint8))
                w13_s_cpu[j, 0].copy_(s1.view(torch.uint8))
                w13_s_cpu[j, 1].copy_(s3.view(torch.uint8))
                w2_q_cpu[j].copy_(t2.view(torch.uint8))
                w2_s_cpu[j].copy_(s2.view(torch.uint8))
            b, sb, db, dsb = redistribute_sym288(
                w13_q_cpu.to(device),
                w13_s_cpu.to(device),
                w2_q_cpu.to(device),
                w2_s_cpu.to(device),
                group,
                native_mx4_w13=native_mx4_w13,
            )
            del w13_q_cpu, w13_s_cpu, w2_q_cpu, w2_s_cpu
        else:
            lo_b = rank * (H_LOCAL // 2)
            hi_b = lo_b + (H_LOCAL // 2)
            lo_s = rank * (H_LOCAL // 32)
            hi_s = lo_s + (H_LOCAL // 32)
            w13_q_cpu = torch.empty((E_TARGET, 2, H_LOCAL, D // 2), dtype=torch.uint8)
            w13_s_cpu = torch.empty((E_TARGET, 2, H_LOCAL, D // 32), dtype=torch.uint8)
            w2_q_cpu = torch.empty((E_TARGET, D, H_LOCAL // 2), dtype=torch.uint8)
            w2_s_cpu = torch.empty((E_TARGET, D, H_LOCAL // 32), dtype=torch.uint8)
            for e in range(E_TARGET):
                t1, _ = self.get(f"{pfx}{e}.w1.weight")
                t3, _ = self.get(f"{pfx}{e}.w3.weight")
                s1, _ = self.get(f"{pfx}{e}.w1.scale")
                s3, _ = self.get(f"{pfx}{e}.w3.scale")
                t2, _ = self.get(f"{pfx}{e}.w2.weight")
                s2, _ = self.get(f"{pfx}{e}.w2.scale")
                w13_q_cpu[e, 0].copy_(t1.view(torch.uint8)[lo:hi])
                w13_q_cpu[e, 1].copy_(t3.view(torch.uint8)[lo:hi])
                w13_s_cpu[e, 0].copy_(s1.view(torch.uint8)[lo:hi])
                w13_s_cpu[e, 1].copy_(s3.view(torch.uint8)[lo:hi])
                w2_q_cpu[e].copy_(t2.view(torch.uint8)[:, lo_b:hi_b])
                w2_s_cpu[e].copy_(s2.view(torch.uint8)[:, lo_s:hi_s])
            b, sb, db, dsb = pack_sym288_local(
                w13_q_cpu.to(device),
                w13_s_cpu.to(device),
                w2_q_cpu.to(device),
                w2_s_cpu.to(device),
                native_mx4_w13=native_mx4_w13,
            )
            del w13_q_cpu, w13_s_cpu, w2_q_cpu, w2_s_cpu

        # Shared expert BF16 shards: shup [576, 5120], shdown [5120, 288]
        spfx = f"layers.{layer_id}.ffn.shared_experts."
        sh_parts = []
        for wn in ("w1", "w3"):
            sw, styp = self.get(f"{spfx}{wn}.weight")
            if styp == "F8_E4M3":
                ssc, _ = self.get(f"{spfx}{wn}.scale")
                blk = sw.shape[0] // ssc.shape[0]
                if lo % blk == 0 and hi % blk == 0:
                    sh_parts.append(
                        _dequant_fp8_slice(
                            sw[lo:hi].contiguous().to(device),
                            ssc[lo // blk : hi // blk].contiguous().to(device),
                        )
                    )
                else:
                    row_lo = (lo // blk) * blk
                    row_hi = ((hi + blk - 1) // blk) * blk
                    span = _dequant_fp8_slice(
                        sw[row_lo:row_hi].contiguous().to(device),
                        ssc[row_lo // blk : row_hi // blk].contiguous().to(device),
                    )
                    sh_parts.append(span[lo - row_lo : hi - row_lo].contiguous())
            else:
                sh_parts.append(sw[lo:hi].to(torch.bfloat16).contiguous().to(device))
        shup = torch.cat(sh_parts, dim=0).contiguous()

        sw2, styp2 = self.get(f"{spfx}w2.weight")
        if styp2 == "F8_E4M3":
            ssc2, _ = self.get(f"{spfx}w2.scale")
            blk2 = sw2.shape[1] // ssc2.shape[1]
            # Handle block=128 (or 32) cleanly by slicing aligned scale columns
            if lo % blk2 == 0 and hi % blk2 == 0:
                shdown = _dequant_fp8_slice(
                    sw2[:, lo:hi].contiguous().to(device),
                    ssc2[:, lo // blk2 : hi // blk2].contiguous().to(device),
                )
            else:
                # General fallback (e.g. block=128 where 288 % 128 != 0): dequant aligned span then slice
                col_lo = (lo // blk2) * blk2
                col_hi = ((hi + blk2 - 1) // blk2) * blk2
                full_span = _dequant_fp8_slice(
                    sw2[:, col_lo:col_hi].contiguous().to(device),
                    ssc2[:, col_lo // blk2 : col_hi // blk2].contiguous().to(device),
                )
                shdown = full_span[:, lo - col_lo : hi - col_lo].contiguous()
        else:
            shdown = sw2[:, lo:hi].to(torch.bfloat16).contiguous().to(device)
        return b, sb, db, dsb, shup, shdown

    def _load_proj_mx8_slice(
        self,
        keys: tuple[str, ...],
        axis: int | None,
        rank: int,
        tn: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load FP8 (or BF16) projection slices directly into TPOT41 MXFP8 NZ (b, sb)."""
        raws, scs = [], []
        all_fp8 = True
        for k in keys:
            w, typ = self.get(f"{k}.weight")
            if axis is not None:
                span = w.size(axis) // WORLD
                w = w.narrow(axis, rank * span, span)
            if typ == "F8_E4M3":
                sc, _ = self.get(f"{k}.scale")
                if axis is not None:
                    sc_span = sc.size(axis) // WORLD
                    sc = sc.narrow(axis, rank * sc_span, sc_span)
                bn = w.size(0) // sc.size(0)
                if bn not in (32, 128) or w.shape != (sc.size(0) * bn, sc.size(1) * bn):
                    raise ValueError(f"Unsupported FP8 scale geometry for {k}: {w.shape} vs {sc.shape}")
                s32 = sc.contiguous().repeat_interleave(bn, dim=0)
                if bn != 32:
                    s32 = s32.repeat_interleave(bn // 32, dim=1)
                raws.append(w.contiguous())
                scs.append(s32)
            else:
                all_fp8 = False
                raws.append(w.contiguous())
        if all_fp8:
            raw_cat = raws[0] if len(raws) == 1 else torch.cat(raws, dim=0).contiguous()
            sc_cat = scs[0] if len(scs) == 1 else torch.cat(scs, dim=0).contiguous()
            b, sb = _pack_codes_scales_nz(raw_cat.to(device), sc_cat.to(device), tn)
            return b, sb
        w_cat = (raws[0] if len(raws) == 1 else torch.cat(raws, dim=0)).contiguous()
        raw_q, sc_q = _quantize_e4m3_e8m0(w_cat)
        b, sb = _pack_codes_scales_nz(raw_q.to(device), sc_q.to(device), tn)
        return b, sb

    def load_layer_tp8_normal_attn(
        self, layer_id: int, rank: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Pack one Normal Attention layer's MXFP8 weights (24.6 MB/layer) from safetensors."""
        pfx = f"layers.{layer_id}.attn."
        b_in, sb_in = self._load_proj_mx8_slice((f"{pfx}wq_a", f"{pfx}wkv"), None, rank, 64, device)
        b_q, sb_q = self._load_proj_mx8_slice((f"{pfx}wq_b",), 0, rank, 128, device)
        b_a, sb_a = self._load_proj_mx8_slice((f"{pfx}wo_a",), 0, rank, 32, device)
        b_b, sb_b = self._load_proj_mx8_slice((f"{pfx}wo_b",), 1, rank, 80, device)
        return dict(
            b_in=b_in, sb_in=sb_in,
            b_q=b_q, sb_q=sb_q,
            b_a=b_a, sb_a=sb_a,
            b_b=b_b, sb_b=sb_b,
        )

    def load_draft_stage_tp8(
        self, stage_id: int, rank: int, device: torch.device, group: Any
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Load one DSpark draft stage's TP8 DraftMoE (128E) + DraftAttn MXFP8 weights."""
        ep = E_DRAFT // WORLD  # 16
        first_e = rank * ep
        pfx = f"mtp.{stage_id}.ffn.experts."
        w13_q = torch.empty((ep, 2, H, D // 2), dtype=torch.uint8)
        w13_s = torch.empty((ep, 2, H, D // 32), dtype=torch.uint8)
        w2_q = torch.empty((ep, D, H // 2), dtype=torch.uint8)
        w2_s = torch.empty((ep, D, H // 32), dtype=torch.uint8)
        for j in range(ep):
            e = first_e + j
            w13_q[j, 0].copy_(self.get(f"{pfx}{e}.w1.weight")[0].view(torch.uint8))
            w13_q[j, 1].copy_(self.get(f"{pfx}{e}.w3.weight")[0].view(torch.uint8))
            w13_s[j, 0].copy_(self.get(f"{pfx}{e}.w1.scale")[0].view(torch.uint8))
            w13_s[j, 1].copy_(self.get(f"{pfx}{e}.w3.scale")[0].view(torch.uint8))
            w2_q[j].copy_(self.get(f"{pfx}{e}.w2.weight")[0].view(torch.uint8))
            w2_s[j].copy_(self.get(f"{pfx}{e}.w2.scale")[0].view(torch.uint8))

        b_mx, sb_mx = _draft_nd_to_mx80(w13_q.view(ep, 2 * H, D // 2).to(device), w13_s.view(ep, 2 * H, D // 32).to(device))
        del w13_q, w13_s
        b = _draft_redistribute_bank(b_mx.view(ep, 2 * H // 64, D // 256, 8192), ep, E_DRAFT, True, False, rank, group)
        del b_mx
        sb = _draft_redistribute_bank(sb_mx.view(ep, 2 * H // 64, D // 256, 512), ep, E_DRAFT, True, True, rank, group)
        del sb_mx

        db_mx, dsb_mx = _draft_nd_to_mx80(w2_q.to(device), w2_s.to(device))
        del w2_q, w2_s
        db = _draft_redistribute_bank(db_mx.view(ep, D // 64, 9, 8192), ep, E_DRAFT, False, False, rank, group)
        del db_mx
        dsb = _draft_redistribute_bank(dsb_mx.view(ep, D // 64, 9, 512), ep, E_DRAFT, False, True, rank, group)
        del dsb_mx

        # Shared expert BF16 shards: shup [576, 5120], shdown [5120, 288]
        lo, hi = rank * H_LOCAL, (rank + 1) * H_LOCAL
        spfx = f"mtp.{stage_id}.ffn.shared_experts."
        sh_parts = []
        for wn in ("w1", "w3"):
            sw, styp = self.get(f"{spfx}{wn}.weight")
            if styp == "F8_E4M3":
                ssc, _ = self.get(f"{spfx}{wn}.scale")
                blk = sw.shape[0] // ssc.shape[0]
                row_lo, row_hi = (lo // blk) * blk, ((hi + blk - 1) // blk) * blk
                span = _dequant_fp8_slice(
                    sw[row_lo:row_hi].contiguous().to(device),
                    ssc[row_lo // blk : row_hi // blk].contiguous().to(device),
                )
                sh_parts.append(span[lo - row_lo : hi - row_lo].contiguous())
            else:
                sh_parts.append(sw[lo:hi].to(torch.bfloat16).contiguous().to(device))
        shup = torch.cat(sh_parts, dim=0).contiguous()
        sw2, styp2 = self.get(f"{spfx}w2.weight")
        if styp2 == "F8_E4M3":
            ssc2, _ = self.get(f"{spfx}w2.scale")
            blk2 = sw2.shape[1] // ssc2.shape[1]
            col_lo, col_hi = (lo // blk2) * blk2, ((hi + blk2 - 1) // blk2) * blk2
            full_span = _dequant_fp8_slice(
                sw2[:, col_lo:col_hi].contiguous().to(device),
                ssc2[:, col_lo // blk2 : col_hi // blk2].contiguous().to(device),
            )
            shdown = full_span[:, lo - col_lo : hi - col_lo].contiguous()
        else:
            shdown = sw2[:, lo:hi].to(torch.bfloat16).contiguous().to(device)

        apfx = f"mtp.{stage_id}.attn."
        b_in, sb_in = self._load_proj_mx8_slice((f"{apfx}wq_a", f"{apfx}wkv"), None, rank, 64, device)
        b_q, sb_q = self._load_proj_mx8_slice((f"{apfx}wq_b",), 0, rank, 128, device)
        b_a, sb_a = self._load_proj_mx8_slice((f"{apfx}wo_a",), 0, rank, 64, device)
        b_b, sb_b = self._load_proj_mx8_slice((f"{apfx}wo_b",), 1, rank, 80, device)
        moe_w = dict(b=b, sb=sb, db=db, dsb=dsb, shup=shup, shdown=shdown)
        attn_w = dict(b_in=b_in, sb_in=sb_in, b_q=b_q, sb_q=sb_q, b_a=b_a, sb_a=sb_a, b_b=b_b, sb_b=sb_b)
        return moe_w, attn_w

    def load_draft_stage_sym288_mb(
        self, stage_id: int, rank: int, device: torch.device, *, native_mx4_w13: bool = False
    ) -> dict[str, torch.Tensor]:
        """Pack one Draft stage's 128 experts into rank-local sym-288 MXFP4 (~37 MB/stage, zero all_to_all)."""
        lo, hi = rank * H_LOCAL, (rank + 1) * H_LOCAL
        lo_b, hi_b = rank * (H_LOCAL // 2), (rank + 1) * (H_LOCAL // 2)
        lo_s, hi_s = rank * (H_LOCAL // 32), (rank + 1) * (H_LOCAL // 32)
        pfx = f"mtp.{stage_id}.ffn.experts."
        w13_q = torch.empty((E_DRAFT, 2, H_LOCAL, D // 2), dtype=torch.uint8)
        w13_s = torch.empty((E_DRAFT, 2, H_LOCAL, D // 32), dtype=torch.uint8)
        w2_q = torch.empty((E_DRAFT, D, H_LOCAL // 2), dtype=torch.uint8)
        w2_s = torch.empty((E_DRAFT, D, H_LOCAL // 32), dtype=torch.uint8)
        for e in range(E_DRAFT):
            t1, _ = self.get(f"{pfx}{e}.w1.weight")
            t3, _ = self.get(f"{pfx}{e}.w3.weight")
            s1, _ = self.get(f"{pfx}{e}.w1.scale")
            s3, _ = self.get(f"{pfx}{e}.w3.scale")
            t2, _ = self.get(f"{pfx}{e}.w2.weight")
            s2, _ = self.get(f"{pfx}{e}.w2.scale")
            w13_q[e, 0].copy_(t1.view(torch.uint8)[lo:hi])
            w13_q[e, 1].copy_(t3.view(torch.uint8)[lo:hi])
            w13_s[e, 0].copy_(s1.view(torch.uint8)[lo:hi])
            w13_s[e, 1].copy_(s3.view(torch.uint8)[lo:hi])
            w2_q[e].copy_(t2.view(torch.uint8)[:, lo_b:hi_b])
            w2_s[e].copy_(s2.view(torch.uint8)[:, lo_s:hi_s])
        b, sb, db, dsb = pack_sym288_local(
            w13_q.to(device), w13_s.to(device), w2_q.to(device), w2_s.to(device),
            native_mx4_w13=native_mx4_w13,
        )
        return dict(b=b, sb=sb, db=db, dsb=dsb)

    def close(self) -> None:
        self._files.clear()
        self._headers.clear()


class _OpCmdBridge:
    """Routes TPOT41 AscendC kernel launches through ``torch_npu`` OpCommand async task queue."""

    def __init__(self, build_dir: Path):
        tq = os.environ.get("TASK_QUEUE_ENABLE", "2")
        force = os.environ.get("MK_TPOT41_OPCMD", "")
        want = (force == "1") or (force != "0" and tq != "0")
        so_path = build_dir / "libtpot41_opcmd.so"
        self.enabled = False
        self.lib = None
        if not want or not so_path.is_file():
            return
        lib = ct.CDLL(str(so_path.resolve(strict=True)))
        u32, u64, i32, f32 = ct.c_uint32, ct.c_uint64, ct.c_int, ct.c_float
        pp = ct.POINTER(_PTR)

        lib.opcmd_moe_ffn.argtypes = [_PTR, pp, i32, i32, f32, f32, f32, f32]
        lib.opcmd_moe_ffn.restype = i32
        lib.opcmd_draft_ffn.argtypes = [_PTR, pp, i32, i32, f32, f32, f32, f32, pp]
        lib.opcmd_draft_ffn.restype = i32
        lib.opcmd_hc_cube.argtypes = [_PTR, pp, u32, u32, u32, u32, u32, f32, f32, u32]
        lib.opcmd_hc_cube.restype = i32
        lib.opcmd_pa_gather_ori.argtypes = [_PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, u32]
        lib.opcmd_pa_gather_ori.restype = i32
        lib.opcmd_pa_gather_cmp.argtypes = [_PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, u32, u32, u32]
        lib.opcmd_pa_gather_cmp.restype = i32
        lib.opcmd_pa_scatter_ori.argtypes = [_PTR, _PTR, _PTR, _PTR, u32, u32, u64]
        lib.opcmd_pa_scatter_ori.restype = i32
        lib.opcmd_attn_hc_pa_comm.argtypes = [
            _PTR, pp, _PTR, _PTR, _PTR, u32, u32, u32, u32, u32, f32, u32, f32, f32, u32, u32, u32, pp
        ]
        lib.opcmd_attn_hc_pa_comm.restype = i32
        lib.opcmd_attn_pa_comm.argtypes = [_PTR, pp, u32, u32, u32, u32, f32, u32, u32, pp]
        lib.opcmd_attn_pa_comm.restype = i32
        lib.opcmd_draft_attn_pa_comm.argtypes = [
            _PTR, pp, _PTR, _PTR, u32, u32, u32, u32, f32, f32, f32, u32, u32, pp
        ]
        lib.opcmd_draft_attn_pa_comm.restype = i32
        self.has_draft_tail = hasattr(lib, "opcmd_draft_tail_mte")
        if self.has_draft_tail:
            lib.opcmd_draft_tail_mte.argtypes = [
                _PTR, pp, u32, u32, u32, u32, f32, u32, u32, u32, u32, pp
            ]
            lib.opcmd_draft_tail_mte.restype = i32
        self.has_vocab_logits = hasattr(lib, "opcmd_vocab_logits_mx8")
        if self.has_vocab_logits:
            lib.opcmd_vocab_logits_mx8.argtypes = [
                _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, u32, u32, u32
            ]
            lib.opcmd_vocab_logits_mx8.restype = i32
        self.has_engram_fused = hasattr(lib, "opcmd_hc_cube_engram") and hasattr(lib, "opcmd_engram_sgl_mte")
        if self.has_engram_fused:
            lib.opcmd_hc_cube_engram.argtypes = [_PTR, pp, u32, u32, u32, f32, f32, u32]
            lib.opcmd_hc_cube_engram.restype = i32
            lib.opcmd_engram_sgl_mte.argtypes = [_PTR, pp, u32, u32, pp]
            lib.opcmd_engram_sgl_mte.restype = i32
        self.has_engram_hash = hasattr(lib, "opcmd_engram_sgl_hash_mte")
        if self.has_engram_hash:
            lib.opcmd_engram_sgl_hash_mte.argtypes = [
                _PTR, pp, u32, u32, ct.c_int64, ct.c_int64, ct.c_int64, u32, u32, pp
            ]
            lib.opcmd_engram_sgl_hash_mte.restype = i32
        self.has_comm_embed = hasattr(lib, "opcmd_comm_sharded_embed")
        if self.has_comm_embed:
            lib.opcmd_comm_sharded_embed.argtypes = [_PTR, _PTR, _PTR, _PTR, u32, u32, u32, u32, pp]
            lib.opcmd_comm_sharded_embed.restype = i32
        self.has_head_input = hasattr(lib, "opcmd_head_input")
        if self.has_head_input:
            lib.opcmd_head_input.argtypes = [_PTR] * 9 + [u32, u32, u32, f32]
            lib.opcmd_head_input.restype = i32
        self.has_indexed_q_prologue = hasattr(lib, "opcmd_indexed_q_prologue")
        if self.has_indexed_q_prologue:
            lib.opcmd_indexed_q_prologue.argtypes = [_PTR, pp, u32, u32, u32, f32, f32, f32, u32, f32]
            lib.opcmd_indexed_q_prologue.restype = i32
        self.has_indexed_q_prologue_mb = hasattr(lib, "opcmd_indexed_q_prologue_mb")
        if self.has_indexed_q_prologue_mb:
            lib.opcmd_indexed_q_prologue_mb.argtypes = [_PTR, pp, u32, u32, f32, f32, f32, u32, f32]
            lib.opcmd_indexed_q_prologue_mb.restype = i32
        self.has_seed_sgl_mx8 = hasattr(lib, "opcmd_seed_sgl_mx8")
        if self.has_seed_sgl_mx8:
            lib.opcmd_seed_sgl_mx8.argtypes = [_PTR, pp, u32, f32, f32, u64]
            lib.opcmd_seed_sgl_mx8.restype = i32
        self.has_vocab_top1_mx8 = hasattr(lib, "opcmd_vocab_top1_mx8")
        if self.has_vocab_top1_mx8:
            lib.opcmd_vocab_top1_mx8.argtypes = [_PTR] * 7 + [u32, u32, u32, u32]
            lib.opcmd_vocab_top1_mx8.restype = i32
        self.has_vocab_top1_mx4 = hasattr(lib, "opcmd_vocab_top1_mx4")
        if self.has_vocab_top1_mx4:
            lib.opcmd_vocab_top1_mx4.argtypes = [_PTR] * 6 + [u32, u32, u32, u32]
            lib.opcmd_vocab_top1_mx4.restype = i32
        self.has_draft_attn_pa_ori = hasattr(lib, "opcmd_draft_attn_pa_ori_comm")
        if self.has_draft_attn_pa_ori:
            lib.opcmd_draft_attn_pa_ori_comm.argtypes = [
                _PTR, pp, _PTR, _PTR, u32, u32, u32, u32, u32,
                f32, f32, f32, u32, u32, pp,
            ]
            lib.opcmd_draft_attn_pa_ori_comm.restype = i32
        self.has_comm_allgather_pick = hasattr(lib, "opcmd_comm_allgather_pick")
        if self.has_comm_allgather_pick:
            lib.opcmd_comm_allgather_pick.argtypes = [_PTR, _PTR, _PTR, _PTR, u32, u32, pp]
            lib.opcmd_comm_allgather_pick.restype = i32
        self.has_attn_pa_ori = (
            hasattr(lib, "opcmd_attn_hc_pa_ori_comm")
            and hasattr(lib, "opcmd_attn_pa_ori_comm")
        )
        if self.has_attn_pa_ori:
            lib.opcmd_attn_hc_pa_ori_comm.argtypes = [
                _PTR, pp, _PTR, _PTR, _PTR, u32, u64,
                u32, u32, u32, u32, u32, f32, u32, f32, f32, u32, u32, u32, pp,
            ]
            lib.opcmd_attn_hc_pa_ori_comm.restype = i32
            lib.opcmd_attn_pa_ori_comm.argtypes = [
                _PTR, pp, u32, u64, u32, u32, u32, u32, f32, u32, u32, pp,
            ]
            lib.opcmd_attn_pa_ori_comm.restype = i32
        self.has_opt41_meta = hasattr(lib, "opcmd_pa_opt41_replay_meta")
        if self.has_opt41_meta:
            lib.opcmd_pa_opt41_replay_meta.argtypes = [
                _PTR, pp, u32, u32, u32, u32, u32, i32, i32, i32, i32, u32, u32,
            ]
            lib.opcmd_pa_opt41_replay_meta.restype = i32
        self.has_opt41_meta_batch = hasattr(lib, "opcmd_pa_opt41_replay_meta_batch")
        if self.has_opt41_meta_batch:
            lib.opcmd_pa_opt41_replay_meta_batch.argtypes = [
                _PTR, pp, u32, u32, u32, u32, u32, u32, u32, u32, u32,
            ]
            lib.opcmd_pa_opt41_replay_meta_batch.restype = i32
        self.has_moe_mb = hasattr(lib, "opcmd_moe_ffn_mb")
        if self.has_moe_mb:
            lib.opcmd_moe_ffn_mb.argtypes = [
                _PTR, pp, u32, u32, u32, f32, f32, f32, f32, pp,
            ]
            lib.opcmd_moe_ffn_mb.restype = i32
        self.has_attn_normal_mb = hasattr(lib, "opcmd_attn_normal_mb")
        if self.has_attn_normal_mb:
            lib.opcmd_attn_normal_mb.argtypes = [
                _PTR, pp, u32, u32, u32, u32, u64, u32, u32, u32, u32, f32, u32, u32, pp,
            ]
            lib.opcmd_attn_normal_mb.restype = i32
        self.has_attn_normal_mb_hc = hasattr(lib, "opcmd_attn_normal_mb_hc")
        if self.has_attn_normal_mb_hc:
            lib.opcmd_attn_normal_mb_hc.argtypes = [
                _PTR, pp, u32, u32, u32, u32, u64, u32, u32, u32, u32,
                f32, f32, f32, u32, u32, u32, pp,
            ]
            lib.opcmd_attn_normal_mb_hc.restype = i32
        self.has_opt41_verify_in_graph = hasattr(lib, "opcmd_pa_opt41_verify_in_graph_meta")
        if self.has_opt41_verify_in_graph:
            lib.opcmd_pa_opt41_verify_in_graph_meta.argtypes = [
                _PTR, pp, u32, u32, u32, u32, u32, u32, u32, u32,
            ]
            lib.opcmd_pa_opt41_verify_in_graph_meta.restype = i32
        self.has_attn_pa_ori_cmp = hasattr(lib, "opcmd_attn_pa_ori_cmp_comm")
        if self.has_attn_pa_ori_cmp:
            lib.opcmd_attn_pa_ori_cmp_comm.argtypes = [
                _PTR, pp, u32, u64, u32, u32, u32, u32, u32, f32, u32, u32, pp,
            ]
            lib.opcmd_attn_pa_ori_cmp_comm.restype = i32
        self.has_pa_assign_extend_uniform = hasattr(lib, "opcmd_pa_assign_extend_uniform")
        if self.has_pa_assign_extend_uniform:
            lib.opcmd_pa_assign_extend_uniform.argtypes = [
                _PTR, pp, u32, u32, u32, u32, u32,
            ]
            lib.opcmd_pa_assign_extend_uniform.restype = i32
        self.has_comm_embed_mte64 = hasattr(lib, "opcmd_comm_sharded_embed_mte64")
        if self.has_comm_embed_mte64:
            lib.opcmd_comm_sharded_embed_mte64.argtypes = [
                _PTR, _PTR, _PTR, _PTR, u32, u32, u32, u32, u32, pp,
            ]
            lib.opcmd_comm_sharded_embed_mte64.restype = i32
        self.has_vocab_top1_mx4_mb_mte = hasattr(lib, "opcmd_vocab_top1_mx4_mb_mte")
        if self.has_vocab_top1_mx4_mb_mte:
            lib.opcmd_vocab_top1_mx4_mb_mte.argtypes = [
                _PTR, pp, f32, u32, u32, u32, u32, u32, pp,
            ]
            lib.opcmd_vocab_top1_mx4_mb_mte.restype = i32
        self.has_pa_batch_small_copy = hasattr(lib, "opcmd_pa_batch_small_copy")
        if self.has_pa_batch_small_copy:
            lib.opcmd_pa_batch_small_copy.argtypes = [
                _PTR, pp, pp, ct.POINTER(u32), u32,
            ]
            lib.opcmd_pa_batch_small_copy.restype = i32
        self.has_pa_dspark_static_epilogue = hasattr(lib, "opcmd_pa_dspark_static_epilogue")
        if self.has_pa_dspark_static_epilogue:
            lib.opcmd_pa_dspark_static_epilogue.argtypes = [
                _PTR, pp, u32, u32, u32, u32, u32,
            ]
            lib.opcmd_pa_dspark_static_epilogue.restype = i32
        self.has_low_ratio_k_epilogue_mb = hasattr(lib, "opcmd_low_ratio_k_epilogue_mb")
        if self.has_low_ratio_k_epilogue_mb:
            lib.opcmd_low_ratio_k_epilogue_mb.argtypes = [
                _PTR, pp, u32, u32, u32, f32, f32, u32,
            ]
            lib.opcmd_low_ratio_k_epilogue_mb.restype = i32
        self.has_draft_tail_mx4_mb = hasattr(lib, "opcmd_draft_tail_mx4_mb")
        if self.has_draft_tail_mx4_mb:
            lib.opcmd_draft_tail_mx4_mb.argtypes = [
                _PTR, pp, u32, u32, u32, f32, u32, pp,
            ]
            lib.opcmd_draft_tail_mx4_mb.restype = i32

        self.lib = lib
        self.enabled = True


class Tpot41DirectReduce:
    """Private 8-rank HCCL UB_MEM window domain backed by ``libmoe.so`` inside SGLang TP8."""

    def __init__(self, build_dir: Path, tp_group: Any, hccl_path: str = "libhccl.so"):
        self.opcmd = _OpCmdBridge(build_dir)
        if os.environ.get("TASK_QUEUE_ENABLE", "2") != "0" and not self.opcmd.enabled:
            raise RuntimeError(
                "TPOT41 native Ascend C kernels require either libtpot41_opcmd.so (for TASK_QUEUE_ENABLE=2) "
                "or TASK_QUEUE_ENABLE=0 before importing torch_npu"
            )
        if int(tp_group.world_size) != WORLD:
            raise RuntimeError(f"TPOT41 DirectReduce requires TP8 (got world_size={tp_group.world_size})")

        self.rank = int(tp_group.rank_in_group)
        self.device_group = tp_group.device_group
        self.device = torch.device(f"npu:{torch.npu.current_device()}")
        torch.npu.synchronize()
        bound_stream = int(torch.npu.current_stream(self.device).npu_stream)

        moe_so = (build_dir / "libmoe.so").resolve(strict=True)
        digest = hashlib.sha256(moe_so.read_bytes()).digest()

        self._hccl = ct.CDLL(hccl_path)
        get_root = self._hccl.HcclGetRootInfo
        get_root.argtypes = [_PTR]
        get_root.restype = ct.c_int
        init_root = self._hccl.HcclCommInitRootInfo
        init_root.argtypes = [ct.c_uint32, _PTR, ct.c_uint32, ct.POINTER(_PTR)]
        init_root.restype = ct.c_int
        self._destroy = self._hccl.HcclCommDestroy
        self._destroy.argtypes = [_PTR]
        self._destroy.restype = ct.c_int

        self.moe_lib = ct.CDLL(str(moe_so))
        self._init = self.moe_lib.v41_init
        self._init.argtypes = [_PTR, ct.c_int, ct.c_int, _PTR]
        self._init.restype = ct.c_int
        self._close = self.moe_lib.v41_close
        self._close.argtypes = []
        self._close.restype = ct.c_int
        self._windows_fn = self.moe_lib.v41_windows
        self._windows_fn.argtypes = [ct.POINTER(_PTR), ct.POINTER(ct.c_uint32)]
        self._windows_fn.restype = ct.c_int

        root = torch.zeros(_ROOT_BYTES + len(digest), dtype=torch.uint8, device="cpu")
        if self.rank == 0:
            rc = get_root(root.data_ptr())
            if rc != 0:
                raise RuntimeError(f"HcclGetRootInfo failed ({rc})")
            root[_ROOT_BYTES:] = torch.tensor(list(digest), dtype=torch.uint8)
        pkt = root.to(self.device)
        dist.broadcast(pkt, src=tp_group.ranks[0], group=self.device_group)
        root.copy_(pkt.cpu())
        if bytes(root[_ROOT_BYTES:].tolist()) != digest:
            raise RuntimeError("libmoe.so digest mismatch across TP8 ranks")

        comm = _PTR()
        rc = init_root(WORLD, root.data_ptr(), self.rank, ct.byref(comm))
        if rc != 0 or not comm.value:
            raise RuntimeError(f"HcclCommInitRootInfo failed ({rc})")
        self._comm = comm

        rc = self._init(self._comm, self.rank, WORLD, bound_stream)
        if rc != 0:
            raise RuntimeError(f"v41_init failed ({rc})")
        torch.npu.synchronize()
        dist.barrier(group=self.device_group)
        torch.npu.synchronize()

        arr = _WIN_ARRAY()
        rk = ct.c_uint32(0)
        rc = self._windows_fn(arr, ct.byref(rk))
        if rc != 0 or int(rk.value) != self.rank:
            raise RuntimeError(f"v41_windows failed ({rc})")
        self._win_arr = arr
        has_mb64_fn = getattr(self.moe_lib, "v41_has_mb64", None)
        if has_mb64_fn is not None:
            has_mb64_fn.argtypes = []
            has_mb64_fn.restype = ct.c_int
            self.has_mb64 = bool(has_mb64_fn())
        else:
            self.has_mb64 = False

    def windows(self) -> tuple[int, Any]:
        return self.rank, self._win_arr

    def close(self) -> None:
        if getattr(self, "_comm", None) is not None and self._comm.value:
            torch.npu.synchronize()
            self._close()
            self._destroy(self._comm)
            self._comm = _PTR()


def get_or_init_direct_reduce(build_dir: Path) -> Tpot41DirectReduce:
    global _DIRECT_REDUCE_SINGLETON
    if _DIRECT_REDUCE_SINGLETON is None:
        from sglang.srt.runtime_context import get_parallel

        tp_group = get_parallel().tp_group
        _DIRECT_REDUCE_SINGLETON = Tpot41DirectReduce(build_dir, tp_group)
    return _DIRECT_REDUCE_SINGLETON


_TARGET_SPEC_KEYS = (
    "x", "gate", "bias", "shup", "shdown",
    "a", "b", "sa", "sb", "da", "db", "dsa", "dsb",
    "table", "ids", "coeff", "up", "down", "logits",
    "xq", "shared_up", "mid", "shared", "out",
    "h", "attn", "post", "comb", "pre",
    "fn", "base", "scale", "norm",
    "res", "raw", "tmp", "next_pre", "next_post", "next_comb",
)


def _target_scratch_spec(t: int = 6) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    bf, fp, u8, i32 = torch.bfloat16, torch.float32, torch.uint8, torch.int32
    res, vec, mix = (bf, (t, 1, 4, D)), (fp, (t, 1, 4)), (fp, (t, 1, 4, 4))
    return dict(
        x=(bf, (t, D)),
        a=(u8, (1, D // 256, 4096)),
        sa=(u8, (1, D // 256, 128)),
        da=(u8, (6 * t, H // 256, 4096)),
        dsa=(u8, (6 * t, H // 256, 128)),
        ids=(i32, (2 * t, 8)),
        coeff=(fp, (t, 8)),
        up=(fp, (t, 6 * t, 2 * H)),
        down=(fp, (t, 6 * t, D)),
        logits=(fp, (t, E_TARGET)),
        xq=(bf, (t, D)),
        shared_up=(fp, (t, 2 * H_LOCAL)),
        mid=(bf, (t, H_LOCAL)),
        shared=(fp, (t, D)),
        out=(fp, (t, D)),
        res=res,
        raw=(bf, (t, D)),
        tmp=(fp, (t, 40, 32)),
        next_pre=vec,
        next_post=vec,
        next_comb=mix,
    )


_OPT41_P14 = (_PTR * 14)()


def _call_opt41_replay_meta(
    opcmd: Any,
    fn: Any,
    fn_ptr: int,
    device: Any,
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    full_to_swa_mapping: torch.Tensor,
    out_cache_loc: torch.Tensor | None,
    block_tables: torch.Tensor | None,
    block_tables_swa: torch.Tensor | None,
    swa_page_table: torch.Tensor | None,
    cycle_tbl: torch.Tensor | None,
    actual_seq_lengths_kv: torch.Tensor | None,
    start_pos: torch.Tensor | None,
    seqused: torch.Tensor | None,
    live_mask_buf: torch.Tensor | None,
    swa_loc_out: torch.Tensor | None,
    page_size: int,
    max_seq_pages: int,
    clear_to_pages: int = 0,
    n_loc: int = 0,
    final_len_val: int = 0,
    live_len_val: int = 0,
    seqused_val: int = 0,
    mask_val: int = 0,
    seq_lens_dev: torch.Tensor | None = None,
) -> bool:
    """Invoke 1-AIV OPT-41B SGLang bs=1 replay metadata kernel; returns False to fall back."""
    if fn is None or page_size <= 0 or max_seq_pages > 0xFFFF or clear_to_pages > 0xFFFF:
        return False
    if seq_lens_dev is not None and not seq_lens_dev.is_contiguous():
        return False
    if req_to_token.ndim != 2 or req_to_token.stride(1) != 1:
        return False
    if not full_to_swa_mapping.is_contiguous():
        return False
    tensors = (
        req_to_token,
        req_pool_indices,
        full_to_swa_mapping,
        out_cache_loc,
        block_tables,
        block_tables_swa,
        swa_page_table,
        cycle_tbl,
        actual_seq_lengths_kv,
        start_pos,
        seqused,
        live_mask_buf,
        swa_loc_out,
    )
    dtype_flags = 0
    parr = _OPT41_P14
    for i, t in enumerate(tensors):
        if t is None:
            parr[i] = 0
            continue
        if t.dtype == torch.int64:
            dtype_flags |= 1 << i
        elif i == 11 and t.dtype in (torch.bool, torch.uint8):
            dtype_flags |= 1 << 16
        elif t.dtype != torch.int32:
            return False
        if i != 0:
            if i in (4, 5, 6):
                if t.stride(-1) != 1:
                    return False
            elif not t.is_contiguous():
                return False
        parr[i] = t.data_ptr()
    if seq_lens_dev is not None:
        if seq_lens_dev.dtype == torch.int64:
            dtype_flags |= 1 << 17
        elif seq_lens_dev.dtype != torch.int32:
            return False
        parr[13] = seq_lens_dev.data_ptr()
    else:
        parr[13] = 0
    if cycle_tbl is not None and int(cycle_tbl.numel()) != 1:
        return False
    n_act = int(actual_seq_lengths_kv.numel()) if actual_seq_lengths_kv is not None else 0
    n_sp = int(start_pos.numel()) if start_pos is not None else 0
    n_su = int(seqused.numel()) if seqused is not None else 0
    n_lm = int(live_mask_buf.numel()) if live_mask_buf is not None else 0
    if max(n_act, n_sp, n_su, n_lm) > 255:
        return False
    counts_packed = (n_act & 0xFF) | ((n_sp & 0xFF) << 8) | ((n_su & 0xFF) << 16) | ((n_lm & 0xFF) << 24)
    pages_packed = (max_seq_pages & 0xFFFF) | ((clear_to_pages & 0xFFFF) << 16)
    req_stride = int(req_to_token.stride(0))
    map_len = int(full_to_swa_mapping.numel())
    if opcmd is not None and opcmd.enabled and opcmd.has_opt41_meta:
        rc = opcmd.lib.opcmd_pa_opt41_replay_meta(
            fn_ptr, parr, req_stride, page_size, pages_packed, map_len, n_loc,
            final_len_val, live_len_val, seqused_val, mask_val, counts_packed, dtype_flags,
        )
    else:
        stream = int(torch.npu.current_stream(device).npu_stream)
        rc = fn(
            parr, req_stride, page_size, pages_packed, map_len, n_loc,
            final_len_val, live_len_val, seqused_val, mask_val, counts_packed, dtype_flags, stream,
        )
    return rc == 0


def _call_opt41_replay_meta_batch(
    opcmd: Any,
    fn: Any,
    fn_ptr: int,
    device: Any,
    *,
    bs: int,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    full_to_swa_mapping: torch.Tensor,
    out_cache_loc: torch.Tensor | None,
    block_tables: torch.Tensor | None,
    block_tables_swa: torch.Tensor | None,
    swa_page_table: torch.Tensor | None,
    cycle_tbl: torch.Tensor | None,
    actual_seq_lengths_kv: torch.Tensor | None,
    start_pos: torch.Tensor | None,
    seqused: torch.Tensor | None,
    live_mask_buf: torch.Tensor | None,
    swa_loc_out: torch.Tensor | None,
    seq_lens_dev: torch.Tensor | None,
    page_size: int,
    max_seq_pages: int,
    clear_to_pages: int = 0,
    n_loc: int = 0,
    swa_loc_cap: int = 0,
    n_tok: int = 6,
) -> bool:
    """Invoke 1-AIV OPT-41B multi-batch (1 <= bs <= 64) replay metadata kernel; returns False to fall back."""
    if (
        fn is None
        or bs <= 0
        or bs > 64
        or page_size <= 0
        or max_seq_pages > 0xFFFF
        or clear_to_pages > 0xFFFF
        or n_loc > 0xFFFF
        or swa_loc_cap > 0xFFFF
        or seq_lens_dev is None
        or not seq_lens_dev.is_contiguous()
        or int(seq_lens_dev.numel()) < bs
        or not req_pool_indices.is_contiguous()
        or int(req_pool_indices.numel()) < bs
    ):
        return False
    if req_to_token.ndim != 2 or req_to_token.stride(1) != 1:
        return False
    if not full_to_swa_mapping.is_contiguous():
        return False
    bt_stride = 0
    for tbl in (block_tables, block_tables_swa, swa_page_table):
        if tbl is None:
            continue
        if tbl.ndim != 2 or int(tbl.shape[0]) < bs or tbl.stride(1) != 1:
            return False
        s0 = int(tbl.stride(0))
        if bt_stride == 0:
            bt_stride = s0
        elif s0 != bt_stride:
            return False
    for arr, need in (
        (cycle_tbl, bs),
        (actual_seq_lengths_kv, bs),
        (start_pos, bs),
        (seqused, bs),
        (live_mask_buf, bs * n_tok),
    ):
        if arr is not None and (not arr.is_contiguous() or int(arr.numel()) < need):
            return False
    tensors = (
        req_to_token,
        req_pool_indices,
        full_to_swa_mapping,
        out_cache_loc,
        block_tables,
        block_tables_swa,
        swa_page_table,
        cycle_tbl,
        actual_seq_lengths_kv,
        start_pos,
        seqused,
        live_mask_buf,
        swa_loc_out,
    )
    dtype_flags = 0
    parr = _OPT41_P14
    for i, t in enumerate(tensors):
        if t is None:
            parr[i] = 0
            continue
        if t.dtype == torch.int64:
            dtype_flags |= 1 << i
        elif i == 11 and t.dtype in (torch.bool, torch.uint8):
            dtype_flags |= 1 << 16
        elif t.dtype != torch.int32:
            return False
        if i not in (0, 4, 5, 6) and not t.is_contiguous():
            return False
        parr[i] = t.data_ptr()
    if seq_lens_dev.dtype == torch.int64:
        dtype_flags |= 1 << 17
    elif seq_lens_dev.dtype != torch.int32:
        return False
    parr[13] = seq_lens_dev.data_ptr()
    pages_packed = (max_seq_pages & 0xFFFF) | ((clear_to_pages & 0xFFFF) << 16)
    n_loc_packed = (n_loc & 0xFFFF) | ((swa_loc_cap & 0xFFFF) << 16)
    req_stride = int(req_to_token.stride(0))
    map_len = int(full_to_swa_mapping.numel())
    if opcmd is not None and opcmd.enabled and opcmd.has_opt41_meta_batch:
        rc = opcmd.lib.opcmd_pa_opt41_replay_meta_batch(
            fn_ptr, parr, bs, req_stride, bt_stride, page_size,
            pages_packed, map_len, n_loc_packed, n_tok, dtype_flags,
        )
    else:
        stream = int(torch.npu.current_stream(device).npu_stream)
        rc = fn(
            parr, bs, req_stride, bt_stride, page_size,
            pages_packed, map_len, n_loc_packed, n_tok, dtype_flags, stream,
        )
    return rc == 0


class Tpot41TargetRuntime:
    """Packs all 40 DeepSeek-V4.1 Target layers into TPOT41 ``libmoe.so`` + ``libhc.so``."""

    def __init__(self, model: Any, model_path: str | Path):
        self.build_dir = resolve_tpot41_build_dir()
        self.reducer = get_or_init_direct_reduce(self.build_dir)
        self.opcmd = self.reducer.opcmd
        self._opcmd_keep: deque[Any] = deque(maxlen=4096)
        self._prof_layers = os.environ.get("MK_TPOT41_PROFILE_LAYERS", "0") == "1"
        self._prof_step = 0
        self._prof_evs: dict[str, list[tuple[Any, Any]]] = {}
        self._pa_step_cache: tuple[int, Any, Any, dict[int, tuple[Any, Any]]] | None = None
        self.rank = self.reducer.rank
        self.device = self.reducer.device

        # libmoe.so (BF16-wire 1-RTT fast64 or exact via env; native MX4Code single-weight when Hybrid W13 enabled)
        self.moe_lib = self.reducer.moe_lib
        mode = os.environ.get("MK_TPOT41_MOE_MODE", "bf16").lower()
        self.enable_w13_hybrid_fp4 = (
            os.environ.get("MK_TPOT41_W13_HYBRID_FP4", "0") == "1"
            and mode == "bf16"
            and hasattr(self.moe_lib, "project_ffn_tp8_bf16_mx4")
        )
        sym = {
            "bf16": "project_ffn_tp8_bf16_mx4" if self.enable_w13_hybrid_fp4 else "project_ffn_tp8_bf16",
            "exact": "project_ffn_tp8_exact",
            "fp32": "project_ffn_tp8",
        }.get(mode, "project_ffn_tp8_bf16")
        self.moe_fn = getattr(self.moe_lib, sym)
        self.moe_fn.argtypes = _FFN_ARGTYPES
        self.moe_fn.restype = ct.c_int
        self.moe_fn_ptr = ct.cast(self.moe_fn, _PTR).value

        # Optional libmoe_mb.so: native multi-batch (1 <= rows <= 64) grouped-expert Target MoE
        self.enable_moe_mb = False
        self.moe_mb_lib = None
        self.moe_mb_fn = None
        self.moe_mb_fn_ptr = 0
        moe_mb_so = self.build_dir / "libmoe_mb.so"
        if (
            os.environ.get("MK_TPOT41_MOE_MB", "1") == "1"
            and moe_mb_so.is_file()
            and (not self.opcmd.enabled or self.opcmd.has_moe_mb)
        ):
            mb_lib = ct.CDLL(str(moe_mb_so.resolve(strict=True)))
            mb_fn = getattr(mb_lib, "project_ffn_tp8_mb", None)
            mb_ws_fn = getattr(mb_lib, "moe_mb_ws_misc_bytes", None)
            if mb_fn is not None and mb_ws_fn is not None:
                u32, f32 = ct.c_uint32, ct.c_float
                mb_ws_fn.argtypes = []
                mb_ws_fn.restype = ct.c_uint64
                mb_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u32, u32, f32, f32, f32, f32, ct.POINTER(_PTR), _PTR,
                ]
                mb_fn.restype = ct.c_int
                ws_misc_bytes = int(mb_ws_fn())
                self.moe_mb_lib = mb_lib
                self.moe_mb_fn = mb_fn
                self.moe_mb_fn_ptr = ct.cast(mb_fn, _PTR).value
                self.mb_ws_misc = _alloc_aligned((ws_misc_bytes,), torch.uint8, self.device, 64)
                self.mb_ws_a_task = _alloc_aligned((384, 20, 4096), torch.uint8, self.device, 64)
                self.mb_ws_sa_task = _alloc_aligned((384, 20, 128), torch.uint8, self.device, 64)
                self.mb_out_bf16 = _alloc_aligned((64, D), torch.bfloat16, self.device, 64)
                self.mb_next_post = _alloc_aligned((64, 4), torch.float32, self.device, 64)
                self.mb_next_comb = _alloc_aligned((64, 4, 4), torch.float32, self.device, 64)
                self.mb_h_in = _alloc_aligned((64, 4, D), torch.bfloat16, self.device, 64)
                self.mb_attn_bf16_in = _alloc_aligned((64, D), torch.bfloat16, self.device, 64)
                self.mb_attn_f32_in = _alloc_aligned((64, D), torch.float32, self.device, 64)
                self.mb_post_in = _alloc_aligned((64, 4), torch.float32, self.device, 64)
                self.mb_comb_in = _alloc_aligned((64, 4, 4), torch.float32, self.device, 64)
                self.mb_pre_in = _alloc_aligned((64, 4), torch.float32, self.device, 64)
                self._moe_mb_logged = False
                self.enable_moe_mb = True

        # Optional libattn_normal_mb.so: native multi-batch (1 <= bs <= 8, T <= 64) PA Attention (Normal + Indexed)
        self.enable_attn_normal_mb = False
        self.enable_attn_mb_hc = False
        self.attn_mb_lib = None
        self.attn_mb_fn = None
        self.attn_mb_fn_ptr = 0
        self.attn_mb_hc_fn = None
        self.attn_mb_hc_fn_ptr = 0
        attn_mb_so = self.build_dir / "libattn_normal_mb.so"
        if (
            os.environ.get("MK_TPOT41_ATTN_MB", "1") == "1"
            and attn_mb_so.is_file()
            and (not self.opcmd.enabled or self.opcmd.has_attn_normal_mb)
        ):
            amb_lib = ct.CDLL(str(attn_mb_so.resolve(strict=True)))
            amb_fn = getattr(amb_lib, "run_attn_normal_mb", None)
            amb_ws_fn = getattr(amb_lib, "attn_normal_mb_ws_bytes", None)
            if amb_fn is not None and amb_ws_fn is not None:
                u32, u64, f32 = ct.c_uint32, ct.c_uint64, ct.c_float
                amb_ws_fn.argtypes = []
                amb_ws_fn.restype = u64
                amb_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u32, u32, u32, u64,
                    u32, u32, u32, u32, f32, u32, u32, ct.POINTER(_PTR), _PTR,
                ]
                amb_fn.restype = ct.c_int
                ws_bytes = int(amb_ws_fn())
                self.attn_mb_lib = amb_lib
                self.attn_mb_fn = amb_fn
                self.attn_mb_fn_ptr = ct.cast(amb_fn, _PTR).value
                self.attn_mb_ws = _alloc_aligned((ws_bytes,), torch.uint8, self.device, 64)
                self.attn_mb_ws.zero_()
                self.attn_mb_out = _alloc_aligned((64, D), torch.bfloat16, self.device, 64)
                self.attn_mb_pos = _alloc_aligned((64,), torch.int64, self.device, 64)
                self._attn_mb_logged = False
                self._attn_mb_hc_logged = False
                self._attn_mb_par_done = False
                self._last_moe_pre_collapsed_lid = -1
                self._last_assign_draft_slice = None
                self.enable_attn_normal_mb = True
                amb_hc_fn = getattr(amb_lib, "run_attn_normal_mb_hc", None)
                if (
                    os.environ.get("MK_TPOT41_ATTN_MB_HC", "1") == "1"
                    and amb_hc_fn is not None
                    and (not self.opcmd.enabled or self.opcmd.has_attn_normal_mb_hc)
                ):
                    amb_hc_fn.argtypes = [
                        ct.POINTER(_PTR), u32, u32, u32, u32, u64,
                        u32, u32, u32, u32, f32, f32, f32, u32, u32, u32, ct.POINTER(_PTR), _PTR,
                    ]
                    amb_hc_fn.restype = ct.c_int
                    self.attn_mb_hc_fn = amb_hc_fn
                    self.attn_mb_hc_fn_ptr = ct.cast(amb_hc_fn, _PTR).value
                    self.enable_attn_mb_hc = True
                idx_mb_fn = getattr(amb_lib, "run_indexed_q_prologue_mb", None)
                if (
                    os.environ.get("MK_TPOT41_FUSED_INDEX_Q_MB", "1") == "1"
                    and idx_mb_fn is not None
                    and (not self.opcmd.enabled or self.opcmd.has_indexed_q_prologue_mb)
                ):
                    idx_mb_fn.argtypes = [ct.POINTER(_PTR), u32, u32, f32, f32, f32, u32, f32, _PTR]
                    idx_mb_fn.restype = ct.c_int
                    self.idx_q_prologue_mb_fn = idx_mb_fn
                    self.idx_q_prologue_mb_ptr = ct.cast(idx_mb_fn, _PTR).value
                    self.enable_indexed_q_prologue_mb = True
                    self._idx_q_mb_logged = False

        # libhc.so (Dual-BF16 Cube mHC Stage-0 boundary, merge=0/1)
        self.hc_lib = ct.CDLL(str((self.build_dir / "libhc.so").resolve(strict=True)))
        self.hc_cube_fn = self.hc_lib.run_ag_hc_boundary_cube
        self.hc_cube_fn.argtypes = (
            [_PTR] * 16 + [ct.c_uint32] * 5 + [ct.c_float, ct.c_float, ct.c_uint32, _PTR]
        )
        self.hc_cube_fn.restype = ct.c_int
        self.hc_cube_fn_ptr = ct.cast(self.hc_cube_fn, _PTR).value
        self.hc_engram_fn = getattr(self.hc_lib, "run_ag_hc_boundary_cube_engram", None)
        self.hc_engram_fn_ptr = None
        if self.hc_engram_fn is not None:
            self.hc_engram_fn.argtypes = (
                [_PTR] * 17 + [ct.c_uint32] * 3 + [ct.c_float, ct.c_float, ct.c_uint32, _PTR]
            )
            self.hc_engram_fn.restype = ct.c_int
            self.hc_engram_fn_ptr = ct.cast(self.hc_engram_fn, _PTR).value
        # Shared tmp workspace for libhc.so:
        # - T <= 8: 26,624 f32 (part_cube + ssq16 + engram)
        # - 9 <= T <= 64 (merge=0 / engram_mb): 106,496 f32 (426 KiB)
        self.hc_tmp = _alloc_aligned((106496,), torch.float32, self.device, 64)
        self.hc_mb_res = _alloc_aligned((64, 4, D), torch.bfloat16, self.device, 64)
        self.engram_fused: dict[str, Any] | None = None
        self._engram_step_ready = False
        self._deferred_pending: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._engram_active: dict[int, bool] = {}
        self.fused_tap_layers: set[int] = set()
        self._tap_pending: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._tap_mb_res: dict[int, torch.Tensor] = {}
        self._tap_out: dict[int, torch.Tensor] = {}
        self._fused_head_enabled = False
        self._head_pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._head_pre: torch.Tensor | None = None
        self.head_marker: torch.Tensor | None = None
        self._head_mb_res: torch.Tensor | None = None
        self._head_mb_pre: torch.Tensor | None = None
        self.head_mb_marker: torch.Tensor | None = None
        self.head_norm_bf16: torch.Tensor | None = None
        self._greedy_top1_mx4_mb = False
        self.vocab_top1_mx4_mb_mte_fn = None
        self.vocab_top1_mx4_mb_mte_ptr = 0
        self.onehot_8 = _alloc_aligned((64, 4), torch.float32, self.device, 64)
        self.onehot_8.zero_()
        self.onehot_8[:, 0] = 1.0

        # Layers whose NEXT layer needs a materialized state.residual before running
        # (Engram at L1/L14, DSpark aux hidden taps at L37/38/39, final exit after L39).
        base_model = model.model
        layers = base_model.layers
        n_layers = len(layers)
        dspark_taps = set(getattr(base_model, "dspark_layers_to_capture", (37, 38, 39)) or ())
        self.materialize_after: set[int] = {n_layers - 1}
        for i in range(n_layers - 1):
            nxt = layers[i + 1]
            if getattr(nxt, "engram", None) is not None or (i + 1) in dspark_taps:
                self.materialize_after.add(i)

        # Shared read-only LUT & shared transient scratch across layers (serialized on one stream)
        lut_buf = _mx4_hybrid_lut(self.device) if self.enable_w13_hybrid_fp4 else _mx4_lut(self.device)
        scratch_spec = _target_scratch_spec(6)
        shared_scratch_keys = (
            "x", "a", "sa", "da", "dsa", "ids", "coeff", "up", "down",
            "logits", "xq", "shared_up", "mid", "shared", "raw", "tmp",
        )
        self.shared_scratch: dict[str, torch.Tensor] = {}
        for k in shared_scratch_keys:
            dt, shp = scratch_spec[k]
            buf = _alloc_aligned(shp, dt, self.device, 64)
            if k in ("a", "da"):
                buf.zero_()
            elif k in ("sa", "dsa"):
                buf.fill_(127)
            self.shared_scratch[k] = buf

        # Free SGLang's 320-padded MoE + shared_expert weights across all 40 layers FIRST
        # so NPU HBM has ~60 GiB free headroom during sym-288 packing (zero OOM thrashing).
        freed_bytes = 0
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                continue
            experts = getattr(mlp, "experts", None)
            if experts is not None:
                for attr in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
                    param = getattr(experts, attr, None)
                    if param is not None and isinstance(param, torch.Tensor) and param.numel() > 0:
                        freed_bytes += param.numel() * param.element_size()
                        param.data = torch.empty(0, dtype=param.dtype, device=self.device)
            shared = getattr(mlp, "shared_experts", None)
            if shared is not None:
                for proj_name in ("gate_up_proj", "down_proj"):
                    proj = getattr(shared, proj_name, None)
                    if proj is None:
                        continue
                    for attr in ("weight", "weight_scale_inv"):
                        param = getattr(proj, attr, None)
                        if param is not None and isinstance(param, torch.Tensor) and param.numel() > 0:
                            freed_bytes += param.numel() * param.element_size()
                            param.data = torch.empty(0, dtype=param.dtype, device=self.device)
        gc.collect()
        torch.npu.empty_cache()
        if self.rank == 0:
            free_gb, total_gb = (x / (1024**3) for x in torch.npu.mem_get_info())
            print(
                f"[sgl_npu_mega][tpot41] Freed {freed_bytes / (1024**3):.2f} GiB SGLang MoE weights "
                f"(HBM free={free_gb:.2f}/{total_gb:.2f} GiB); packing 40 layers sym-288 ...",
                flush=True,
            )

        # Optional Stage 2A / 2B-2: Normal (+ optional Indexed hybrid) Attention adapted to SGLang PA_BBND
        self.enable_normal_attn_pa = os.environ.get("MK_TPOT41_NORMAL_ATTN_PA", "0") == "1"
        self.enable_indexed_hybrid = (
            self.enable_normal_attn_pa
            and os.environ.get("MK_TPOT41_INDEXED_ATTN_HYBRID", "0") == "1"
        )
        self.pa_attn_layers: dict[int, dict[str, Any]] = {}
        self.cmp_gather_before: set[int] = set()
        self.index_source_ids: set[int] = set()
        index_source_ids: set[int] = set()
        if self.enable_normal_attn_pa:
            hf_cfg = getattr(base_model, "config", None) or getattr(model, "config", None)
            if hasattr(hf_cfg, "text_config"):
                hf_cfg = hf_cfg.text_config
            raw_idx_ids = getattr(hf_cfg, "index_source_layer_ids", None)
            if raw_idx_ids is not None:
                index_source_ids = {int(i) for i in raw_idx_ids}
            else:
                index_source_ids = {
                    i for i, lyr in enumerate(layers) if getattr(lyr.self_attn, "indexer", None) is not None
                }
            self.index_source_ids = index_source_ids
            if self.enable_indexed_hybrid:
                self.cmp_gather_before = set(index_source_ids)
            else:
                for i in range(n_layers):
                    if i not in index_source_ids and int(getattr(layers[i].self_attn, "compress_ratio", 0)) > 0:
                        if (i - 1) in index_source_ids:
                            self.cmp_gather_before.add(i)

            bridge_so = (self.build_dir / "libpa_kv_bridge.so").resolve(strict=True)
            self.pa_bridge_lib = ct.CDLL(str(bridge_so))
            u32, u64, f32 = ct.c_uint32, ct.c_uint64, ct.c_float
            self.pa_gather_ori_fn = self.pa_bridge_lib.run_pa_gather_ori_kv
            self.pa_gather_ori_fn.argtypes = [_PTR, _PTR, _PTR, _PTR, _PTR, _PTR, u32, _PTR]
            self.pa_gather_ori_fn.restype = ct.c_int
            self.pa_gather_ori_ptr = ct.cast(self.pa_gather_ori_fn, _PTR).value
            self.pa_gather_cmp_fn = self.pa_bridge_lib.run_pa_gather_cmp_kv
            self.pa_gather_cmp_fn.argtypes = [_PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, u32, u32, u32, _PTR]
            self.pa_gather_cmp_fn.restype = ct.c_int
            self.pa_gather_cmp_ptr = ct.cast(self.pa_gather_cmp_fn, _PTR).value
            self.pa_scatter_ori_fn = self.pa_bridge_lib.run_pa_scatter_ori_kv
            self.pa_scatter_ori_fn.argtypes = [_PTR, _PTR, _PTR, u32, u32, u64, _PTR]
            self.pa_scatter_ori_fn.restype = ct.c_int
            self.pa_scatter_ori_ptr = ct.cast(self.pa_scatter_ori_fn, _PTR).value
            i32 = ct.c_int
            self.pa_opt41_meta_fn = getattr(self.pa_bridge_lib, "run_pa_opt41_replay_meta", None)
            if self.pa_opt41_meta_fn is not None:
                self.pa_opt41_meta_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u32, u32, u32, u32, i32, i32, i32, i32, u32, u32, _PTR,
                ]
                self.pa_opt41_meta_fn.restype = ct.c_int
                self.pa_opt41_meta_ptr = ct.cast(self.pa_opt41_meta_fn, _PTR).value
            else:
                self.pa_opt41_meta_ptr = 0
            self.pa_opt41_meta_batch_fn = getattr(self.pa_bridge_lib, "run_pa_opt41_replay_meta_batch", None)
            if self.pa_opt41_meta_batch_fn is not None:
                self.pa_opt41_meta_batch_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u32, u32, u32, u32, u32, u32, u32, u32, _PTR,
                ]
                self.pa_opt41_meta_batch_fn.restype = ct.c_int
                self.pa_opt41_meta_batch_ptr = ct.cast(self.pa_opt41_meta_batch_fn, _PTR).value
            else:
                self.pa_opt41_meta_batch_ptr = 0
            self.enable_opt41_meta_batch = (
                os.environ.get("MK_TPOT41_OPT41_META", "0") == "1"
                and self.pa_opt41_meta_batch_fn is not None
                and (not self.opcmd.enabled or self.opcmd.has_opt41_meta_batch)
            )
            self.enable_opt41_meta = (
                os.environ.get("MK_TPOT41_OPT41_META", "0") == "1"
                and self.pa_opt41_meta_fn is not None
                and (not self.opcmd.enabled or self.opcmd.has_opt41_meta)
            )
            self.enable_opt41_mirrorless_meta = (
                os.environ.get("MK_TPOT41_OPT41_MIRRORLESS_META", "0") == "1"
                and self.pa_opt41_meta_fn is not None
                and (not self.opcmd.enabled or self.opcmd.has_opt41_meta)
            )
            self.pa_opt41_vmeta_fn = getattr(self.pa_bridge_lib, "run_pa_opt41_verify_in_graph_meta", None)
            if self.pa_opt41_vmeta_fn is not None:
                self.pa_opt41_vmeta_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u32, u32, u32, u32, u32, u32, u32, _PTR,
                ]
                self.pa_opt41_vmeta_fn.restype = ct.c_int
                self.pa_opt41_vmeta_ptr = ct.cast(self.pa_opt41_vmeta_fn, _PTR).value
            else:
                self.pa_opt41_vmeta_ptr = 0
            self.pa_assign_extend_fn = getattr(self.pa_bridge_lib, "run_pa_assign_extend_uniform", None)
            if self.pa_assign_extend_fn is not None:
                self.pa_assign_extend_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u32, u32, u32, u32, _PTR,
                ]
                self.pa_assign_extend_fn.restype = ct.c_int
                self.pa_assign_extend_ptr = ct.cast(self.pa_assign_extend_fn, _PTR).value
            else:
                self.pa_assign_extend_ptr = 0
            self.pa_small_copy_fn = getattr(self.pa_bridge_lib, "run_pa_batch_small_copy", None)
            if self.pa_small_copy_fn is not None:
                self.pa_small_copy_fn.argtypes = [
                    ct.POINTER(_PTR), ct.POINTER(_PTR), ct.POINTER(u32), u32, _PTR,
                ]
                self.pa_small_copy_fn.restype = ct.c_int
                self.pa_small_copy_ptr = ct.cast(self.pa_small_copy_fn, _PTR).value
            else:
                self.pa_small_copy_ptr = 0
            self.pa_static_epi_fn = getattr(self.pa_bridge_lib, "run_pa_dspark_static_epilogue", None)
            if self.pa_static_epi_fn is not None:
                self.pa_static_epi_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u32, u32, u32, u32, _PTR,
                ]
                self.pa_static_epi_fn.restype = ct.c_int
                self.pa_static_epi_ptr = ct.cast(self.pa_static_epi_fn, _PTR).value
            else:
                self.pa_static_epi_ptr = 0
            self.enable_fused_lr_k_epi = False
            self.lr_k_lib = None
            self.lr_k_fn = None
            self.lr_k_ptr = 0
            self.lr_k_ws = None
            lr_k_so = self.build_dir / "liblow_ratio_k_mb.so"
            if (
                os.environ.get("MK_TPOT41_FUSED_LR_K_EPI", "1") == "1"
                and lr_k_so.is_file()
                and (not self.opcmd.enabled or self.opcmd.has_low_ratio_k_epilogue_mb)
            ):
                lr_k_lib = ct.CDLL(str(lr_k_so.resolve(strict=True)))
                lr_k_fn = getattr(lr_k_lib, "run_low_ratio_k_epilogue_mb", None)
                lr_ws_fn = getattr(lr_k_lib, "low_ratio_k_mb_ws_bytes", None)
                if lr_k_fn is not None and lr_ws_fn is not None:
                    lr_ws_fn.argtypes = []
                    lr_ws_fn.restype = u64
                    lr_k_fn.argtypes = [ct.POINTER(_PTR), u32, u32, u32, f32, f32, u32, _PTR]
                    lr_k_fn.restype = ct.c_int
                    self.lr_k_lib = lr_k_lib
                    self.lr_k_fn = lr_k_fn
                    self.lr_k_ptr = ct.cast(lr_k_fn, _PTR).value
                    self.lr_k_ws = _alloc_aligned((max(int(lr_ws_fn()), 131072),), torch.uint8, self.device, 64)
                    self.enable_fused_lr_k_epi = True
            self._install_batch_small_copy_hook()
            self.enable_opt41_verify_in_graph = (
                os.environ.get("MK_TPOT41_OPT41_VERIFY_IN_GRAPH", "0") == "1"
                and self.pa_opt41_vmeta_fn is not None
                and (not self.opcmd.enabled or self.opcmd.has_opt41_verify_in_graph)
            )
            self.enable_opt41_fast_sources = (
                os.environ.get("MK_TPOT41_OPT41_FAST_SOURCES", "0") == "1"
                and self.enable_opt41_verify_in_graph
            )
            self._vmeta_kv_c1 = _alloc_aligned((16,), torch.int32, self.device, 32)
            self._vmeta_cmp_c2 = _alloc_aligned((16,), torch.int32, self.device, 32)
            self._vmeta_res_c2 = _alloc_aligned((16,), torch.int32, self.device, 32)
            self._vmeta_vis_c1 = _alloc_aligned((64, 1), torch.int32, self.device, 32)

            attn_so = (self.build_dir / "libattn_normal.so").resolve(strict=True)
            self.attn_normal_lib = ct.CDLL(str(attn_so))
            self.attn_pa_hc_comm_fn = self.attn_normal_lib.ag_run_hc_pa_mx8_comm
            self.attn_pa_hc_comm_fn.argtypes = [
                ct.POINTER(_PTR), _PTR, _PTR, _PTR,
                u32, u32, u32, u32, u32, f32, u32, f32, f32, u32, u32,
                u32, ct.POINTER(_PTR), _PTR,
            ]
            self.attn_pa_hc_comm_fn.restype = ct.c_int
            self.attn_pa_hc_comm_ptr = ct.cast(self.attn_pa_hc_comm_fn, _PTR).value
            self.attn_pa_hc_ori_comm_fn = getattr(self.attn_normal_lib, "ag_run_hc_pa_ori_mx8_comm", None)
            if self.attn_pa_hc_ori_comm_fn is not None:
                self.attn_pa_hc_ori_comm_fn.argtypes = [
                    ct.POINTER(_PTR), _PTR, _PTR, _PTR, u32, u64,
                    u32, u32, u32, u32, u32, f32, u32, f32, f32, u32, u32,
                    u32, ct.POINTER(_PTR), _PTR,
                ]
                self.attn_pa_hc_ori_comm_fn.restype = ct.c_int
                self.attn_pa_hc_ori_comm_ptr = ct.cast(self.attn_pa_hc_ori_comm_fn, _PTR).value
            else:
                self.attn_pa_hc_ori_comm_ptr = 0
            self.attn_pa_ori_comm_fn = getattr(self.attn_normal_lib, "ag_run_pa_ori_mx8_comm", None)
            if self.attn_pa_ori_comm_fn is not None:
                self.attn_pa_ori_comm_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u64,
                    u32, u32, u32, u32, f32, u32, u32, ct.POINTER(_PTR), _PTR,
                ]
                self.attn_pa_ori_comm_fn.restype = ct.c_int
                self.attn_pa_ori_comm_ptr = ct.cast(self.attn_pa_ori_comm_fn, _PTR).value
            else:
                self.attn_pa_ori_comm_ptr = 0
            self.attn_pa_ori_cmp_comm_fn = getattr(self.attn_normal_lib, "ag_run_pa_ori_cmp_mx8_comm", None)
            if self.attn_pa_ori_cmp_comm_fn is not None:
                self.attn_pa_ori_cmp_comm_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u64, u32,
                    u32, u32, u32, u32, f32, u32, u32, ct.POINTER(_PTR), _PTR,
                ]
                self.attn_pa_ori_cmp_comm_fn.restype = ct.c_int
                self.attn_pa_ori_cmp_comm_ptr = ct.cast(self.attn_pa_ori_cmp_comm_fn, _PTR).value
            else:
                self.attn_pa_ori_cmp_comm_ptr = 0
            self.enable_inline_pa_ori = (
                os.environ.get("MK_TPOT41_INLINE_PA_ORI", "0") == "1"
                and self.attn_pa_hc_ori_comm_fn is not None
                and self.attn_pa_ori_comm_fn is not None
                and (not self.opcmd.enabled or self.opcmd.has_attn_pa_ori)
            )
            self.enable_inline_pa_cmp = (
                self.enable_inline_pa_ori
                and os.environ.get("MK_TPOT41_INLINE_PA_CMP", "0") == "1"
                and self.attn_pa_ori_cmp_comm_fn is not None
                and (not self.opcmd.enabled or self.opcmd.has_attn_pa_ori_cmp)
            )
            self._inline_pa_ori_logged = False
            self._inline_pa_ori_verified_hc = False
            self._inline_pa_ori_verified_from_x = False
            self._inline_pa_cmp_logged = False
            self._inline_pa_cmp_verified = False
            if self.enable_indexed_hybrid:
                self.attn_pa_comm_fn = self.attn_normal_lib.ag_run_pa_mx8_comm
                self.attn_pa_comm_fn.argtypes = (
                    [_PTR] * 20 + [u32, u32, u32, u32, f32, u32, u32, ct.POINTER(_PTR), _PTR]
                )
                self.attn_pa_comm_fn.restype = ct.c_int
                self.attn_pa_comm_ptr = ct.cast(self.attn_pa_comm_fn, _PTR).value
                self.idx_q_prologue_fn = getattr(self.attn_normal_lib, "ag_run_indexed_q_prologue_mx8", None)
                if self.idx_q_prologue_fn is not None:
                    self.idx_q_prologue_fn.argtypes = [
                        ct.POINTER(_PTR), u32, u32, u32, f32, f32, f32, u32, f32, _PTR
                    ]
                    self.idx_q_prologue_fn.restype = ct.c_int
                    self.idx_q_prologue_ptr = ct.cast(self.idx_q_prologue_fn, _PTR).value
                else:
                    self.idx_q_prologue_ptr = 0
            self.enable_fused_index_q = (
                self.enable_indexed_hybrid
                and os.environ.get("MK_TPOT41_FUSED_INDEX_Q", "1") == "1"
                and getattr(self, "idx_q_prologue_fn", None) is not None
                and (not self.opcmd.enabled or self.opcmd.has_indexed_q_prologue)
            )
            self.idx_q_layers: dict[int, dict[str, Any]] = {}
            self._precomputed_index_q: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            self._idx_q_backend_hooked = False
            self._idx_q_logged = False
            if self.enable_fused_index_q:
                self.idx_q_packed = _alloc_aligned((64, 32, 64), torch.uint8, self.device, 64)
                self.idx_q_scale = _alloc_aligned((64, 32, 4), torch.uint8, self.device, 64)
                self.idx_head_w = _alloc_aligned((64, 32), torch.float32, self.device, 64)
                self._dummy_qlora_6 = _alloc_aligned((64, 1280), torch.bfloat16, self.device, 64)
                self._idx_rope_cache: dict[int, torch.Tensor] = {}

            self.pa_lut_fp8 = (
                torch.arange(256, dtype=torch.uint8, device="cpu")
                .view(torch.float8_e4m3fn)
                .float()
                .to(self.device)
                .contiguous()
            )
            fp4_vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
            self.pa_lut_fp4 = _alloc_aligned((64,), torch.float32, self.device, 64)
            self.pa_lut_fp4.zero_()
            self.pa_lut_fp4[:16].copy_(torch.tensor(fp4_vals, dtype=torch.float32))
            self.pa_ring = _alloc_aligned((128, 512), torch.bfloat16, self.device, 64)
            self.pa_ring.zero_()
            self.pa_win_mask = _alloc_aligned((128,), torch.float32, self.device, 64)
            self.pa_cp = _alloc_aligned((6, 512, 512), torch.bfloat16, self.device, 64)
            self.pa_cp.zero_()
            self.pa_cmp_mask = _alloc_aligned((6, 512), torch.float32, self.device, 64)
            self.pa_pos_i64 = _alloc_aligned((8,), torch.int64, self.device, 64)
            self.pa_attn_ws = _alloc_aligned((6 * 1024 * 1024,), torch.uint8, self.device, 64)
            self.pa_attn_ws.zero_()
            max_rope_len = min(int(getattr(hf_cfg, "max_position_embeddings", 131072)), 131072)
            self.rope_uncomp = _build_rope_table(hf_cfg, False, max_rope_len, self.device)
            self.rope_comp = _build_rope_table(hf_cfg, True, max_rope_len, self.device)

        t_pack0 = time.perf_counter()
        from sgl_npu_mega.models.dsv41_flash.pack_cache import PackCache

        pack_cache = PackCache.open(
            model_path,
            self.rank,
            world=WORLD,
            flags={
                "normal_attn_pa": bool(self.enable_normal_attn_pa),
                "indexed_hybrid": bool(self.enable_indexed_hybrid),
                "fused_index_q": bool(getattr(self, "enable_fused_index_q", False)),
                "w13_hybrid_fp4": bool(getattr(self, "enable_w13_hybrid_fp4", False)),
            },
        )
        if self.rank == 0:
            if pack_cache is None:
                print("[sgl_npu_mega][tpot41] Pack cache disabled", flush=True)
            else:
                print(f"[sgl_npu_mega][tpot41] Pack cache {pack_cache.root}", flush=True)
        reader = _SafetensorSliceReader(model_path)
        self.moe_layers: list[dict[str, Any]] = []
        self.hc_layers: list[dict[str, Any]] = []
        cache_hits = 0
        moe_keys = {"b", "sb", "db", "dsb", "shup", "shdown"}
        try:
            for idx, layer in enumerate(layers):
                cached = pack_cache.load_layer(idx, self.device) if pack_cache is not None else None
                layer_from_cache = cached is not None and moe_keys <= cached.keys()
                if layer_from_cache:
                    b, sb, db, dsb = cached["b"], cached["sb"], cached["db"], cached["dsb"]
                    shup, shdown = cached["shup"], cached["shdown"]
                else:
                    b, sb, db, dsb, shup, shdown = reader.load_layer_tp8_moe(
                        idx, self.rank, self.device, group=self.reducer.device_group,
                        native_mx4_w13=self.enable_w13_hybrid_fp4,
                    )

                gate = layer.mlp.gate
                gate_w = gate.weight.data.to(torch.bfloat16).contiguous()
                bias = _alloc_aligned((768,), torch.float32, self.device, 64)
                bias.zero_()
                bias[:E_TARGET].copy_(gate.e_score_correction_bias.data.float())

                ffn_fn = _alloc_aligned((24, 4 * D), torch.float32, self.device, 64)
                ffn_fn.copy_(layer.hc_ffn_fn.data.float())
                ffn_fn_dual = _pack_fn_dual(layer.hc_ffn_fn.data)
                ffn_base = _alloc_aligned((32,), torch.float32, self.device, 64)
                ffn_base.zero_()
                ffn_base[:24].copy_(layer.hc_ffn_base.data.float())
                ffn_scale = _alloc_aligned((8,), torch.float32, self.device, 64)
                ffn_scale.zero_()
                ffn_scale[:3].copy_(layer.hc_ffn_scale.data.float().flatten()[:3])
                ffn_norm = _alloc_aligned((D,), torch.float32, self.device, 64)
                ffn_norm.copy_(layer.post_attention_layernorm.weight.data.float())

                # Per-layer output + aligned input staging buffers (graph-safe fixed addresses)
                v: dict[str, torch.Tensor] = dict(self.shared_scratch)
                v.update(
                    gate=gate_w,
                    bias=bias,
                    shup=shup,
                    shdown=shdown,
                    b=b,
                    sb=sb,
                    db=db,
                    dsb=dsb,
                    fn=ffn_fn,
                    fn_dual=ffn_fn_dual,
                    base=ffn_base,
                    scale=ffn_scale,
                    norm=ffn_norm,
                    table=lut_buf,
                    out=_alloc_aligned((6, D), torch.float32, self.device, 64),
                    res=_alloc_aligned((6, 1, 4, D), torch.bfloat16, self.device, 64),
                    next_pre=_alloc_aligned((6, 1, 4), torch.float32, self.device, 64),
                    next_post=_alloc_aligned((6, 1, 4), torch.float32, self.device, 64),
                    next_comb=_alloc_aligned((6, 1, 4, 4), torch.float32, self.device, 64),
                    h_in=_alloc_aligned((6, 1, 4, D), torch.bfloat16, self.device, 64),
                    attn_in=_alloc_aligned((6, 1, D), torch.float32, self.device, 64),
                    post_in=_alloc_aligned((6, 1, 4), torch.float32, self.device, 64),
                    comb_in=_alloc_aligned((6, 1, 4, 4), torch.float32, self.device, 64),
                    pre_in=_alloc_aligned((6, 1, 4), torch.float32, self.device, 64),
                )
                ptrs = (_PTR * 39)()
                for slot_i, k in enumerate(_TARGET_SPEC_KEYS):
                    if k in v:
                        ptrs[slot_i] = v[k].data_ptr()
                ptrs[24] = v["h_in"].data_ptr()
                ptrs[25] = v["attn_in"].data_ptr()
                ptrs[26] = v["post_in"].data_ptr()
                ptrs[27] = v["comb_in"].data_ptr()
                ptrs[28] = v["pre_in"].data_ptr()

                routed_scale = float(
                    getattr(layer.mlp, "routed_scaling_factor", None)
                    or getattr(gate, "routed_scaling_factor", 1.5)
                )
                hc_cfg = layer.hc_cfg
                scalars = (1.0, routed_scale, float(hc_cfg.eps), float(hc_cfg.rms_eps))
                mb_w_ptrs = (
                    v["gate"].data_ptr(), v["bias"].data_ptr(), v["shup"].data_ptr(), v["shdown"].data_ptr(),
                    v["b"].data_ptr(), v["sb"].data_ptr(), v["db"].data_ptr(), v["dsb"].data_ptr(),
                    v["table"].data_ptr(), v["fn_dual"].data_ptr(), v["base"].data_ptr(), v["scale"].data_ptr(),
                    v["norm"].data_ptr(),
                )
                self.moe_layers.append(dict(v=v, ptrs=ptrs, scalars=scalars, mb_w_ptrs=mb_w_ptrs))

                # Stage-0 Attn HC buffers (for libhc.so, T <= 8)
                attn_base = _alloc_aligned((32,), torch.float32, self.device, 64)
                attn_base.zero_()
                attn_base[:24].copy_(layer.hc_attn_base.data.float())
                attn_scale = _alloc_aligned((8,), torch.float32, self.device, 64)
                attn_scale.zero_()
                attn_scale[:3].copy_(layer.hc_attn_scale.data.float().flatten()[:3])
                attn_norm = _alloc_aligned((D,), torch.float32, self.device, 64)
                attn_norm.copy_(layer.input_layernorm.weight.data.float())
                self.hc_layers.append(
                    dict(
                        fn_dual=_pack_fn_dual(layer.hc_attn_fn.data),
                        base=attn_base,
                        scale=attn_scale,
                        norm=attn_norm,
                        res=_alloc_aligned((8, 4, D), torch.bfloat16, self.device, 64),
                        y=_alloc_aligned((64, D), torch.bfloat16, self.device, 64),
                        nxt=_alloc_aligned((64, 4), torch.float32, self.device, 64),
                        post=_alloc_aligned((64, 4), torch.float32, self.device, 64),
                        comb=_alloc_aligned((64, 4, 4), torch.float32, self.device, 64),
                        pre_in=_alloc_aligned((64, 4), torch.float32, self.device, 64),
                        eps=float(hc_cfg.eps),
                        rms_eps=float(hc_cfg.rms_eps),
                        rounds=int(hc_cfg.sinkhorn_iters),
                    )
                )
                packed_layer = {
                    "b": b, "sb": sb, "db": db, "dsb": dsb, "shup": shup, "shdown": shdown,
                }
                if self.enable_normal_attn_pa and (self.enable_indexed_hybrid or idx not in index_source_ids):
                    sa = layer.self_attn
                    attn_keys = ("b_in", "sb_in", "b_q", "sb_q", "b_a", "sb_a", "b_b", "sb_b")
                    if cached is not None and set(attn_keys) <= cached.keys():
                        mxw = {name: cached[name] for name in attn_keys}
                    else:
                        mxw = reader.load_layer_tp8_normal_attn(idx, self.rank, self.device)
                        layer_from_cache = False
                    packed_layer.update(mxw)
                    c_ratio = int(getattr(sa, "compress_ratio", 0))
                    sink_slice = getattr(sa, "_attn_sink_local_slice", slice(self.rank * 8, (self.rank + 1) * 8))
                    sink_local = _alloc_aligned((8,), torch.float32, self.device, 64)
                    sink_local.copy_(sa.attn_sink.data[sink_slice].float())
                    self.pa_attn_layers[idx] = dict(
                        **mxw,
                        qn=sa.q_norm.weight.data.to(torch.bfloat16).contiguous(),
                        kn=sa.kv_norm.weight.data.to(torch.bfloat16).contiguous(),
                        sink=sink_local,
                        table=self.rope_comp if c_ratio > 0 else self.rope_uncomp,
                        compress_ratio=c_ratio,
                        eps=float(getattr(sa, "eps", hc_cfg.rms_eps)),
                        out_f32=_alloc_aligned((1, 6, D), torch.float32, self.device, 64),
                    )
                    if self.enable_fused_index_q and idx in index_source_ids:
                        idxer = getattr(sa, "indexer", None)
                        if (
                            idxer is not None
                            and int(getattr(idxer, "n_heads", 0)) == 32
                            and int(getattr(idxer, "index_head_dim", 0)) == 128
                            and int(getattr(idxer, "rope_head_dim", 0)) == 64
                        ):
                            if cached is not None and {"b_idx_q", "sb_idx_q"} <= cached.keys():
                                b_iq, sb_iq = cached["b_idx_q"], cached["sb_idx_q"]
                            else:
                                b_iq, sb_iq = reader._load_proj_mx8_slice(
                                    (f"layers.{idx}.attn.indexer.wq_b",), None, self.rank, 128, self.device
                                )
                                layer_from_cache = False
                            packed_layer["b_idx_q"] = b_iq
                            packed_layer["sb_idx_q"] = sb_iq
                            w_proj = idxer.weights_proj.weight.data.to(torch.bfloat16).contiguous()
                            fc = getattr(sa, "freqs_cis", None)
                            if fc is not None and fc.is_complex() and int(fc.shape[-1]) == 32:
                                fcid = id(fc)
                                rtbl = self._idx_rope_cache.get(fcid)
                                if rtbl is None:
                                    rtbl = torch.stack((fc.real.float(), fc.imag.float()), dim=1).contiguous().to(self.device)
                                    self._idx_rope_cache[fcid] = rtbl
                            else:
                                rtbl = self.pa_attn_layers[idx]["table"]
                            if getattr(idxer, "_tpot41_knorm_f32", None) is None and getattr(idxer, "k_norm", None) is not None:
                                idxer._tpot41_knorm_f32 = idxer.k_norm.weight.data.to(torch.float32).contiguous()
                            self.idx_q_layers[idx] = dict(
                                b_idx_q=b_iq,
                                sb_idx_q=sb_iq,
                                w_proj=w_proj,
                                table=rtbl,
                                hw_scale=float(idxer.head_weight_scale),
                            )
                if layer_from_cache:
                    cache_hits += 1
                elif pack_cache is not None:
                    try:
                        pack_cache.save_layer(idx, packed_layer)
                    except OSError as exc:
                        if self.rank == 0:
                            print(
                                f"[sgl_npu_mega][tpot41] Pack cache save failed for layer {idx}: {exc}",
                                flush=True,
                            )
                        pack_cache = None
                if self.rank == 0 and (idx + 1) % 10 == 0:
                    free_gb, total_gb = (x / (1024**3) for x in torch.npu.mem_get_info())
                    print(
                        f"[sgl_npu_mega][tpot41] Packed {idx + 1}/{n_layers} layers in {time.perf_counter() - t_pack0:.1f}s "
                        f"(HBM used={total_gb - free_gb:.2f}/{total_gb:.2f} GiB, cache hits={cache_hits})",
                        flush=True,
                    )
            self._init_fused_engram(model, reader)
            self._init_fused_tap(model)
            self._init_mte_embed(model)
        finally:
            reader.close()
        gc.collect()
        torch.npu.empty_cache()
        if self.rank == 0:
            free_gb, total_gb = (x / (1024**3) for x in torch.npu.mem_get_info())
            print(
                f"[sgl_npu_mega][tpot41] Packed 40 Target layers in {time.perf_counter() - t_pack0:.1f}s "
                f"(sym-288 {sym} + libhc.so"
                f"{f' + {len(self.pa_attn_layers)}x PA-NormalAttn' if self.enable_normal_attn_pa else ''}"
                f"{' + OpCommand(async)' if self.opcmd.enabled else ''}) | "
                f"HBM used={total_gb - free_gb:.2f}/{total_gb:.2f} GiB, cache hits={cache_hits}/{n_layers}",
                flush=True,
            )

    def _call_gather_cmp(self, cmp_kv, cmp_pt, topk, topk_len, rows: int) -> int:
        if self.opcmd.enabled:
            self._opcmd_keep.extend((cmp_pt, topk, topk_len))
            return self.opcmd.lib.opcmd_pa_gather_cmp(
                self.pa_gather_cmp_ptr,
                cmp_kv.data_ptr(), cmp_pt.data_ptr(), topk.data_ptr(), topk_len.data_ptr(),
                self.pa_lut_fp4.data_ptr(), self.pa_cp.data_ptr(), self.pa_cmp_mask.data_ptr(),
                rows, int(cmp_kv.shape[1]), int(cmp_pt.shape[1]),
            )
        stream = int(torch.npu.current_stream(self.device).npu_stream)
        return self.pa_gather_cmp_fn(
            cmp_kv.data_ptr(), cmp_pt.data_ptr(), topk.data_ptr(), topk_len.data_ptr(),
            self.pa_lut_fp4.data_ptr(), self.pa_cp.data_ptr(), self.pa_cmp_mask.data_ptr(),
            rows, int(cmp_kv.shape[1]), int(cmp_pt.shape[1]), stream,
        )

    def _call_gather_ori(self, ori_kv, swa_pt) -> int:
        if self.opcmd.enabled:
            self._opcmd_keep.append(swa_pt)
            return self.opcmd.lib.opcmd_pa_gather_ori(
                self.pa_gather_ori_ptr,
                ori_kv.data_ptr(), swa_pt.data_ptr(), self.pa_pos_i64.data_ptr(),
                self.pa_lut_fp8.data_ptr(), self.pa_ring.data_ptr(), self.pa_win_mask.data_ptr(),
                int(swa_pt.shape[1]),
            )
        stream = int(torch.npu.current_stream(self.device).npu_stream)
        return self.pa_gather_ori_fn(
            ori_kv.data_ptr(), swa_pt.data_ptr(), self.pa_pos_i64.data_ptr(),
            self.pa_lut_fp8.data_ptr(), self.pa_ring.data_ptr(), self.pa_win_mask.data_ptr(),
            int(swa_pt.shape[1]), stream,
        )

    def _call_scatter_ori(self, swa_loc, ori_kv, rows: int) -> int:
        if self.opcmd.enabled:
            self._opcmd_keep.append(swa_loc)
            return self.opcmd.lib.opcmd_pa_scatter_ori(
                self.pa_scatter_ori_ptr,
                self.pa_attn_ws.data_ptr() + 448 * 1024,
                swa_loc.data_ptr(), ori_kv.data_ptr(),
                rows, 1 if swa_loc.dtype == torch.int64 else 0,
                int(ori_kv.shape[0] * ori_kv.shape[1]),
            )
        stream = int(torch.npu.current_stream(self.device).npu_stream)
        return self.pa_scatter_ori_fn(
            self.pa_attn_ws.data_ptr() + 448 * 1024,
            swa_loc.data_ptr(), ori_kv.data_ptr(),
            rows, 1 if swa_loc.dtype == torch.int64 else 0,
            int(ori_kv.shape[0] * ori_kv.shape[1]), stream,
        )

    def _prof_begin(self, tag: str) -> Any:
        if not (self._prof_layers and self.rank == 0 and self._prof_step == 2):
            return None
        ev = torch.npu.Event(enable_timing=True)
        ev.record()
        return ev

    def _prof_end(self, tag: str, e0: Any) -> None:
        if e0 is None:
            return
        e1 = torch.npu.Event(enable_timing=True)
        e1.record()
        self._prof_evs.setdefault(tag, []).append((e0, e1))

    def _get_pa_step_meta(
        self, positions: torch.Tensor, forward_batch: Any, attn_backend: Any
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
        pos_ptr = positions.data_ptr()
        cache = self._pa_step_cache
        if cache is not None and cache[0] == pos_ptr:
            return cache[1], cache[2], cache[3]
        self.pa_pos_i64[:6].copy_(positions.reshape(-1)[:6])
        fm = attn_backend.forward_metadata
        swa_pt = fm.swa_page_table
        if swa_pt.dtype != torch.int32 or not swa_pt.is_contiguous():
            swa_pt = swa_pt.to(torch.int32).contiguous()
        swa_loc = attn_backend.get_swa_out_cache_loc(forward_batch).reshape(-1)
        if not swa_loc.is_contiguous():
            swa_loc = swa_loc.contiguous()
        cmp_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._pa_step_cache = (pos_ptr, swa_pt, swa_loc, cmp_cache)
        return swa_pt, swa_loc, cmp_cache

    def _get_cmp_meta(
        self,
        fm: Any,
        c_ratio: int,
        cmp_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pair = cmp_cache.get(c_ratio)
        if pair is not None:
            return pair
        cmp_pt = getattr(fm, f"c{c_ratio}_page_table")
        if cmp_pt.dtype != torch.int32 or not cmp_pt.is_contiguous():
            cmp_pt = cmp_pt.to(torch.int32).contiguous()
        topk_len = getattr(fm, f"dsv41_cmp_topk_length_c{c_ratio}")
        if topk_len.dtype != torch.int32 or not topk_len.is_contiguous():
            topk_len = topk_len.to(torch.int32).contiguous()
        pair = (cmp_pt, topk_len)
        cmp_cache[c_ratio] = pair
        return pair

    def run_normal_attn_pa(
        self,
        layer_id: int,
        h: torch.Tensor,
        pre: torch.Tensor | None,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        positions: torch.Tensor,
        forward_batch: Any,
        tap_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run fused Stage-0 mHC + PA_BBND Normal Attention + inline 1-RTT MTE AllReduce (T=6, bs=1)."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        pa = self.pa_attn_layers[layer_id]
        hc = self.hc_layers[layer_id]
        stream = int(torch.npu.current_stream(self.device).npu_stream)

        attn_backend = get_attn_backend()
        fm = attn_backend.forward_metadata
        pool = attn_backend.token_to_kv_pool
        swa_pt, swa_loc, cmp_cache = self._get_pa_step_meta(positions, forward_batch, attn_backend)
        ori_kv = pool.get_swa_buffer(layer_id).view(torch.uint8)

        c_ratio = pa["compress_ratio"]
        if c_ratio > 0 and layer_id in self.cmp_gather_before:
            cmp_kv = pool.get_compress_buffer(layer_id, False).view(torch.uint8)
            cmp_pt, topk_len = self._get_cmp_meta(fm, c_ratio, cmp_cache)
            topk = (
                attn_backend._dsv41_topk_for_layer(fm, layer_id, c_ratio)
                if hasattr(attn_backend, "_dsv41_topk_for_layer")
                else getattr(fm, f"c{c_ratio}_topk_indices")
            )
            if topk.dtype != torch.int32 or not topk.is_contiguous():
                topk = topk.to(torch.int32).contiguous()
            rc = self._call_gather_cmp(cmp_kv, cmp_pt, topk, topk_len, 6)
            if rc != 0:
                raise RuntimeError(f"run_pa_gather_cmp_kv failed at L{layer_id} (rc={rc})")

        use_inline_ori = self.enable_inline_pa_ori
        if not use_inline_ori:
            rc = self._call_gather_ori(ori_kv, swa_pt)
            if rc != 0:
                raise RuntimeError(f"run_pa_gather_ori_kv failed at L{layer_id} (rc={rc})")

        h_c = h if h.is_contiguous() else h.contiguous()
        pre_keep = None
        if pre is None:
            pre_ptr = self.onehot_8.data_ptr()
        elif pre.dtype == torch.float32 and pre.is_contiguous() and (pre.data_ptr() & 63) == 0:
            pre_ptr = pre.data_ptr()
            pre_keep = pre
        else:
            hc["pre_in"][:6].copy_(pre.reshape(6, 4))
            pre_ptr = hc["pre_in"].data_ptr()

        if pending is None:
            merge_mode = 0
            x_c = post_in_c = comb_in_c = None
            x_ptr = post_in_ptr = comb_in_ptr = res_ptr = 0
            x_is_fp32 = 0
            res_out = h_c
        else:
            merge_mode = 1
            x_in, post_in, comb_in = pending
            x_c = x_in if x_in.is_contiguous() else x_in.contiguous()
            post_in_c = (
                post_in
                if (post_in.dtype == torch.float32 and post_in.is_contiguous())
                else post_in.float().contiguous()
            )
            comb_in_c = (
                comb_in
                if (comb_in.dtype == torch.float32 and comb_in.is_contiguous())
                else comb_in.float().contiguous()
            )
            x_is_fp32 = 1 if x_c.dtype == torch.float32 else 0
            x_ptr = x_c.data_ptr()
            post_in_ptr = post_in_c.data_ptr()
            comb_in_ptr = comb_in_c.data_ptr()
            res_out = hc["res"][:6]
            res_ptr = hc["res"].data_ptr()

        ncp = 512 if c_ratio > 0 else 0
        cp_stride = 512 * 512 if c_ratio > 0 else 0
        out_f32 = pa["out_f32"]
        tap_ptr = tap_out.data_ptr() if (tap_out is not None and merge_mode == 1) else 0
        rank, win_arr = self.reducer.windows()

        if use_inline_ori:
            do_verify = (
                os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                and not self._inline_pa_ori_verified_hc
                and not torch.npu.is_current_stream_capturing()
            )
            ori_bak = valid_slots = None
            if do_verify:
                self._inline_pa_ori_verified_hc = True
                ori_2d = ori_kv.view(-1, 544)
                loc6 = swa_loc[:6].long()
                valid_slots = torch.unique(loc6[(loc6 >= 0) & (loc6 < ori_2d.shape[0])])
                if valid_slots.numel() > 0:
                    ori_bak = ori_2d[valid_slots].clone()
            max_pages_flags = (int(swa_pt.shape[1]) & 0x7FFFFFFF) | (
                (1 if swa_loc.dtype == torch.int64 else 0) << 31
            )
            max_slots = int(ori_kv.shape[0] * ori_kv.shape[1])
            arr35 = (_PTR * 35)(
                pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
                pa["qn"].data_ptr(), pa["kn"].data_ptr(),
                pa["b_q"].data_ptr(), pa["sb_q"].data_ptr(),
                pa["b_a"].data_ptr(), pa["sb_a"].data_ptr(),
                pa["b_b"].data_ptr(), pa["sb_b"].data_ptr(),
                self.pa_ring.data_ptr(), self.pa_cp.data_ptr(),
                pa["table"].data_ptr(), pa["sink"].data_ptr(),
                out_f32.data_ptr(), self.pa_attn_ws.data_ptr(),
                h_c.data_ptr(), pre_ptr, hc["fn_dual"].data_ptr(),
                x_ptr, post_in_ptr, comb_in_ptr,
                hc["base"].data_ptr(), hc["scale"].data_ptr(), hc["norm"].data_ptr(),
                res_ptr, 0, tap_ptr,
                hc["nxt"].data_ptr(), hc["post"].data_ptr(), hc["comb"].data_ptr(),
                ori_kv.data_ptr(), swa_pt.data_ptr(),
                self.pa_lut_fp8.data_ptr(), swa_loc.data_ptr(),
            )
            if self.opcmd.enabled:
                self._opcmd_keep.extend((h_c, pre_keep, x_c, post_in_c, comb_in_c, tap_out, swa_pt, swa_loc))
                rc = self.opcmd.lib.opcmd_attn_hc_pa_ori_comm(
                    self.attn_pa_hc_ori_comm_ptr,
                    arr35,
                    self.pa_pos_i64.data_ptr(),
                    self.pa_win_mask.data_ptr(),
                    self.pa_cmp_mask.data_ptr(),
                    max_pages_flags, max_slots,
                    0, ncp, cp_stride, 6, merge_mode,
                    pa["eps"], x_is_fp32, hc["eps"], hc["rms_eps"], hc["rounds"], 9,
                    rank, win_arr,
                )
            else:
                rc = self.attn_pa_hc_ori_comm_fn(
                    arr35,
                    self.pa_pos_i64.data_ptr(),
                    self.pa_win_mask.data_ptr(),
                    self.pa_cmp_mask.data_ptr(),
                    max_pages_flags, max_slots,
                    0, ncp, cp_stride, 6, merge_mode,
                    pa["eps"], x_is_fp32, hc["eps"], hc["rms_eps"], hc["rounds"], 9,
                    rank, win_arr, stream,
                )
            if rc != 0:
                raise RuntimeError(f"ag_run_hc_pa_ori_mx8_comm failed at L{layer_id} (rc={rc})")
            if not self._inline_pa_ori_logged and self.rank == 0:
                self._inline_pa_ori_logged = True
                print(
                    "[sgl_npu_mega][tpot41] ACTIVE: Stage 6D Inline PA Ori-KV Gather+Scatter "
                    "(eliminates 80 pa_kv_bridge launches/step)",
                    flush=True,
                )
            if do_verify:
                out_inl = out_f32.clone()
                ring_inl = self.pa_ring.clone()
                mask_inl = self.pa_win_mask.clone()
                ori_inl = ori_kv.view(-1, 544)[valid_slots].clone() if valid_slots is not None and valid_slots.numel() > 0 else None
                if ori_bak is not None and valid_slots is not None:
                    ori_kv.view(-1, 544)[valid_slots] = ori_bak
                rc_g = self._call_gather_ori(ori_kv, swa_pt)
                arr31 = (_PTR * 31)(*[arr35[i] for i in range(31)])
                if self.opcmd.enabled:
                    rc_a = self.opcmd.lib.opcmd_attn_hc_pa_comm(
                        self.attn_pa_hc_comm_ptr, arr31,
                        self.pa_pos_i64.data_ptr(), self.pa_win_mask.data_ptr(), self.pa_cmp_mask.data_ptr(),
                        0, ncp, cp_stride, 6, merge_mode,
                        pa["eps"], x_is_fp32, hc["eps"], hc["rms_eps"], hc["rounds"], 9, rank, win_arr,
                    )
                else:
                    rc_a = self.attn_pa_hc_comm_fn(
                        arr31, self.pa_pos_i64.data_ptr(), self.pa_win_mask.data_ptr(), self.pa_cmp_mask.data_ptr(),
                        0, ncp, cp_stride, 6, merge_mode,
                        pa["eps"], x_is_fp32, hc["eps"], hc["rms_eps"], hc["rounds"], 9, rank, win_arr, stream,
                    )
                rc_s = self._call_scatter_ori(swa_loc, ori_kv, 6)
                if self.rank == 0:
                    out_err = float((out_inl - out_f32).abs().max().item())
                    ring_err = float((ring_inl.float() - self.pa_ring.float()).abs().max().item())
                    mask_err = float((mask_inl - self.pa_win_mask).abs().max().item())
                    scat_diff = int((ori_inl != ori_kv.view(-1, 544)[valid_slots]).sum().item()) if ori_inl is not None else 0
                    print(
                        f"[sgl_npu_mega][s6_parity] INLINE_PA_ORI_HC L{layer_id} (rc={rc_g}/{rc_a}/{rc_s}): "
                        f"out_err={out_err:.6f} ring_err={ring_err:.6f} mask_err={mask_err:.6f} scatter_byte_diff={scat_diff}",
                        flush=True,
                    )
            return res_out, out_f32.view(6, D), hc["nxt"][:6], hc["post"][:6], hc["comb"][:6]

        arr = (_PTR * 31)(
            pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
            pa["qn"].data_ptr(), pa["kn"].data_ptr(),
            pa["b_q"].data_ptr(), pa["sb_q"].data_ptr(),
            pa["b_a"].data_ptr(), pa["sb_a"].data_ptr(),
            pa["b_b"].data_ptr(), pa["sb_b"].data_ptr(),
            self.pa_ring.data_ptr(), self.pa_cp.data_ptr(),
            pa["table"].data_ptr(), pa["sink"].data_ptr(),
            out_f32.data_ptr(), self.pa_attn_ws.data_ptr(),
            h_c.data_ptr(), pre_ptr, hc["fn_dual"].data_ptr(),
            x_ptr, post_in_ptr, comb_in_ptr,
            hc["base"].data_ptr(), hc["scale"].data_ptr(), hc["norm"].data_ptr(),
            res_ptr, 0, tap_ptr,
            hc["nxt"].data_ptr(), hc["post"].data_ptr(), hc["comb"].data_ptr(),
        )
        if self.opcmd.enabled:
            self._opcmd_keep.extend((h_c, pre_keep, x_c, post_in_c, comb_in_c, tap_out))
            rc = self.opcmd.lib.opcmd_attn_hc_pa_comm(
                self.attn_pa_hc_comm_ptr,
                arr,
                self.pa_pos_i64.data_ptr(),
                self.pa_win_mask.data_ptr(),
                self.pa_cmp_mask.data_ptr(),
                0, ncp, cp_stride, 6, merge_mode,
                pa["eps"], x_is_fp32, hc["eps"], hc["rms_eps"], hc["rounds"], 9,
                rank, win_arr,
            )
        else:
            rc = self.attn_pa_hc_comm_fn(
                arr,
                self.pa_pos_i64.data_ptr(),
                self.pa_win_mask.data_ptr(),
                self.pa_cmp_mask.data_ptr(),
                0,  # fallback pos (live int64 read from pa_pos_i64)
                ncp,
                cp_stride,
                6,
                merge_mode,
                pa["eps"],
                x_is_fp32,
                hc["eps"],
                hc["rms_eps"],
                hc["rounds"],
                9,
                rank,
                win_arr,
                stream,
            )
        if rc != 0:
            raise RuntimeError(f"ag_run_hc_pa_mx8_comm failed at L{layer_id} (rc={rc})")

        rc = self._call_scatter_ori(swa_loc, ori_kv, 6)
        if rc != 0:
            raise RuntimeError(f"run_pa_scatter_ori_kv failed at L{layer_id} (rc={rc})")

        return res_out, out_f32.view(6, D), hc["nxt"][:6], hc["post"][:6], hc["comb"][:6]

    def run_normal_attn_pa_from_x(
        self,
        layer_id: int,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
    ) -> torch.Tensor:
        """Run Normal PA Attn (`ag_run_pa_mx8_comm`) from pre-normalized `x` (used after fused Engram HC boundary)."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        pa = self.pa_attn_layers[layer_id]
        attn_backend = get_attn_backend()
        pool = attn_backend.token_to_kv_pool
        swa_pt, swa_loc, _ = self._get_pa_step_meta(positions, forward_batch, attn_backend)
        ori_kv = pool.get_swa_buffer(layer_id).view(torch.uint8)
        out_f32 = pa["out_f32"]
        rank, win_arr = self.reducer.windows()
        x_c = x if x.is_contiguous() else x.contiguous()
        if self.enable_inline_pa_ori:
            max_pages_flags = (int(swa_pt.shape[1]) & 0x7FFFFFFF) | (
                (1 if swa_loc.dtype == torch.int64 else 0) << 31
            )
            max_slots = int(ori_kv.shape[0] * ori_kv.shape[1])
            p24 = (_PTR * 24)(
                x_c.data_ptr(),
                pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
                pa["qn"].data_ptr(), pa["kn"].data_ptr(),
                pa["b_q"].data_ptr(), pa["sb_q"].data_ptr(),
                pa["b_a"].data_ptr(), pa["sb_a"].data_ptr(),
                pa["b_b"].data_ptr(), pa["sb_b"].data_ptr(),
                self.pa_ring.data_ptr(), self.pa_cp.data_ptr(),
                pa["table"].data_ptr(), pa["sink"].data_ptr(),
                out_f32.data_ptr(), self.pa_attn_ws.data_ptr(),
                self.pa_pos_i64.data_ptr(),
                self.pa_win_mask.data_ptr(),
                self.pa_cmp_mask.data_ptr(),
                ori_kv.data_ptr(), swa_pt.data_ptr(),
                self.pa_lut_fp8.data_ptr(), swa_loc.data_ptr(),
            )
            if self.opcmd.enabled:
                self._opcmd_keep.extend((x_c, swa_pt, swa_loc))
                rc = self.opcmd.lib.opcmd_attn_pa_ori_comm(
                    self.attn_pa_ori_comm_ptr, p24, max_pages_flags, max_slots,
                    0, 0, 0, 6, pa["eps"], 9, rank, win_arr,
                )
            else:
                stream = int(torch.npu.current_stream(self.device).npu_stream)
                rc = self.attn_pa_ori_comm_fn(
                    p24, max_pages_flags, max_slots,
                    0, 0, 0, 6, pa["eps"], 9, rank, win_arr, stream,
                )
            if rc != 0:
                raise RuntimeError(f"Normal(from_x) ag_run_pa_ori_mx8_comm failed at L{layer_id} (rc={rc})")
            return out_f32.view(6, D)

        rc = self._call_gather_ori(ori_kv, swa_pt)
        if rc != 0:
            raise RuntimeError(f"Normal(from_x) run_pa_gather_ori_kv failed at L{layer_id} (rc={rc})")

        if self.opcmd.enabled:
            self._opcmd_keep.append(x_c)
            p20 = (_PTR * 20)(
                x_c.data_ptr(),
                pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
                pa["qn"].data_ptr(), pa["kn"].data_ptr(),
                pa["b_q"].data_ptr(), pa["sb_q"].data_ptr(),
                pa["b_a"].data_ptr(), pa["sb_a"].data_ptr(),
                pa["b_b"].data_ptr(), pa["sb_b"].data_ptr(),
                self.pa_ring.data_ptr(), self.pa_cp.data_ptr(),
                pa["table"].data_ptr(), pa["sink"].data_ptr(),
                out_f32.data_ptr(), self.pa_attn_ws.data_ptr(),
                self.pa_pos_i64.data_ptr(),
                self.pa_win_mask.data_ptr(),
                self.pa_cmp_mask.data_ptr(),
            )
            rc = self.opcmd.lib.opcmd_attn_pa_comm(
                self.attn_pa_comm_ptr, p20, 0, 0, 0, 6, pa["eps"], 9, rank, win_arr
            )
        else:
            stream = int(torch.npu.current_stream(self.device).npu_stream)
            rc = self.attn_pa_comm_fn(
                x_c.data_ptr(),
                pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
                pa["qn"].data_ptr(), pa["kn"].data_ptr(),
                pa["b_q"].data_ptr(), pa["sb_q"].data_ptr(),
                pa["b_a"].data_ptr(), pa["sb_a"].data_ptr(),
                pa["b_b"].data_ptr(), pa["sb_b"].data_ptr(),
                self.pa_ring.data_ptr(), self.pa_cp.data_ptr(),
                pa["table"].data_ptr(), pa["sink"].data_ptr(),
                out_f32.data_ptr(), self.pa_attn_ws.data_ptr(),
                self.pa_pos_i64.data_ptr(),
                self.pa_win_mask.data_ptr(),
                self.pa_cmp_mask.data_ptr(),
                0, 0, 0, 6, pa["eps"], 9, rank, win_arr, stream,
            )
        if rc != 0:
            raise RuntimeError(f"Normal(from_x) ag_run_pa_mx8_comm failed at L{layer_id} (rc={rc})")

        rc = self._call_scatter_ori(swa_loc, ori_kv, 6)
        if rc != 0:
            raise RuntimeError(f"Normal(from_x) run_pa_scatter_ori_kv failed at L{layer_id} (rc={rc})")
        return out_f32.view(6, D)

    def run_attn_normal_mb(
        self,
        layer_id: int,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        fuse_expand: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        skip_wqa: bool = False,
    ) -> torch.Tensor | None:
        """Run multi-batch (2 <= bs <= 8, T <= 64) PA Attention + 64-AIV 1-wave MTE AllReduce; returns None to fall back."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        pa = self.pa_attn_layers.get(layer_id)
        if pa is None or not self.enable_attn_normal_mb:
            return None
        bs = int(getattr(forward_batch, "batch_size", 0))
        t = int(x.shape[0])
        if (
            bs < 2
            or bs > 8
            or t <= 0
            or t > 64
            or (t % bs) != 0
            or not forward_batch.forward_mode.is_target_verify()
            or getattr(forward_batch, "ragged_verify_layout", None) is not None
            or (getattr(forward_batch, "actual_forward_mode", None) or forward_batch.forward_mode).is_idle()
        ):
            return None
        n_tok = t // bs
        if n_tok < 1 or n_tok > 8:
            return None

        attn_backend = get_attn_backend()
        fm = attn_backend.forward_metadata
        pool = attn_backend.token_to_kv_pool
        if getattr(pool, "uniform_fp8", False):
            return None
        ori_kv = pool.get_swa_buffer(layer_id).view(torch.uint8)
        if int(ori_kv.shape[-1]) != 544:
            return None

        swa_pt = fm.swa_page_table
        if swa_pt is None or int(swa_pt.shape[0]) < bs:
            return None
        if swa_pt.dtype != torch.int32 or not swa_pt.is_contiguous():
            swa_pt = swa_pt.to(torch.int32).contiguous()
        swa_loc = attn_backend.get_swa_out_cache_loc(forward_batch).reshape(-1)
        if int(swa_loc.numel()) < t:
            return None
        if not swa_loc.is_contiguous():
            swa_loc = swa_loc.contiguous()

        c_ratio = pa["compress_ratio"]
        cmp_kv = cmp_pt = topk = topk_len = None
        ncp = cmp_ps = cmp_pt_stride = cmp_mp = 0
        if c_ratio > 0:
            cmp_kv = pool.get_compress_buffer(layer_id, False).view(torch.uint8)
            if int(cmp_kv.shape[-1]) != 320:
                return None
            cmp_pt = getattr(fm, f"c{c_ratio}_page_table", None)
            topk_len = getattr(fm, f"dsv41_cmp_topk_length_c{c_ratio}", None)
            if topk_len is None and hasattr(attn_backend, "_dsv41_cmp_topk_length"):
                topk_len = attn_backend._dsv41_cmp_topk_length(forward_batch, c_ratio)
            topk = (
                attn_backend._dsv41_topk_for_layer(fm, layer_id, c_ratio)
                if hasattr(attn_backend, "_dsv41_topk_for_layer")
                else getattr(fm, f"c{c_ratio}_topk_indices", None)
            )
            if cmp_pt is None or topk is None or int(cmp_pt.shape[0]) < bs or int(topk.shape[0]) < t or int(topk.shape[1]) != 512:
                return None
            if cmp_pt.dtype != torch.int32 or not cmp_pt.is_contiguous():
                cmp_pt = cmp_pt.to(torch.int32).contiguous()
            if topk.dtype != torch.int32 or not topk.is_contiguous():
                topk = topk.to(torch.int32).contiguous()
            if topk_len is not None and (topk_len.dtype != torch.int32 or not topk_len.is_contiguous()):
                topk_len = topk_len.to(torch.int32).contiguous()
            ncp = 512
            cmp_ps = int(cmp_kv.shape[1])
            cmp_pt_stride = int(cmp_pt.stride(0))
            cmp_mp = int(cmp_pt.shape[1])

        x_c = x if (x.dtype == torch.bfloat16 and x.is_contiguous() and (x.data_ptr() & 31) == 0) else x.to(torch.bfloat16).contiguous()
        pos_1d = positions.reshape(-1)
        if pos_1d.dtype == torch.int64 and pos_1d.is_contiguous() and (pos_1d.data_ptr() & 31) == 0:
            pos_t = pos_1d
        else:
            self.attn_mb_pos[:t].copy_(pos_1d[:t])
            pos_t = self.attn_mb_pos

        use_mte64 = getattr(self.reducer, "has_mb64", False) and os.environ.get("MK_TPOT41_MTE64", "1") == "1"
        do_fuse_exp = (
            fuse_expand is not None
            and use_mte64
            and os.environ.get("MK_TPOT41_FUSE_ATTN_MOE_EXP", "1") == "1"
            and (fuse_expand[4].data_ptr() & 31) == 0
        )
        do_skip_wqa = skip_wqa and os.environ.get("MK_TPOT41_SKIP_INDEXED_WQA", "1") == "1"
        flags = (
            1  # with_comm
            | (1 << 2)  # do_scatter_ori
            | ((1 << 3) if swa_loc.dtype == torch.int64 else 0)
            | ((1 << 4) if use_mte64 else 0)
            | ((1 << 7) if do_fuse_exp else 0)
            | ((1 << 13) if do_skip_wqa else 0)
        )
        max_ori_slots = int(ori_kv.shape[0] * ori_kv.shape[1])
        base_ptrs = (
            x_c.data_ptr(),
            pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
            pa["qn"].data_ptr(), pa["kn"].data_ptr(),
            pa["b_q"].data_ptr(), pa["sb_q"].data_ptr(),
            pa["b_a"].data_ptr(), pa["sb_a"].data_ptr(),
            pa["b_b"].data_ptr(), pa["sb_b"].data_ptr(),
            pa["table"].data_ptr(), pa["sink"].data_ptr(),
            self.attn_mb_out.data_ptr(), self.attn_mb_ws.data_ptr(),
            pos_t.data_ptr(),
            ori_kv.data_ptr(), swa_pt.data_ptr(), self.pa_lut_fp8.data_ptr(), swa_loc.data_ptr(),
            cmp_kv.data_ptr() if cmp_kv is not None else 0,
            cmp_pt.data_ptr() if cmp_pt is not None else 0,
            topk.data_ptr() if topk is not None else 0,
            topk_len.data_ptr() if topk_len is not None else 0,
            self.pa_lut_fp4.data_ptr() if cmp_kv is not None else 0,
        )
        exp_keeps: tuple[Any, ...] = ()
        if do_fuse_exp:
            h_e, post_e, comb_e, pre_e, out_res_e = fuse_expand
            if not (h_e.dtype == torch.bfloat16 and h_e.is_contiguous() and (h_e.data_ptr() & 31) == 0):
                self.mb_h_in[:t].copy_(h_e.reshape(t, 4, D))
                h_e = self.mb_h_in[:t]
            if not (post_e.dtype == torch.float32 and post_e.is_contiguous() and (post_e.data_ptr() & 31) == 0):
                self.mb_post_in[:t].copy_(post_e.reshape(t, 4))
                post_e = self.mb_post_in[:t]
            if not (comb_e.dtype == torch.float32 and comb_e.is_contiguous() and (comb_e.data_ptr() & 31) == 0):
                self.mb_comb_in[:t].copy_(comb_e.reshape(t, 4, 4))
                comb_e = self.mb_comb_in[:t]
            if not (pre_e.dtype == torch.float32 and pre_e.is_contiguous() and (pre_e.data_ptr() & 31) == 0):
                self.mb_pre_in[:t].copy_(pre_e.reshape(t, 4))
                pre_e = self.mb_pre_in[:t]
            p_arr = (_PTR * 31)(
                *base_ptrs,
                h_e.data_ptr(), post_e.data_ptr(), comb_e.data_ptr(), pre_e.data_ptr(),
                out_res_e.data_ptr(), self.mb_ws_misc.data_ptr(),
            )
            exp_keeps = (h_e, post_e, comb_e, pre_e, out_res_e)
        else:
            p_arr = (_PTR * 25)(*base_ptrs)
        self._last_attn_pre_expanded = do_fuse_exp
        rank, win_arr = self.reducer.windows()
        if self.opcmd.enabled:
            self._opcmd_keep.extend((x_c, pos_t, swa_pt, swa_loc, cmp_pt, topk, topk_len, *exp_keeps))
            rc = self.opcmd.lib.opcmd_attn_normal_mb(
                self.attn_mb_fn_ptr, p_arr,
                bs, n_tok, int(swa_pt.stride(0)), int(swa_pt.shape[1]), max_ori_slots,
                ncp, cmp_ps, cmp_pt_stride, cmp_mp,
                pa["eps"], rank, flags, win_arr,
            )
        else:
            stream = int(torch.npu.current_stream(self.device).npu_stream)
            rc = self.attn_mb_fn(
                p_arr,
                bs, n_tok, int(swa_pt.stride(0)), int(swa_pt.shape[1]), max_ori_slots,
                ncp, cmp_ps, cmp_pt_stride, cmp_mp,
                pa["eps"], rank, flags, win_arr, _PTR(stream),
            )
        if rc != 0:
            raise RuntimeError(f"libattn_normal_mb.so failed at L{layer_id} bs={bs} n_tok={n_tok} (rc={rc})")
        if not self._attn_mb_logged and self.rank == 0:
            self._attn_mb_logged = True
            print(
                f"[sgl_npu_mega][tpot41] ACTIVE: Multi-Batch PA Attention "
                f"(libattn_normal_mb.so, bs={bs}, T={t}, mte64={use_mte64}, fuse_exp={do_fuse_exp})",
                flush=True,
            )
        if do_skip_wqa and not getattr(self, "_attn_mb_skip_wqa_logged", False) and self.rank == 0:
            self._attn_mb_skip_wqa_logged = True
            print(
                f"[sgl_npu_mega][tpot41] ACTIVE: Skip duplicate wq_a/q_norm on Indexed Attention "
                f"(kFlagSkipWqa=1<<13, L{layer_id}, bs={bs}, T={t})",
                flush=True,
            )
        return self.attn_mb_out[:t]

    def run_attn_normal_mb_hc(
        self,
        layer_id: int,
        h: torch.Tensor,
        pre: torch.Tensor | None,
        positions: torch.Tensor,
        forward_batch: Any,
        tap_out: torch.Tensor | None = None,
        out_res_exp: torch.Tensor | None = None,
        pre_collapsed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Fused multi-batch (2 <= bs <= 8, T <= 64) Stage-0 mHC + optional Aux Tap + PA Attention + RS+AG."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        pa = self.pa_attn_layers.get(layer_id)
        if pa is None or not self.enable_attn_mb_hc:
            return None
        bs = int(getattr(forward_batch, "batch_size", 0))
        t = int(h.shape[0])
        if (
            bs < 2
            or bs > 8
            or t <= 0
            or t > 64
            or (t % bs) != 0
            or not forward_batch.forward_mode.is_target_verify()
            or getattr(forward_batch, "ragged_verify_layout", None) is not None
            or (getattr(forward_batch, "actual_forward_mode", None) or forward_batch.forward_mode).is_idle()
        ):
            return None
        n_tok = t // bs
        if n_tok < 1 or n_tok > 8:
            return None

        attn_backend = get_attn_backend()
        fm = attn_backend.forward_metadata
        pool = attn_backend.token_to_kv_pool
        if getattr(pool, "uniform_fp8", False):
            return None
        ori_kv = pool.get_swa_buffer(layer_id).view(torch.uint8)
        if int(ori_kv.shape[-1]) != 544:
            return None

        swa_pt = fm.swa_page_table
        if swa_pt is None or int(swa_pt.shape[0]) < bs:
            return None
        if swa_pt.dtype != torch.int32 or not swa_pt.is_contiguous():
            swa_pt = swa_pt.to(torch.int32).contiguous()
        swa_loc = attn_backend.get_swa_out_cache_loc(forward_batch).reshape(-1)
        if int(swa_loc.numel()) < t:
            return None
        if not swa_loc.is_contiguous():
            swa_loc = swa_loc.contiguous()

        c_ratio = pa["compress_ratio"]
        cmp_kv = cmp_pt = topk = topk_len = None
        ncp = cmp_ps = cmp_pt_stride = cmp_mp = 0
        if c_ratio > 0:
            cmp_kv = pool.get_compress_buffer(layer_id, False).view(torch.uint8)
            if int(cmp_kv.shape[-1]) != 320:
                return None
            cmp_pt = getattr(fm, f"c{c_ratio}_page_table", None)
            topk_len = getattr(fm, f"dsv41_cmp_topk_length_c{c_ratio}", None)
            if topk_len is None and hasattr(attn_backend, "_dsv41_cmp_topk_length"):
                topk_len = attn_backend._dsv41_cmp_topk_length(forward_batch, c_ratio)
            topk = (
                attn_backend._dsv41_topk_for_layer(fm, layer_id, c_ratio)
                if hasattr(attn_backend, "_dsv41_topk_for_layer")
                else getattr(fm, f"c{c_ratio}_topk_indices", None)
            )
            if cmp_pt is None or topk is None or int(cmp_pt.shape[0]) < bs or int(topk.shape[0]) < t or int(topk.shape[1]) != 512:
                return None
            if cmp_pt.dtype != torch.int32 or not cmp_pt.is_contiguous():
                cmp_pt = cmp_pt.to(torch.int32).contiguous()
            if topk.dtype != torch.int32 or not topk.is_contiguous():
                topk = topk.to(torch.int32).contiguous()
            if topk_len is not None and (topk_len.dtype != torch.int32 or not topk_len.is_contiguous()):
                topk_len = topk_len.to(torch.int32).contiguous()
            ncp = 512
            cmp_ps = int(cmp_kv.shape[1])
            cmp_pt_stride = int(cmp_pt.stride(0))
            cmp_mp = int(cmp_pt.shape[1])

        hc = self.hc_layers[layer_id]
        h_c = h if (h.dtype == torch.bfloat16 and h.is_contiguous() and (h.data_ptr() & 31) == 0) else h.to(torch.bfloat16).contiguous()
        pre_keep = None
        if pre is None:
            pre_ptr = self.onehot_8.data_ptr()
        elif pre.dtype == torch.float32 and pre.is_contiguous() and (pre.data_ptr() & 63) == 0:
            pre_ptr = pre.data_ptr()
            pre_keep = pre
        else:
            hc["pre_in"][:t].copy_(pre.reshape(t, 4))
            pre_ptr = hc["pre_in"].data_ptr()

        pos_1d = positions.reshape(-1)
        if pos_1d.dtype == torch.int64 and pos_1d.is_contiguous() and (pos_1d.data_ptr() & 31) == 0:
            pos_t = pos_1d
        else:
            self.attn_mb_pos[:t].copy_(pos_1d[:t])
            pos_t = self.attn_mb_pos

        use_mte64 = getattr(self.reducer, "has_mb64", False) and os.environ.get("MK_TPOT41_MTE64", "1") == "1"
        do_fuse_exp = (
            out_res_exp is not None
            and use_mte64
            and os.environ.get("MK_TPOT41_FUSE_ATTN_MOE_EXP", "1") == "1"
            and (out_res_exp.data_ptr() & 31) == 0
        )
        flags = (
            1
            | (1 << 2)
            | ((1 << 3) if swa_loc.dtype == torch.int64 else 0)
            | ((1 << 4) if use_mte64 else 0)
            | ((1 << 7) if do_fuse_exp else 0)
            | ((1 << 12) if pre_collapsed else 0)
        )
        max_ori_slots = int(ori_kv.shape[0] * ori_kv.shape[1])
        tap_ptr = tap_out.data_ptr() if tap_out is not None else 0
        base34 = (
            h_c.data_ptr(),
            pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
            pa["qn"].data_ptr(), pa["kn"].data_ptr(),
            pa["b_q"].data_ptr(), pa["sb_q"].data_ptr(),
            pa["b_a"].data_ptr(), pa["sb_a"].data_ptr(),
            pa["b_b"].data_ptr(), pa["sb_b"].data_ptr(),
            pa["table"].data_ptr(), pa["sink"].data_ptr(),
            self.attn_mb_out.data_ptr(), self.attn_mb_ws.data_ptr(),
            pos_t.data_ptr(),
            ori_kv.data_ptr(), swa_pt.data_ptr(), self.pa_lut_fp8.data_ptr(), swa_loc.data_ptr(),
            cmp_kv.data_ptr() if cmp_kv is not None else 0,
            cmp_pt.data_ptr() if cmp_pt is not None else 0,
            topk.data_ptr() if topk is not None else 0,
            topk_len.data_ptr() if topk_len is not None else 0,
            self.pa_lut_fp4.data_ptr() if cmp_kv is not None else 0,
            pre_ptr, hc["fn_dual"].data_ptr(),
            hc["base"].data_ptr(), hc["scale"].data_ptr(), hc["norm"].data_ptr(),
            hc["nxt"].data_ptr(), hc["post"].data_ptr(), hc["comb"].data_ptr(),
            tap_ptr,
        )
        if do_fuse_exp:
            p_hc = (_PTR * 36)(*base34, out_res_exp.data_ptr(), self.mb_ws_misc.data_ptr())
        else:
            p_hc = (_PTR * 34)(*base34)
        self._last_attn_pre_expanded = do_fuse_exp
        rank, win_arr = self.reducer.windows()
        if self.opcmd.enabled:
            self._opcmd_keep.extend((h_c, pre_keep, pos_t, swa_pt, swa_loc, cmp_pt, topk, topk_len, tap_out, out_res_exp))
            rc = self.opcmd.lib.opcmd_attn_normal_mb_hc(
                self.attn_mb_hc_fn_ptr, p_hc,
                bs, n_tok, int(swa_pt.stride(0)), int(swa_pt.shape[1]), max_ori_slots,
                ncp, cmp_ps, cmp_pt_stride, cmp_mp,
                pa["eps"], hc["eps"], hc["rms_eps"], hc["rounds"],
                rank, flags, win_arr,
            )
        else:
            stream = int(torch.npu.current_stream(self.device).npu_stream)
            rc = self.attn_mb_hc_fn(
                p_hc,
                bs, n_tok, int(swa_pt.stride(0)), int(swa_pt.shape[1]), max_ori_slots,
                ncp, cmp_ps, cmp_pt_stride, cmp_mp,
                pa["eps"], hc["eps"], hc["rms_eps"], hc["rounds"],
                rank, flags, win_arr, _PTR(stream),
            )
        if rc != 0:
            raise RuntimeError(f"libattn_normal_mb.so run_attn_normal_mb_hc failed at L{layer_id} bs={bs} n_tok={n_tok} (rc={rc})")
        if not self._attn_mb_hc_logged and self.rank == 0:
            self._attn_mb_hc_logged = True
            print(
                f"[sgl_npu_mega][tpot41] ACTIVE: Fused Multi-Batch mHC + PA Attention "
                f"(run_attn_normal_mb_hc, bs={bs}, T={t}, mte64={use_mte64}, fuse_exp={do_fuse_exp}, pre_col={pre_collapsed})",
                flush=True,
            )
        return h_c, self.attn_mb_out[:t], hc["nxt"][:t], hc["post"][:t], hc["comb"][:t]

    def _ensure_idx_q_backend_hook(self, attn_backend: Any) -> None:
        if not self._idx_q_backend_hooked and hasattr(attn_backend, "_dsv41_index_q"):
            orig_idx_q = getattr(attn_backend, "_tpot41_orig_dsv41_index_q", attn_backend._dsv41_index_q)
            attn_backend._tpot41_orig_dsv41_index_q = orig_idx_q
            rt_ref = self

            def _hooked_dsv41_index_q(self_b, layer_arg, x_arg, q_lora_arg, pos_arg):
                lid_arg = getattr(layer_arg, "layer_id", None)
                if lid_arg is not None and lid_arg in rt_ref._precomputed_index_q:
                    precomp = rt_ref._precomputed_index_q[lid_arg]
                    if int(x_arg.shape[0]) == int(precomp[0].shape[0]):
                        return rt_ref._precomputed_index_q.pop(lid_arg)
                return orig_idx_q(layer_arg, x_arg, q_lora_arg, pos_arg)

            attn_backend._dsv41_index_q = types.MethodType(_hooked_dsv41_index_q, attn_backend)
            self._idx_q_backend_hooked = True

    def run_indexed_q_prologue_mb(
        self,
        layer_id: int,
        h: torch.Tensor | None,
        pre: torch.Tensor | None,
        positions: torch.Tensor,
        attn_backend: Any,
        precomputed_hc: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        pre_collapsed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Fused multi-batch (T <= 64) Indexed Q-Prologue: mHC (optional) + wq_a + weights_proj + q_norm + idx_wq_b + RoPE + MXFP4."""
        if not getattr(self, "enable_indexed_q_prologue_mb", False):
            return None
        iq_entry = self.idx_q_layers.get(layer_id)
        pa = self.pa_attn_layers.get(layer_id)
        if iq_entry is None or pa is None:
            return None

        self._ensure_idx_q_backend_hook(attn_backend)
        hc = self.hc_layers[layer_id]
        if precomputed_hc is not None:
            residual, x, pre_for_ffn, attn_post, attn_comb = precomputed_hc
            t = int(x.shape[0])
            if t < 1 or t > 64:
                return None
            with_hc = 0
            h_c = pre_keep = None
            h_ptr = pre_ptr = 0
            y_c = x if (x.dtype == torch.bfloat16 and x.is_contiguous() and (x.data_ptr() & 31) == 0) else x.to(torch.bfloat16).contiguous()
            y_ptr = y_c.data_ptr()
        else:
            if h is None:
                return None
            t = int(h.shape[0])
            if t < 1 or t > 64:
                return None
            with_hc = 2 if pre_collapsed else 1
            h_c = h if (h.dtype == torch.bfloat16 and h.is_contiguous() and (h.data_ptr() & 31) == 0) else h.to(torch.bfloat16).contiguous()
            pre_keep = None
            if pre is None:
                pre_ptr = self.onehot_8.data_ptr()
            elif pre.dtype == torch.float32 and pre.is_contiguous() and (pre.data_ptr() & 63) == 0:
                pre_ptr = pre.data_ptr()
                pre_keep = pre
            else:
                hc["pre_in"][:t].copy_(pre.reshape(t, 4))
                pre_ptr = hc["pre_in"].data_ptr()
            h_ptr = h_c.data_ptr()
            residual = h_c
            x = hc["y"][:t]
            y_c = None
            y_ptr = hc["y"].data_ptr()
            pre_for_ffn = hc["nxt"][:t]
            attn_post = hc["post"][:t]
            attn_comb = hc["comb"][:t]

        pos_1d = positions.reshape(-1)
        if pos_1d.dtype == torch.int64 and pos_1d.is_contiguous() and (pos_1d.data_ptr() & 31) == 0:
            pos_t = pos_1d
        else:
            self.attn_mb_pos[:t].copy_(pos_1d[:t])
            pos_t = self.attn_mb_pos

        p22 = (_PTR * 22)(
            pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
            pa["qn"].data_ptr(),
            iq_entry["b_idx_q"].data_ptr(), iq_entry["sb_idx_q"].data_ptr(),
            iq_entry["w_proj"].data_ptr(), iq_entry["table"].data_ptr(),
            pos_t.data_ptr(),
            self.attn_mb_ws.data_ptr(),
            h_ptr, pre_ptr, hc["fn_dual"].data_ptr(),
            hc["base"].data_ptr(), hc["scale"].data_ptr(), hc["norm"].data_ptr(),
            y_ptr,
            hc["nxt"].data_ptr(), hc["post"].data_ptr(), hc["comb"].data_ptr(),
            self.idx_q_packed.data_ptr(), self.idx_q_scale.data_ptr(), self.idx_head_w.data_ptr(),
        )
        if self.opcmd.enabled:
            self._opcmd_keep.extend((h_c, pre_keep, y_c, pos_t))
            rc = self.opcmd.lib.opcmd_indexed_q_prologue_mb(
                self.idx_q_prologue_mb_ptr, p22,
                t, with_hc,
                pa["eps"], hc["eps"], hc["rms_eps"], hc["rounds"], iq_entry["hw_scale"],
            )
        else:
            stream = int(torch.npu.current_stream(self.device).npu_stream)
            rc = self.idx_q_prologue_mb_fn(
                p22, t, with_hc,
                pa["eps"], hc["eps"], hc["rms_eps"], hc["rounds"], iq_entry["hw_scale"],
                _PTR(stream),
            )
        if rc != 0:
            raise RuntimeError(f"run_indexed_q_prologue_mb failed at L{layer_id} T={t} with_hc={with_hc} (rc={rc})")
        if not self._idx_q_mb_logged and self.rank == 0:
            self._idx_q_mb_logged = True
            print(
                f"[sgl_npu_mega][tpot41] ACTIVE: Multi-Batch Fused 8-Layer Indexed Q Prologue "
                f"(libattn_normal_mb.so, T={t}, layers={sorted(self.idx_q_layers)})",
                flush=True,
            )
        self._precomputed_index_q[layer_id] = (
            self.idx_q_packed[:t],
            self.idx_q_scale[:t].view(t, 32, 2, 2),
            self.idx_head_w[:t],
        )
        return residual, x, pre_for_ffn, attn_post, attn_comb

    def run_indexed_attn_pa_hybrid(
        self,
        layer_id: int,
        self_layer: Any,
        h: torch.Tensor,
        pre: torch.Tensor | None,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        positions: torch.Tensor,
        forward_batch: Any,
        precomputed_hc: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Stage-0 mHC (libhc) -> SGLang low_ratio_sources -> PA gather -> ag_run_pa_mx8_comm -> scatter."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        e_hc = self._prof_begin("idx_hc")
        pa = self.pa_attn_layers[layer_id]
        sa = self_layer.self_attn
        attn_backend = get_attn_backend()
        swa_pt, swa_loc, cmp_cache = self._get_pa_step_meta(positions, forward_batch, attn_backend)

        iq_entry = self.idx_q_layers.get(layer_id) if getattr(self, "enable_fused_index_q", False) else None
        if iq_entry is not None:
            self._ensure_idx_q_backend_hook(attn_backend)

            hc = self.hc_layers[layer_id]
            if precomputed_hc is not None:
                residual, x, pre_for_ffn, attn_post, attn_comb = precomputed_hc
                merge_mode = 2
                h_c = pre_keep = x_c = post_in_c = comb_in_c = None
                h_ptr = pre_ptr = x_ptr = post_in_ptr = comb_in_ptr = res_ptr = 0
                x_is_fp32 = 0
                y_c = x if x.is_contiguous() else x.contiguous()
                y_ptr = y_c.data_ptr()
            else:
                h_c = h if h.is_contiguous() else h.contiguous()
                pre_keep = None
                if pre is None:
                    pre_ptr = self.onehot_8.data_ptr()
                elif pre.dtype == torch.float32 and pre.is_contiguous() and (pre.data_ptr() & 63) == 0:
                    pre_ptr = pre.data_ptr()
                    pre_keep = pre
                else:
                    hc["pre_in"][:6].copy_(pre.reshape(6, 4))
                    pre_ptr = hc["pre_in"].data_ptr()
                if pending is None:
                    merge_mode = 0
                    x_c = post_in_c = comb_in_c = None
                    x_ptr = post_in_ptr = comb_in_ptr = res_ptr = 0
                    x_is_fp32 = 0
                    residual = h_c
                else:
                    merge_mode = 1
                    x_in, post_in, comb_in = pending
                    x_c = x_in if x_in.is_contiguous() else x_in.contiguous()
                    post_in_c = post_in if (post_in.dtype == torch.float32 and post_in.is_contiguous()) else post_in.float().contiguous()
                    comb_in_c = comb_in if (comb_in.dtype == torch.float32 and comb_in.is_contiguous()) else comb_in.float().contiguous()
                    x_is_fp32 = 1 if x_c.dtype == torch.float32 else 0
                    x_ptr = x_c.data_ptr()
                    post_in_ptr = post_in_c.data_ptr()
                    comb_in_ptr = comb_in_c.data_ptr()
                    residual = hc["res"][:6]
                    res_ptr = hc["res"].data_ptr()
                h_ptr = h_c.data_ptr()
                x = hc["y"][:6]
                y_c = None
                y_ptr = hc["y"].data_ptr()
                pre_for_ffn = hc["nxt"][:6]
                attn_post = hc["post"][:6]
                attn_comb = hc["comb"][:6]

            p27 = (_PTR * 27)(
                pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
                pa["qn"].data_ptr(),
                iq_entry["b_idx_q"].data_ptr(), iq_entry["sb_idx_q"].data_ptr(),
                iq_entry["w_proj"].data_ptr(), iq_entry["table"].data_ptr(),
                self.pa_pos_i64.data_ptr(),
                self.pa_attn_ws.data_ptr(),
                h_ptr, pre_ptr, hc["fn_dual"].data_ptr(),
                x_ptr, post_in_ptr, comb_in_ptr,
                hc["base"].data_ptr(), hc["scale"].data_ptr(), hc["norm"].data_ptr(),
                res_ptr, y_ptr,
                hc["nxt"].data_ptr(), hc["post"].data_ptr(), hc["comb"].data_ptr(),
                self.hc_tmp.data_ptr(),
                self.idx_q_packed.data_ptr(), self.idx_q_scale.data_ptr(), self.idx_head_w.data_ptr(),
            )
            if self.opcmd.enabled:
                self._opcmd_keep.extend((h_c, pre_keep, x_c, post_in_c, comb_in_c, y_c))
                rc = self.opcmd.lib.opcmd_indexed_q_prologue(
                    self.idx_q_prologue_ptr, p27,
                    6, merge_mode, x_is_fp32,
                    pa["eps"], hc["eps"], hc["rms_eps"], hc["rounds"], iq_entry["hw_scale"],
                )
            else:
                stream = int(torch.npu.current_stream(self.device).npu_stream)
                rc = self.idx_q_prologue_fn(
                    p27, 6, merge_mode, x_is_fp32,
                    pa["eps"], hc["eps"], hc["rms_eps"], hc["rounds"], iq_entry["hw_scale"],
                    _PTR(stream),
                )
            if rc != 0:
                raise RuntimeError(f"ag_run_indexed_q_prologue_mx8 failed at L{layer_id} (rc={rc})")
            if not self._idx_q_logged and self.rank == 0:
                self._idx_q_logged = True
                print(
                    f"[sgl_npu_mega][tpot41] ACTIVE: Fused 8-Layer Indexed Q Prologue (libattn_normal.so, layers={sorted(self.idx_q_layers)})",
                    flush=True,
                )
            if (
                os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                and not getattr(self, "_s5f_par_idxq_done", False)
                and not torch.npu.is_current_stream_capturing()
                and hasattr(attn_backend, "_tpot41_orig_dsv41_index_q")
            ):
                self._s5f_par_idxq_done = True
                ref_ql, _ = sa.wq_a(x) if not getattr(sa, "fuse_wqa_wkv", False) else (sa.wqkv_a(x)[0][..., : sa.q_lora_rank], None)
                ref_ql = sa.q_norm(ref_ql)
                ref_qp, ref_qs, ref_hw = attn_backend._tpot41_orig_dsv41_index_q(sa, x, ref_ql, positions)
                qp_match = float((self.idx_q_packed[:6] == ref_qp).float().mean().item())
                qs_match = float((self.idx_q_scale[:6].view(6, 32, 2, 2) == ref_qs).float().mean().item())
                hw_err = float((self.idx_head_w[:6] - ref_hw).abs().max().item())
                if self.rank == 0:
                    print(
                        f"[sgl_npu_mega][s5f_parity] FUSED_INDEX_Q L{layer_id}: qp_exact={qp_match:.4f} qs_exact={qs_match:.4f} hw_max_err={hw_err:.6f}",
                        flush=True,
                    )
            self._prof_end("idx_hc", e_hc)

            e_src = self._prof_begin("idx_sources")
            self._precomputed_index_q[layer_id] = (
                self.idx_q_packed[:6],
                self.idx_q_scale[:6].view(6, 32, 2, 2),
                self.idx_head_w[:6],
            )
            attn_backend.forward_low_ratio_sources(
                layer=sa,
                x=x,
                q_lora=self._dummy_qlora_6[:6],
                positions=positions,
                forward_batch=forward_batch,
            )
            self._precomputed_index_q.pop(layer_id, None)
            self._prof_end("idx_sources", e_src)
        else:
            if precomputed_hc is not None:
                residual, x, pre_for_ffn, attn_post, attn_comb = precomputed_hc
            else:
                residual, x, pre_for_ffn, attn_post, attn_comb = self.run_attn_hc_cube(
                    layer_id, h, pre, pending=pending
                )
            self._prof_end("idx_hc", e_hc)

            e_src = self._prof_begin("idx_sources")
            if getattr(sa, "fuse_wqa_wkv", False):
                qkv_a, _ = sa.wqkv_a(x)
                q_lora = qkv_a[..., : sa.q_lora_rank]
            else:
                q_lora, _ = sa.wq_a(x)
            q_lora = sa.q_norm(q_lora)
            attn_backend.forward_low_ratio_sources(
                layer=sa,
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
            )
            self._prof_end("idx_sources", e_src)

        e_pa = self._prof_begin("idx_pa_attn")
        stream = int(torch.npu.current_stream(self.device).npu_stream)
        fm = attn_backend.forward_metadata
        pool = attn_backend.token_to_kv_pool
        ori_kv = pool.get_swa_buffer(layer_id).view(torch.uint8)

        c_ratio = pa["compress_ratio"]
        cmp_kv = cmp_pt = topk = topk_len = None
        use_inline_cmp = self.enable_inline_pa_cmp and c_ratio > 0
        if c_ratio > 0:
            cmp_kv = pool.get_compress_buffer(layer_id, False).view(torch.uint8)
            cmp_pt, topk_len = self._get_cmp_meta(fm, c_ratio, cmp_cache)
            topk = (
                attn_backend._dsv41_topk_for_layer(fm, layer_id, c_ratio)
                if hasattr(attn_backend, "_dsv41_topk_for_layer")
                else getattr(fm, f"c{c_ratio}_topk_indices")
            )
            if topk.dtype != torch.int32 or not topk.is_contiguous():
                topk = topk.to(torch.int32).contiguous()
            if not use_inline_cmp:
                rc = self._call_gather_cmp(cmp_kv, cmp_pt, topk, topk_len, 6)
                if rc != 0:
                    raise RuntimeError(f"Indexed hybrid run_pa_gather_cmp_kv failed at L{layer_id} (rc={rc})")

        ncp = 512 if c_ratio > 0 else 0
        cp_stride = 512 * 512 if c_ratio > 0 else 0
        out_f32 = pa["out_f32"]
        rank, win_arr = self.reducer.windows()
        x_c = x.contiguous()
        if use_inline_cmp:
            do_verify_cmp = (
                os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                and not self._inline_pa_cmp_verified
                and not torch.npu.is_current_stream_capturing()
            )
            ori_bak = valid_slots = None
            if do_verify_cmp:
                self._inline_pa_cmp_verified = True
                ori_2d = ori_kv.view(-1, 544)
                loc6 = swa_loc[:6].long()
                valid_slots = torch.unique(loc6[(loc6 >= 0) & (loc6 < ori_2d.shape[0])])
                if valid_slots.numel() > 0:
                    ori_bak = ori_2d[valid_slots].clone()
            max_pages_flags = (int(swa_pt.shape[1]) & 0x7FFFFFFF) | (
                (1 if swa_loc.dtype == torch.int64 else 0) << 31
            )
            max_slots = int(ori_kv.shape[0] * ori_kv.shape[1])
            cmp_ps = int(cmp_kv.shape[1])
            cmp_mp = int(cmp_pt.shape[1])
            cmp_page_max = ((cmp_ps & 0xFFFF) << 16) | (cmp_mp & 0xFFFF)
            p29 = (_PTR * 29)(
                x_c.data_ptr(),
                pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
                pa["qn"].data_ptr(), pa["kn"].data_ptr(),
                pa["b_q"].data_ptr(), pa["sb_q"].data_ptr(),
                pa["b_a"].data_ptr(), pa["sb_a"].data_ptr(),
                pa["b_b"].data_ptr(), pa["sb_b"].data_ptr(),
                self.pa_ring.data_ptr(), self.pa_cp.data_ptr(),
                pa["table"].data_ptr(), pa["sink"].data_ptr(),
                out_f32.data_ptr(), self.pa_attn_ws.data_ptr(),
                self.pa_pos_i64.data_ptr(),
                self.pa_win_mask.data_ptr(),
                self.pa_cmp_mask.data_ptr(),
                ori_kv.data_ptr(), swa_pt.data_ptr(),
                self.pa_lut_fp8.data_ptr(), swa_loc.data_ptr(),
                cmp_kv.data_ptr(), cmp_pt.data_ptr(),
                topk.data_ptr(), topk_len.data_ptr() if topk_len is not None else 0,
                self.pa_lut_fp4.data_ptr(),
            )
            if self.opcmd.enabled:
                self._opcmd_keep.extend((x_c, swa_pt, swa_loc, cmp_pt, topk))
                if topk_len is not None:
                    self._opcmd_keep.append(topk_len)
                rc = self.opcmd.lib.opcmd_attn_pa_ori_cmp_comm(
                    self.attn_pa_ori_cmp_comm_ptr, p29, max_pages_flags, max_slots, cmp_page_max,
                    0, ncp, cp_stride, 6, pa["eps"], 9, rank, win_arr,
                )
            else:
                rc = self.attn_pa_ori_cmp_comm_fn(
                    p29, max_pages_flags, max_slots, cmp_page_max,
                    0, ncp, cp_stride, 6, pa["eps"], 9, rank, win_arr, stream,
                )
            if rc != 0:
                raise RuntimeError(f"ag_run_pa_ori_cmp_mx8_comm failed at L{layer_id} (rc={rc})")
            if not self._inline_pa_cmp_logged and self.rank == 0:
                self._inline_pa_cmp_logged = True
                print(
                    "[sgl_npu_mega][tpot41] ACTIVE: Stage 6E-2b Inline PA Cmp-KV Gather "
                    "(eliminates 8 pa_gather_cmp_kv launches/step)",
                    flush=True,
                )
            if do_verify_cmp:
                out_inl = out_f32.clone()
                cp_inl = self.pa_cp.clone()
                cm_inl = self.pa_cmp_mask.clone()
                if ori_bak is not None and valid_slots is not None:
                    ori_kv.view(-1, 544)[valid_slots] = ori_bak
                rc_gc = self._call_gather_cmp(cmp_kv, cmp_pt, topk, topk_len, 6)
                p24 = (_PTR * 24)(*[p29[i] for i in range(24)])
                if self.opcmd.enabled:
                    rc_a = self.opcmd.lib.opcmd_attn_pa_ori_comm(
                        self.attn_pa_ori_comm_ptr, p24, max_pages_flags, max_slots,
                        0, ncp, cp_stride, 6, pa["eps"], 9, rank, win_arr,
                    )
                else:
                    rc_a = self.attn_pa_ori_comm_fn(
                        p24, max_pages_flags, max_slots,
                        0, ncp, cp_stride, 6, pa["eps"], 9, rank, win_arr, stream,
                    )
                if self.rank == 0:
                    o_err = float((out_inl - out_f32).abs().max().item())
                    cp_err = float((cp_inl.float() - self.pa_cp.float()).abs().max().item())
                    cm_err = float((cm_inl - self.pa_cmp_mask).abs().max().item())
                    print(
                        f"[sgl_npu_mega][s6_parity] INLINE_PA_CMP_X L{layer_id} (rc={rc_gc}/{rc_a}): "
                        f"out_err={o_err:.6f} cp_err={cp_err:.6f} cmp_mask_err={cm_err:.6f}",
                        flush=True,
                    )
            self._prof_end("idx_pa_attn", e_pa)
            return residual, out_f32.view(6, D), pre_for_ffn, attn_post, attn_comb
        if self.enable_inline_pa_ori:
            do_verify = (
                os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                and not self._inline_pa_ori_verified_from_x
                and not torch.npu.is_current_stream_capturing()
            )
            ori_bak = valid_slots = None
            if do_verify:
                self._inline_pa_ori_verified_from_x = True
                ori_2d = ori_kv.view(-1, 544)
                loc6 = swa_loc[:6].long()
                valid_slots = torch.unique(loc6[(loc6 >= 0) & (loc6 < ori_2d.shape[0])])
                if valid_slots.numel() > 0:
                    ori_bak = ori_2d[valid_slots].clone()
            max_pages_flags = (int(swa_pt.shape[1]) & 0x7FFFFFFF) | (
                (1 if swa_loc.dtype == torch.int64 else 0) << 31
            )
            max_slots = int(ori_kv.shape[0] * ori_kv.shape[1])
            p24 = (_PTR * 24)(
                x_c.data_ptr(),
                pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
                pa["qn"].data_ptr(), pa["kn"].data_ptr(),
                pa["b_q"].data_ptr(), pa["sb_q"].data_ptr(),
                pa["b_a"].data_ptr(), pa["sb_a"].data_ptr(),
                pa["b_b"].data_ptr(), pa["sb_b"].data_ptr(),
                self.pa_ring.data_ptr(), self.pa_cp.data_ptr(),
                pa["table"].data_ptr(), pa["sink"].data_ptr(),
                out_f32.data_ptr(), self.pa_attn_ws.data_ptr(),
                self.pa_pos_i64.data_ptr(),
                self.pa_win_mask.data_ptr(),
                self.pa_cmp_mask.data_ptr(),
                ori_kv.data_ptr(), swa_pt.data_ptr(),
                self.pa_lut_fp8.data_ptr(), swa_loc.data_ptr(),
            )
            if self.opcmd.enabled:
                self._opcmd_keep.extend((x_c, swa_pt, swa_loc))
                rc = self.opcmd.lib.opcmd_attn_pa_ori_comm(
                    self.attn_pa_ori_comm_ptr, p24, max_pages_flags, max_slots,
                    0, ncp, cp_stride, 6, pa["eps"], 9, rank, win_arr,
                )
            else:
                rc = self.attn_pa_ori_comm_fn(
                    p24, max_pages_flags, max_slots,
                    0, ncp, cp_stride, 6, pa["eps"], 9, rank, win_arr, stream,
                )
            if rc != 0:
                raise RuntimeError(f"ag_run_pa_ori_mx8_comm failed at L{layer_id} (rc={rc})")
            if do_verify:
                out_inl = out_f32.clone()
                ring_inl = self.pa_ring.clone()
                mask_inl = self.pa_win_mask.clone()
                ori_inl = ori_kv.view(-1, 544)[valid_slots].clone() if valid_slots is not None and valid_slots.numel() > 0 else None
                if ori_bak is not None and valid_slots is not None:
                    ori_kv.view(-1, 544)[valid_slots] = ori_bak
                rc_g = self._call_gather_ori(ori_kv, swa_pt)
                p20 = (_PTR * 20)(*[p24[i] for i in range(20)])
                if self.opcmd.enabled:
                    rc_a = self.opcmd.lib.opcmd_attn_pa_comm(
                        self.attn_pa_comm_ptr, p20, 0, ncp, cp_stride, 6, pa["eps"], 9, rank, win_arr
                    )
                else:
                    rc_a = self.attn_pa_comm_fn(
                        *[p24[i] for i in range(20)],
                        0, ncp, cp_stride, 6, pa["eps"], 9, rank, win_arr, stream,
                    )
                rc_s = self._call_scatter_ori(swa_loc, ori_kv, 6)
                if self.rank == 0:
                    out_err = float((out_inl - out_f32).abs().max().item())
                    ring_err = float((ring_inl.float() - self.pa_ring.float()).abs().max().item())
                    mask_err = float((mask_inl - self.pa_win_mask).abs().max().item())
                    scat_diff = int((ori_inl != ori_kv.view(-1, 544)[valid_slots]).sum().item()) if ori_inl is not None else 0
                    print(
                        f"[sgl_npu_mega][s6_parity] INLINE_PA_ORI_X L{layer_id} (rc={rc_g}/{rc_a}/{rc_s}): "
                        f"out_err={out_err:.6f} ring_err={ring_err:.6f} mask_err={mask_err:.6f} scatter_byte_diff={scat_diff}",
                        flush=True,
                    )
            self._prof_end("idx_pa_attn", e_pa)
            return residual, out_f32.view(6, D), pre_for_ffn, attn_post, attn_comb

        rc = self._call_gather_ori(ori_kv, swa_pt)
        if rc != 0:
            raise RuntimeError(f"Indexed hybrid run_pa_gather_ori_kv failed at L{layer_id} (rc={rc})")

        if self.opcmd.enabled:
            self._opcmd_keep.append(x_c)
            p20 = (_PTR * 20)(
                x_c.data_ptr(),
                pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
                pa["qn"].data_ptr(), pa["kn"].data_ptr(),
                pa["b_q"].data_ptr(), pa["sb_q"].data_ptr(),
                pa["b_a"].data_ptr(), pa["sb_a"].data_ptr(),
                pa["b_b"].data_ptr(), pa["sb_b"].data_ptr(),
                self.pa_ring.data_ptr(), self.pa_cp.data_ptr(),
                pa["table"].data_ptr(), pa["sink"].data_ptr(),
                out_f32.data_ptr(), self.pa_attn_ws.data_ptr(),
                self.pa_pos_i64.data_ptr(),
                self.pa_win_mask.data_ptr(),
                self.pa_cmp_mask.data_ptr(),
            )
            rc = self.opcmd.lib.opcmd_attn_pa_comm(
                self.attn_pa_comm_ptr, p20, 0, ncp, cp_stride, 6, pa["eps"], 9, rank, win_arr
            )
        else:
            rc = self.attn_pa_comm_fn(
                x_c.data_ptr(),
                pa["b_in"].data_ptr(), pa["sb_in"].data_ptr(),
                pa["qn"].data_ptr(), pa["kn"].data_ptr(),
                pa["b_q"].data_ptr(), pa["sb_q"].data_ptr(),
                pa["b_a"].data_ptr(), pa["sb_a"].data_ptr(),
                pa["b_b"].data_ptr(), pa["sb_b"].data_ptr(),
                self.pa_ring.data_ptr(), self.pa_cp.data_ptr(),
                pa["table"].data_ptr(), pa["sink"].data_ptr(),
                out_f32.data_ptr(), self.pa_attn_ws.data_ptr(),
                self.pa_pos_i64.data_ptr(),
                self.pa_win_mask.data_ptr(),
                self.pa_cmp_mask.data_ptr(),
                0, ncp, cp_stride, 6, pa["eps"], 9,
                rank, win_arr, stream,
            )
        if rc != 0:
            raise RuntimeError(f"ag_run_pa_mx8_comm failed at L{layer_id} (rc={rc})")

        rc = self._call_scatter_ori(swa_loc, ori_kv, 6)
        if rc != 0:
            raise RuntimeError(f"Indexed hybrid run_pa_scatter_ori_kv failed at L{layer_id} (rc={rc})")
        self._prof_end("idx_pa_attn", e_pa)

        return residual, out_f32.view(6, D), pre_for_ffn, attn_post, attn_comb

    def run_attn_hc_cube(
        self,
        layer_id: int,
        h: torch.Tensor,
        pre: torch.Tensor | None,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Stage-0 mHC + Sinkhorn + collapse + RMSNorm via ``libhc.so`` (1 <= T <= 8)."""
        hc = self.hc_layers[layer_id]
        t = int(h.shape[0])
        h_c = h if h.is_contiguous() else h.contiguous()
        pre_keep = None
        if pre is None:
            pre_ptr = self.onehot_8.data_ptr()
        elif pre.dtype == torch.float32 and pre.is_contiguous() and (pre.data_ptr() & 63) == 0:
            pre_ptr = pre.data_ptr()
            pre_keep = pre
        else:
            hc["pre_in"][:t].copy_(pre.reshape(t, 4))
            pre_ptr = hc["pre_in"].data_ptr()
        stream = int(torch.npu.current_stream(self.device).npu_stream)
        if pending is None:
            merge = 0
            x_c = post_in_c = comb_in_c = None
            x_ptr = post_in_ptr = comb_in_ptr = res_ptr = 0
            x_is_fp32 = 0
            res_out = h_c
        else:
            merge = 1
            x_in, post_in, comb_in = pending
            x_c = x_in if x_in.is_contiguous() else x_in.contiguous()
            post_in_c = post_in if (post_in.dtype == torch.float32 and post_in.is_contiguous()) else post_in.float().contiguous()
            comb_in_c = comb_in if (comb_in.dtype == torch.float32 and comb_in.is_contiguous()) else comb_in.float().contiguous()
            x_is_fp32 = 1 if x_c.dtype == torch.float32 else 0
            x_ptr = x_c.data_ptr()
            post_in_ptr = post_in_c.data_ptr()
            comb_in_ptr = comb_in_c.data_ptr()
            res_out = hc["res"][:t]
            res_ptr = hc["res"].data_ptr()

        if self.opcmd.enabled:
            self._opcmd_keep.extend((h_c, pre_keep, x_c, post_in_c, comb_in_c))
            a16 = (_PTR * 16)(
                h_c.data_ptr(), pre_ptr, hc["fn_dual"].data_ptr(),
                x_ptr, post_in_ptr, comb_in_ptr, res_ptr, self.hc_tmp.data_ptr(),
                hc["base"].data_ptr(), hc["scale"].data_ptr(), hc["norm"].data_ptr(),
                hc["y"].data_ptr(), hc["nxt"].data_ptr(), hc["post"].data_ptr(),
                hc["comb"].data_ptr(), 0,
            )
            rc = self.opcmd.lib.opcmd_hc_cube(
                self.hc_cube_fn_ptr, a16,
                t, merge, 1, x_is_fp32, 0,
                hc["eps"], hc["rms_eps"], hc["rounds"],
            )
        else:
            rc = self.hc_cube_fn(
                h_c.data_ptr(),
                pre_ptr,
                hc["fn_dual"].data_ptr(),
                x_ptr,
                post_in_ptr,
                comb_in_ptr,
                res_ptr,
                self.hc_tmp.data_ptr(),
                hc["base"].data_ptr(),
                hc["scale"].data_ptr(),
                hc["norm"].data_ptr(),
                hc["y"].data_ptr(),
                hc["nxt"].data_ptr(),
                hc["post"].data_ptr(),
                hc["comb"].data_ptr(),
                0,  # tap
                t,
                merge,
                1,  # ffn_slots
                x_is_fp32,
                0,  # has_tap
                hc["eps"],
                hc["rms_eps"],
                hc["rounds"],
                stream,
            )
        if rc != 0:
            raise RuntimeError(f"libhc.so run_ag_hc_boundary_cube failed at L{layer_id} (rc={rc})")
        return (
            res_out,
            hc["y"][:t],
            hc["nxt"][:t],
            hc["post"][:t],
            hc["comb"][:t],
        )

    def run_attn_hc_cube_engram(
        self,
        layer_id: int,
        h: torch.Tensor,
        pre: torch.Tensor | None,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        kv: torch.Tensor,
        qk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused (optional prev-FFN HcPending) + Engram Gate + Attn HC boundary (`libhc.so:run_ag_hc_boundary_cube_engram`)."""
        hc = self.hc_layers[layer_id]
        t = int(h.shape[0])
        h_c = h if h.is_contiguous() else h.contiguous()
        pre_keep = None
        if pre is None:
            pre_ptr = self.onehot_8.data_ptr()
        elif pre.dtype == torch.float32 and pre.is_contiguous() and (pre.data_ptr() & 63) == 0:
            pre_ptr = pre.data_ptr()
            pre_keep = pre
        else:
            hc["pre_in"][:t].copy_(pre.reshape(t, 4))
            pre_ptr = hc["pre_in"].data_ptr()
        if pending is not None:
            x_in, post_in, comb_in = pending
            x_c = x_in if x_in.is_contiguous() else x_in.contiguous()
            post_in_c = post_in if (post_in.dtype == torch.float32 and post_in.is_contiguous()) else post_in.float().contiguous()
            comb_in_c = comb_in if (comb_in.dtype == torch.float32 and comb_in.is_contiguous()) else comb_in.float().contiguous()
            x_is_fp32 = 1 if x_c.dtype == torch.float32 else 0
            x_ptr, post_ptr, comb_ptr = x_c.data_ptr(), post_in_c.data_ptr(), comb_in_c.data_ptr()
            res_buf = hc["res"]
        else:
            x_c = post_in_c = comb_in_c = None
            x_is_fp32 = 0
            x_ptr = post_ptr = comb_ptr = 0
            res_buf = self.hc_mb_res
        kv_c = kv if kv.is_contiguous() else kv.contiguous()
        qk_c = qk if qk.is_contiguous() else qk.contiguous()

        if self.opcmd.enabled and self.opcmd.has_engram_fused:
            self._opcmd_keep.extend((h_c, pre_keep, x_c, post_in_c, comb_in_c, kv_c, qk_c))
            a17 = (_PTR * 17)(
                h_c.data_ptr(), pre_ptr, hc["fn_dual"].data_ptr(),
                x_ptr, post_ptr, comb_ptr,
                res_buf.data_ptr(), self.hc_tmp.data_ptr(),
                hc["base"].data_ptr(), hc["scale"].data_ptr(), hc["norm"].data_ptr(),
                hc["y"].data_ptr(), hc["nxt"].data_ptr(), hc["post"].data_ptr(),
                hc["comb"].data_ptr(), kv_c.data_ptr(), qk_c.data_ptr(),
            )
            rc = self.opcmd.lib.opcmd_hc_cube_engram(
                self.hc_engram_fn_ptr, a17, t, 1, x_is_fp32, hc["eps"], hc["rms_eps"], hc["rounds"]
            )
        else:
            stream = int(torch.npu.current_stream(self.device).npu_stream)
            rc = self.hc_engram_fn(
                h_c.data_ptr(), pre_ptr, hc["fn_dual"].data_ptr(),
                x_ptr, post_ptr, comb_ptr,
                res_buf.data_ptr(), self.hc_tmp.data_ptr(),
                hc["base"].data_ptr(), hc["scale"].data_ptr(), hc["norm"].data_ptr(),
                hc["y"].data_ptr(), hc["nxt"].data_ptr(), hc["post"].data_ptr(),
                hc["comb"].data_ptr(), kv_c.data_ptr(), qk_c.data_ptr(),
                t, 1, x_is_fp32, hc["eps"], hc["rms_eps"], hc["rounds"], stream,
            )
        if rc != 0:
            raise RuntimeError(f"libhc.so run_ag_hc_boundary_cube_engram failed at L{layer_id} T={t} (rc={rc})")
        return res_buf[:t], hc["y"][:t], hc["nxt"][:t], hc["post"][:t], hc["comb"][:t]

    def _init_fused_engram(self, model: Any, reader: _SafetensorSliceReader) -> bool:
        """Pack TP8-sharded L1+L14 Engram WKV (3200x6144 NZ, +39 MB) for `libinput.so:ag_input_engram_sgl_mte`."""
        if os.environ.get("MK_TPOT41_FUSED_ENGRAM", "1") != "1":
            return False
        if self.hc_engram_fn is None:
            return False
        if self.opcmd.enabled and not self.opcmd.has_engram_fused:
            return False
        input_so = self.build_dir / "libinput.so"
        if not input_so.is_file():
            return False
        base_model = model.model
        if getattr(base_model, "engram_hasher", None) is None or getattr(base_model, "engram_gate_basis", None) is not None:
            return False
        elayers = [(i, lyr.engram) for i, lyr in enumerate(base_model.layers) if getattr(lyr, "engram", None) is not None]
        if len(elayers) != 2:
            return False
        for _, eng in elayers:
            emb = eng.embed
            if (
                emb.mxfp4
                or emb.host_table is not None
                or emb.peer is not None
                or emb.dim != 256
                or emb.weight.dtype != torch.float8_e4m3fn
                or not emb.weight.is_contiguous()
                or not emb.scale.is_contiguous()
                or (emb.scale.data_ptr() & 31) != 0
            ):
                return False

        input_lib = ct.CDLL(str(input_so.resolve(strict=True)))
        if not hasattr(input_lib, "ag_input_engram_sgl_mte"):
            return False
        u32 = ct.c_uint32
        input_lib.ag_input_ws_bytes.argtypes = []
        input_lib.ag_input_ws_bytes.restype = u32
        engram_fn = input_lib.ag_input_engram_sgl_mte
        engram_fn.argtypes = [_PTR] * 11 + [u32, u32, ct.POINTER(_PTR), _PTR]
        engram_fn.restype = ct.c_int

        def _pack_wkv_3200x6144_nz(codes: torch.Tensor, s: torch.Tensor, block: int) -> torch.Tensor:
            rows_n, k_n = codes.shape
            if block == 32:
                scales_32 = s.unsqueeze(1).expand(rows_n // 32, 32, k_n // 32).reshape(rows_n, k_n // 32)
            elif block == 128:
                scales_32 = s.unsqueeze(1).unsqueeze(3).expand(rows_n // 128, 128, k_n // 128, 4).reshape(rows_n, k_n // 32)
            else:
                raise ValueError(f"unsupported WKV block size {block}")

            def _pack_q(c_sl: torch.Tensor, s_sl: torch.Tensor, w_tn: int) -> torch.Tensor:
                w_nt = c_sl.shape[0] // w_tn
                w_n16 = w_tn // 16
                bt = c_sl.reshape(w_nt, w_n16, 16, 24, 8, 32).permute(0, 3, 4, 1, 2, 5).contiguous().view(w_nt, 4, 6 * w_tn * 256)
                st = (
                    s_sl.reshape(w_nt, w_n16, 16, 24, 4, 2)
                    .permute(0, 3, 1, 4, 2, 5)
                    .contiguous()
                    .view(w_nt, 4, 6 * ((w_tn * 256) // 32))
                )
                wb_off = 4096 if w_tn == 80 else 3072
                st_pad = torch.nn.functional.pad(st, (0, wb_off - st.shape[-1]), value=127) if wb_off > st.shape[-1] else st
                return torch.cat([st_pad, bt], dim=-1).permute(1, 0, 2).contiguous()

            w0 = _pack_q(codes[0:1024], scales_32[0:1024], 64).view(-1)
            w1 = _pack_q(codes[1024:2048], scales_32[1024:2048], 64).view(-1)
            w2_80 = _pack_q(codes[2048:2688], scales_32[2048:2688], 80).view(4, -1)
            w2_64 = _pack_q(codes[2688:3200], scales_32[2688:3200], 64).view(4, -1)
            w2 = torch.cat([w2_80, w2_64], dim=1).contiguous().view(-1)
            return torch.cat([w0, w1, w2], dim=0).contiguous()

        dev = self.device
        b_banks: list[torch.Tensor] = []
        bounds_bufs: list[torch.Tensor] = []
        qk_bufs: list[torch.Tensor] = []
        tables: list[tuple[torch.Tensor, torch.Tensor]] = []
        layer_map: dict[int, int] = {}

        for eidx, (lid, eng) in enumerate(elayers):
            layer_map[lid] = eidx
            raw_w, _ = reader.get(f"layers.{lid}.engram.wkv.weight")
            raw_s, _ = reader.get(f"layers.{lid}.engram.wkv.scale")
            n_tot, k_tot = int(raw_w.shape[0]), int(raw_w.shape[1])
            block = k_tot // int(raw_s.shape[1])
            n_loc = n_tot // WORLD
            if n_loc != 3200 or k_tot != 6144:
                return False
            r0 = self.rank * n_loc
            codes = raw_w[r0 : r0 + n_loc].view(torch.uint8).contiguous()
            sc = raw_s[r0 // block : (r0 + n_loc) // block].view(torch.uint8).contiguous()
            b_banks.append(_pack_wkv_3200x6144_nz(codes, sc, block).to(dev).contiguous())
            del codes, sc

            # Gather exact per-rank [row_start, row_end) across TP8
            local_pair = torch.tensor([int(eng.embed.row_start), int(eng.embed.row_start + eng.embed.rows)], dtype=torch.int32, device=dev)
            all_pairs = [torch.empty_like(local_pair) for _ in range(WORLD)]
            dist.all_gather(all_pairs, local_pair, group=self.reducer.device_group)
            b_host = [int(p[0].item()) for p in all_pairs] + [int(all_pairs[-1][1].item())]
            b_dev = _alloc_aligned((16,), torch.int32, dev, 64)
            b_dev.zero_()
            b_dev[: WORLD + 1].copy_(torch.tensor(b_host, dtype=torch.int32, device=dev))
            bounds_bufs.append(b_dev)

            qk = _alloc_aligned((4, D), torch.float32, dev, 64)
            qk.copy_((eng.q_weight.data.float() * eng.k_weight.data.float()).contiguous())
            qk_bufs.append(qk)
            tables.append((eng.embed.weight.data.view(torch.uint8), eng.embed.scale.data.view(torch.uint8)))

        ws_bytes = int(input_lib.ag_input_ws_bytes())
        ws = _alloc_aligned((max(ws_bytes, 4 * 1024 * 1024),), torch.uint8, dev, 512)
        ws.zero_()
        kv_out = _alloc_aligned((2, 64, 25600), torch.bfloat16, dev, 64)
        hashes_buf = _alloc_aligned((64, 2, 24), torch.int64, dev, 64)
        hashes_buf.zero_()

        # Optional fused 4-gram hash inside ag_input_engram_sgl_hash_mte (eliminates 45 PyTorch EngramHasher ops + 29.5us Cummax!)
        hash_fn = getattr(input_lib, "ag_input_engram_sgl_hash_mte", None)
        hash_fn_ptr = None
        hash_cfg = None
        if (
            os.environ.get("MK_TPOT41_FUSED_ENGRAM_HASH", "1") == "1"
            and hash_fn is not None
            and (not self.opcmd.enabled or self.opcmd.has_engram_hash)
        ):
            hasher = base_model.engram_hasher
            if (
                int(getattr(hasher, "max_ngram_size", 0)) == 4
                and hasher.token_map.dtype == torch.int64
                and hasher.multipliers.dtype == torch.int64
                and hasher.primes.dtype == torch.int64
                and hasher.offsets.dtype == torch.int64
                and tuple(hasher.multipliers.shape) == (2, 4)
                and tuple(hasher.primes.shape) == (2, 3, 8)
                and tuple(hasher.offsets.shape) == (2, 24)
            ):
                from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE

                hash_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u32, ct.c_int64, ct.c_int64, ct.c_int64, u32, u32, ct.POINTER(_PTR), _PTR
                ]
                hash_fn.restype = ct.c_int
                hash_fn_ptr = ct.cast(hash_fn, _PTR).value
                tmap = hasher.token_map.contiguous()
                mult_c = _alloc_aligned((2, 4), torch.int64, dev, 64)
                mult_c.copy_(hasher.multipliers)
                pr_c = _alloc_aligned((2, 24), torch.int64, dev, 64)
                pr_c.copy_(hasher.primes.reshape(2, 24))
                off_c = _alloc_aligned((2, 24), torch.int64, dev, 64)
                off_c.copy_(hasher.offsets.reshape(2, 24))
                img_id = -1 if hasher.image_token_id is None else int(hasher.image_token_id)
                hash_cfg = dict(
                    fn=hash_fn,
                    fn_ptr=hash_fn_ptr,
                    tmap=tmap,
                    mult=mult_c,
                    primes=pr_c,
                    offsets=off_c,
                    pad_id=int(hasher.pad_id),
                    image_token_id=img_id,
                    mm_pad_shift=int(MM_PAD_SHIFT_VALUE),
                    vocab_size=int(tmap.numel()),
                    pos_i64=_alloc_aligned((64,), torch.int64, dev, 64),
                )

        self.engram_fused = dict(
            lib=input_lib,
            fn=engram_fn,
            fn_ptr=ct.cast(engram_fn, _PTR).value,
            hash_cfg=hash_cfg,
            b0=b_banks[0],
            b1=b_banks[1],
            bounds0=bounds_bufs[0],
            bounds1=bounds_bufs[1],
            t0=tables[0][0],
            s0=tables[0][1],
            t1=tables[1][0],
            s1=tables[1][1],
            qk=qk_bufs,
            ws=ws,
            kv=kv_out,
            hashes_buf=hashes_buf,
            layer_map=layer_map,
            logged=False,
        )
        # Allow prev layers (L0, L13) to defer HcPending into fused Engram HC boundary on T=6 decode
        for lid in layer_map:
            if lid > 0:
                self.materialize_after.discard(lid - 1)
        if self.rank == 0:
            print(
                f"[sgl_npu_mega][tpot41] Fused Engram ready for layers {sorted(layer_map)} "
                f"(libinput.so{' + fused 4-gram hash' if hash_cfg is not None else ''} + libhc.so merge=2, +44 MB)",
                flush=True,
            )
        return True

    def _init_fused_tap(self, model: Any) -> bool:
        """Fuse L36/L37/L38 HcPending + L37/L38/L39 DSpark aux hidden tap into `attn_normal.asc` `tap_gm` (-88 us/step)."""
        if os.environ.get("MK_TPOT41_FUSED_TAP", "1") != "1":
            return False
        base_model = model.model
        taps = list(getattr(base_model, "dspark_layers_to_capture", (37, 38, 39)) or ())
        if len(taps) != 3:
            return False
        for lid in taps:
            if lid <= 0 or lid not in self.pa_attn_layers or lid in self.index_source_ids:
                return False
        self.fused_tap_layers = set(taps)
        for lid in taps:
            self.materialize_after.discard(lid - 1)
        if self.rank == 0:
            print(
                f"[sgl_npu_mega][tpot41] Fused DSpark Aux Tap ready for layers {sorted(self.fused_tap_layers)} (attn_normal tap_gm)",
                flush=True,
            )
        return True

    def _init_mte_embed(self, model: Any) -> bool:
        """Replace Target `embed_tokens` HCCL AllReduce with `libcomm.so:ag_comm_sharded_embed_bf16` (-27 us/step)."""
        if os.environ.get("MK_TPOT41_MTE_EMBED", "1") != "1":
            return False
        if self.opcmd.enabled and not self.opcmd.has_comm_embed:
            return False
        comm_so = self.build_dir / "libcomm.so"
        embed = getattr(model.model, "embed_tokens", None)
        if not comm_so.is_file() or embed is None:
            return False
        w = getattr(embed, "weight", None)
        if (
            w is None
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or (w.data_ptr() & 31) != 0
            or int(w.shape[1]) != D
            or int(getattr(embed, "tp_size", 0)) != WORLD
        ):
            return False
        rows_per_rank = int(w.shape[0])
        shard = getattr(embed, "shard_indices", None)
        v_start = int(getattr(shard, "org_vocab_start_index", getattr(embed, "vocab_start_index", -1)))
        if v_start != self.rank * rows_per_rank:
            return False
        if int(getattr(embed, "num_embeddings", 0)) > rows_per_rank * WORLD:
            return False

        comm_lib = ct.CDLL(str(comm_so.resolve(strict=True)))
        fn = getattr(comm_lib, "ag_comm_sharded_embed_bf16", None)
        if fn is None:
            return False
        u32 = ct.c_uint32
        fn.argtypes = [_PTR, _PTR, _PTR, u32, u32, u32, u32, ct.POINTER(_PTR), _PTR]
        fn.restype = ct.c_int
        fn_ptr = ct.cast(fn, _PTR).value

        fn_mte64 = None
        fn_mte64_ptr = 0
        if (
            os.environ.get("MK_TPOT41_MTE64_EMBED", "1") == "1"
            and getattr(self.reducer, "has_mb64", False)
            and (not self.opcmd.enabled or self.opcmd.has_comm_embed_mte64)
        ):
            fn_mte64 = getattr(comm_lib, "ag_comm_sharded_embed_mte64", None)
            if fn_mte64 is not None:
                fn_mte64.argtypes = [_PTR, _PTR, _PTR, u32, u32, u32, u32, u32, ct.POINTER(_PTR), _PTR]
                fn_mte64.restype = ct.c_int
                fn_mte64_ptr = ct.cast(fn_mte64, _PTR).value

        dev = self.device
        out_buf = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
        ids_i64 = _alloc_aligned((64,), torch.int64, dev, 64)
        out4_buf = None
        marker_buf = None
        if fn_mte64 is not None:
            out4_buf = _alloc_aligned((64, 4, D), torch.bfloat16, dev, 64)
            marker_buf = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
            _MTE64_EMBED_MARKERS[marker_buf.data_ptr()] = out4_buf
            from sglang.kernels.ops.layernorm import mhc as mhc_ops_mod

            if not getattr(mhc_ops_mod, "_tpot41_hc_broadcast_hooked", False):
                orig_hc_bcast = mhc_ops_mod.hc_broadcast

                def _tpot41_hc_broadcast(x: torch.Tensor, hc_mult: int) -> torch.Tensor:
                    if int(hc_mult) == 4 and isinstance(x, torch.Tensor) and x.ndim == 2:
                        o4 = _MTE64_EMBED_MARKERS.get(x.data_ptr())
                        if o4 is not None:
                            return o4[: int(x.shape[0])]
                    return orig_hc_bcast(x, hc_mult)

                mhc_ops_mod.hc_broadcast = _tpot41_hc_broadcast
                mhc_ops_mod._tpot41_hc_broadcast_hooked = True

            global _MTE64_EXPAND_HC_HOOKED
            if not _MTE64_EXPAND_HC_HOOKED:
                try:
                    from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

                    if hasattr(DeepseekV4ForCausalLMDSpark, "_expand_hc"):
                        if not getattr(DeepseekV4ForCausalLMDSpark, "_tpot41_expand_hc_hooked", False):
                            orig_dspark_expand = DeepseekV4ForCausalLMDSpark._expand_hc

                            def _tpot41_dspark_expand_hc(self_m, embeds: torch.Tensor) -> torch.Tensor:
                                if (
                                    int(getattr(self_m, "hc_mult", 0)) == 4
                                    and isinstance(embeds, torch.Tensor)
                                    and embeds.ndim == 2
                                ):
                                    o4 = _MTE64_EMBED_MARKERS.get(embeds.data_ptr())
                                    if o4 is not None:
                                        return o4[: int(embeds.shape[0])]
                                return orig_dspark_expand(self_m, embeds)

                            DeepseekV4ForCausalLMDSpark._expand_hc = _tpot41_dspark_expand_hc
                            DeepseekV4ForCausalLMDSpark._tpot41_expand_hc_hooked = True
                        _MTE64_EXPAND_HC_HOOKED = True
                except Exception:
                    pass

        self._mte_embed_state = dict(
            lib=comm_lib, fn=fn, fn_ptr=fn_ptr,
            fn_mte64=fn_mte64, fn_mte64_ptr=fn_mte64_ptr,
            out=out_buf, out4=out4_buf, marker=marker_buf, ids=ids_i64,
            logged=False, logged_mte64=False,
        )
        orig_fwd = embed.forward
        rt = self
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        def _mte_embed_fwd(self_e, input_: torch.Tensor) -> torch.Tensor:
            if (
                input_.ndim == 1
                and 1 <= int(input_.shape[0]) <= 64
                and not get_attn_tp_context().input_scattered
            ):
                n = int(input_.shape[0])
                rank, win_arr = rt.reducer.windows()
                if n > 9 and fn_mte64 is not None:
                    if input_.dtype in (torch.int32, torch.int64) and input_.is_contiguous():
                        id_t = input_
                        id_is_i32 = 1 if input_.dtype == torch.int32 else 0
                    else:
                        ids_i64[:n].copy_(input_)
                        id_t = ids_i64
                        id_is_i32 = 0
                    fuse_rep4 = (
                        out4_buf is not None
                        and marker_buf is not None
                        and _MTE64_EXPAND_HC_HOOKED
                        and torch.npu.is_current_stream_capturing()
                    )
                    dst_t = out4_buf if fuse_rep4 else out_buf
                    rep_rows = 4 if fuse_rep4 else 1
                    if rt.opcmd.enabled:
                        rt._opcmd_keep.append(id_t)
                        rc = rt.opcmd.lib.opcmd_comm_sharded_embed_mte64(
                            fn_mte64_ptr, dst_t.data_ptr(), id_t.data_ptr(), self_e.weight.data.data_ptr(),
                            n, rows_per_rank, rep_rows, id_is_i32, rank, win_arr,
                        )
                    else:
                        stream = int(torch.npu.current_stream(dev).npu_stream)
                        rc = fn_mte64(
                            dst_t.data_ptr(), id_t.data_ptr(), self_e.weight.data.data_ptr(),
                            n, rows_per_rank, rep_rows, id_is_i32, rank, win_arr, _PTR(stream),
                        )
                    if rc != 0:
                        raise RuntimeError(f"libcomm.so ag_comm_sharded_embed_mte64 failed (rc={rc})")
                    if not rt._mte_embed_state["logged_mte64"] and rt.rank == 0:
                        rt._mte_embed_state["logged_mte64"] = True
                        print(
                            f"[sgl_npu_mega][tpot41] ACTIVE: MTE64 embed_tokens "
                            f"(libcomm.so ag_comm_sharded_embed_mte64, T={n}, rep={rep_rows}, 1 wave)",
                            flush=True,
                        )
                    if fuse_rep4:
                        return marker_buf[:n]
                    return out_buf[:n]
                if input_.dtype == torch.int64 and input_.is_contiguous():
                    id_t = input_
                else:
                    ids_i64[:n].copy_(input_)
                    id_t = ids_i64
                if rt.opcmd.enabled:
                    rt._opcmd_keep.append(id_t)
                    rc = rt.opcmd.lib.opcmd_comm_sharded_embed(
                        fn_ptr, out_buf.data_ptr(), id_t.data_ptr(), self_e.weight.data.data_ptr(),
                        n, rows_per_rank, D, rank, win_arr,
                    )
                else:
                    stream = int(torch.npu.current_stream(dev).npu_stream)
                    rc = fn(
                        out_buf.data_ptr(), id_t.data_ptr(), self_e.weight.data.data_ptr(),
                        n, rows_per_rank, D, rank, win_arr, _PTR(stream),
                    )
                if rc != 0:
                    raise RuntimeError(f"libcomm.so Target ag_comm_sharded_embed_bf16 failed (rc={rc})")
                if not rt._mte_embed_state["logged"] and rt.rank == 0:
                    rt._mte_embed_state["logged"] = True
                    print(f"[sgl_npu_mega][tpot41] ACTIVE: Target MTE embed_tokens (libcomm.so, T={n}, 0 HCCL)", flush=True)
                if (
                    os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                    and not getattr(rt, "_s5f_par_temb_done", False)
                    and not torch.npu.is_current_stream_capturing()
                ):
                    rt._s5f_par_temb_done = True
                    ref_emb = orig_fwd(input_)
                    emb_err = float((out_buf[:n].float() - ref_emb.float()).abs().max().item())
                    if rt.rank == 0:
                        print(f"[sgl_npu_mega][s5f_parity] TARGET_MTE_EMBED T={n}: max_err={emb_err:.6f}", flush=True)
                return out_buf[:n]
            return orig_fwd(input_)

        embed.forward = types.MethodType(_mte_embed_fwd, embed)
        embed._tpot41_mte_embed_hooked = True
        if self.rank == 0:
            m64_lbl = " + MTE64 rep4 (T>9)" if fn_mte64 is not None else ""
            print(
                f"[sgl_npu_mega][tpot41] Hooked Target MTE embed_tokens (libcomm.so{m64_lbl}, rows/rank={rows_per_rank})",
                flush=True,
            )
        return True

    def run_fused_engram_hash_kv(self, input_ids: torch.Tensor, forward_batch: Any, hasher: Any) -> torch.Tensor:
        """Compute 4-gram Engram hashes + L1+L14 [2, T, 25600] BF16 KV in ONE kernel (`ag_input_engram_sgl_hash_mte`)."""
        ef = self.engram_fused
        assert ef is not None and ef["hash_cfg"] is not None
        hc = ef["hash_cfg"]
        rows = int(input_ids.shape[0])
        bs = int(getattr(forward_batch, "batch_size", 1))
        rows_arg = rows if bs <= 1 else (rows | (bs << 16))
        ids_c = input_ids if input_ids.is_contiguous() else input_ids.contiguous()
        ids_is_i32 = 1 if ids_c.dtype == torch.int32 else 0
        pos = forward_batch.positions
        if pos.dtype == torch.int64 and pos.is_contiguous():
            pos_c = pos
        else:
            hc["pos_i64"][:rows].copy_(pos)
            pos_c = hc["pos_i64"]
        req_slots = forward_batch.req_pool_indices
        slot_c = req_slots if req_slots.is_contiguous() else req_slots.contiguous()
        slot_is_i32 = 1 if slot_c.dtype == torch.int32 else 0
        flags = ids_is_i32 | (slot_is_i32 << 1)
        hist = hasher.history
        assert hist is not None and hist.dtype == torch.int32 and hist.is_contiguous()

        rank, win_arr = self.reducer.windows()
        p18 = (_PTR * 18)(
            ids_c.data_ptr(), pos_c.data_ptr(),
            slot_c.data_ptr(), hist.data_ptr(),
            hc["tmap"].data_ptr(), hc["mult"].data_ptr(),
            hc["primes"].data_ptr(), hc["offsets"].data_ptr(),
            ef["t0"].data_ptr(), ef["s0"].data_ptr(),
            ef["t1"].data_ptr(), ef["s1"].data_ptr(),
            ef["b0"].data_ptr(), ef["b1"].data_ptr(),
            ef["bounds0"].data_ptr(), ef["bounds1"].data_ptr(),
            ef["kv"].data_ptr(), ef["ws"].data_ptr(),
        )
        if self.opcmd.enabled and self.opcmd.has_engram_hash:
            self._opcmd_keep.extend((ids_c, pos_c, slot_c))
            rc = self.opcmd.lib.opcmd_engram_sgl_hash_mte(
                hc["fn_ptr"], p18, rows_arg, rank,
                hc["pad_id"], hc["image_token_id"], hc["mm_pad_shift"],
                hc["vocab_size"], flags, win_arr,
            )
        else:
            stream = int(torch.npu.current_stream(self.device).npu_stream)
            rc = hc["fn"](
                p18, rows_arg, rank,
                hc["pad_id"], hc["image_token_id"], hc["mm_pad_shift"],
                hc["vocab_size"], flags, win_arr, _PTR(stream),
            )
        if rc != 0:
            raise RuntimeError(f"libinput.so ag_input_engram_sgl_hash_mte failed (rc={rc}, bs={bs}, T={rows})")
        ef["kv_cur"] = ef["kv"].view(-1)[: 2 * rows * 25600].view(2, rows, 25600)
        if not ef["logged"] and self.rank == 0:
            ef["logged"] = True
            print(
                f"[sgl_npu_mega][tpot41] ACTIVE: Fused 4-Gram Hash + L1+L14 Engram (ag_input_engram_sgl_hash_mte + hc_boundary_cube_engram, bs={bs}, rows={rows})",
                flush=True,
            )
        return ef["hashes_buf"][:rows]

    def run_fused_engram_kv(self, hash_ids: torch.Tensor) -> None:
        """Compute L1+L14 Engram [2, 6, 25600] BF16 KV in one megakernel launch via `libinput.so`."""
        ef = self.engram_fused
        assert ef is not None
        rows = int(hash_ids.shape[0])
        if hash_ids.dtype == torch.int64 and hash_ids.is_contiguous() and (hash_ids.data_ptr() & 31) == 0:
            h_c = hash_ids
        else:
            ef["hashes_buf"][:rows].copy_(hash_ids.reshape(rows, 2, 24))
            h_c = ef["hashes_buf"]
        rank, win_arr = self.reducer.windows()
        if self.opcmd.enabled and self.opcmd.has_engram_fused:
            self._opcmd_keep.append(h_c)
            p11 = (_PTR * 11)(
                h_c.data_ptr(),
                ef["t0"].data_ptr(), ef["s0"].data_ptr(),
                ef["t1"].data_ptr(), ef["s1"].data_ptr(),
                ef["b0"].data_ptr(), ef["b1"].data_ptr(),
                ef["bounds0"].data_ptr(), ef["bounds1"].data_ptr(),
                ef["kv"].data_ptr(), ef["ws"].data_ptr(),
            )
            rc = self.opcmd.lib.opcmd_engram_sgl_mte(ef["fn_ptr"], p11, rows, rank, win_arr)
        else:
            stream = int(torch.npu.current_stream(self.device).npu_stream)
            rc = ef["fn"](
                h_c.data_ptr(),
                ef["t0"].data_ptr(), ef["s0"].data_ptr(),
                ef["t1"].data_ptr(), ef["s1"].data_ptr(),
                ef["b0"].data_ptr(), ef["b1"].data_ptr(),
                ef["bounds0"].data_ptr(), ef["bounds1"].data_ptr(),
                ef["kv"].data_ptr(), ef["ws"].data_ptr(),
                rows, rank, win_arr, _PTR(stream),
            )
        if rc != 0:
            raise RuntimeError(f"libinput.so ag_input_engram_sgl_mte failed (rc={rc})")
        ef["kv_cur"] = ef["kv"].view(-1)[: 2 * rows * 25600].view(2, rows, 25600)
        if not ef["logged"] and self.rank == 0:
            ef["logged"] = True
            print(
                f"[sgl_npu_mega][tpot41] ACTIVE: Fused L1+L14 Engram (ag_input_engram_sgl_mte + hc_boundary_cube_engram, rows={rows})",
                flush=True,
            )

    def _run_moe_6(
        self,
        layer_id: int,
        h: torch.Tensor,
        attn: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        entry = self.moe_layers[layer_id]
        v, ptrs, scalars = entry["v"], entry["ptrs"], entry["scalars"]
        # Zero-copy direct pointer bind when inputs are already 64B-aligned persistent buffers;
        # falls back to staging buffer only for unaligned/wrong-dtype tensors (e.g. L0 embed or prefill).
        for slot, key, ten, dt, shp in (
            (24, "h_in", h, torch.bfloat16, (6, 1, 4, D)),
            (25, "attn_in", attn, torch.float32, (6, 1, D)),
            (26, "post_in", post, torch.float32, (6, 1, 4)),
            (27, "comb_in", comb, torch.float32, (6, 1, 4, 4)),
            (28, "pre_in", pre, torch.float32, (6, 1, 4)),
        ):
            if ten.dtype == dt and ten.is_contiguous() and (ten.data_ptr() & 63) == 0:
                ptrs[slot] = ten.data_ptr()
            else:
                v[key].copy_(ten.reshape(shp))
                ptrs[slot] = v[key].data_ptr()
        if self.opcmd.enabled:
            self._opcmd_keep.extend((h, attn, post, comb, pre))
            rc = self.opcmd.lib.opcmd_moe_ffn(self.moe_fn_ptr, ptrs, 6, self.rank, *scalars)
        else:
            stream = int(torch.npu.current_stream(self.device).npu_stream)
            rc = self.moe_fn(ptrs, 6, self.rank, *scalars, _PTR(stream))
        if rc != 0:
            raise RuntimeError(f"libmoe.so failed at L{layer_id} (rc={rc})")
        return (
            v["res"].view(6, 4, D),
            v["out"].view(6, D),
            v["next_pre"].view(6, 4),
            v["next_post"].view(6, 4),
            v["next_comb"].view(6, 4, 4),
        )

    def _run_moe_mb_chunk(
        self,
        layer_id: int,
        h: torch.Tensor,
        attn: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        out_res: torch.Tensor,
        out_pre: torch.Tensor,
        *,
        fuse_post: bool = True,
        with_comm: bool = True,
        pre_expanded: bool = False,
        next_attn_ws: torch.Tensor | None = None,
        emit_next_tap: bool = False,
    ) -> None:
        rows = int(h.shape[0])
        entry = self.moe_layers[layer_id]
        scalars = entry["scalars"]
        attn_is_bf16 = attn.dtype == torch.bfloat16

        if pre_expanded:
            h_t = self.mb_h_in[:rows]
            attn_t = self.mb_attn_bf16_in[:rows]
            post_t = self.mb_post_in[:rows]
            comb_t = self.mb_comb_in[:rows]
            pre_t = self.mb_pre_in[:rows]
        else:
            if h.dtype == torch.bfloat16 and h.is_contiguous() and (h.data_ptr() & 31) == 0:
                h_t = h
            else:
                self.mb_h_in[:rows].copy_(h.reshape(rows, 4, D))
                h_t = self.mb_h_in[:rows]

            if attn_is_bf16:
                if attn.is_contiguous() and (attn.data_ptr() & 31) == 0:
                    attn_t = attn
                else:
                    self.mb_attn_bf16_in[:rows].copy_(attn.reshape(rows, D))
                    attn_t = self.mb_attn_bf16_in[:rows]
            else:
                if attn.dtype == torch.float32 and attn.is_contiguous() and (attn.data_ptr() & 31) == 0:
                    attn_t = attn
                else:
                    self.mb_attn_f32_in[:rows].copy_(attn.reshape(rows, D))
                    attn_t = self.mb_attn_f32_in[:rows]

            if post.dtype == torch.float32 and post.is_contiguous() and (post.data_ptr() & 31) == 0:
                post_t = post
            else:
                self.mb_post_in[:rows].copy_(post.reshape(rows, 4))
                post_t = self.mb_post_in[:rows]

            if comb.dtype == torch.float32 and comb.is_contiguous() and (comb.data_ptr() & 31) == 0:
                comb_t = comb
            else:
                self.mb_comb_in[:rows].copy_(comb.reshape(rows, 4, 4))
                comb_t = self.mb_comb_in[:rows]

            if pre.dtype == torch.float32 and pre.is_contiguous() and (pre.data_ptr() & 31) == 0:
                pre_t = pre
            else:
                self.mb_pre_in[:rows].copy_(pre.reshape(rows, 4))
                pre_t = self.mb_pre_in[:rows]

        use_mte64 = with_comm and getattr(self.reducer, "has_mb64", False) and os.environ.get("MK_TPOT41_MTE64", "1") == "1"
        do_emit_next = (
            next_attn_ws is not None
            and fuse_post
            and with_comm
            and use_mte64
            and (next_attn_ws.data_ptr() & 31) == 0
        )
        flags = (
            (1 if attn_is_bf16 else 0)
            | (2 if fuse_post else 0)
            | (4 if with_comm else 0)
            | (8 if use_mte64 else 0)
            | ((1 << 4) if do_emit_next else 0)
            | ((1 << 5) if (do_emit_next and emit_next_tap) else 0)
            | ((1 << 7) if pre_expanded else 0)
            | ((1 << 13) if self.enable_w13_hybrid_fp4 else 0)
        )
        base26 = (
            *entry["mb_w_ptrs"],
            h_t.data_ptr(), attn_t.data_ptr(), post_t.data_ptr(), comb_t.data_ptr(), pre_t.data_ptr(),
            out_res.data_ptr(), self.mb_out_bf16.data_ptr(),
            out_pre.data_ptr(), self.mb_next_post.data_ptr(), self.mb_next_comb.data_ptr(),
            self.mb_ws_misc.data_ptr(), self.mb_ws_a_task.data_ptr(), self.mb_ws_sa_task.data_ptr(),
        )
        p26 = (_PTR * 27)(*base26, next_attn_ws.data_ptr()) if do_emit_next else (_PTR * 26)(*base26)
        rank, win_arr = self.reducer.windows()
        if self.opcmd.enabled:
            self._opcmd_keep.extend((h_t, attn_t, post_t, comb_t, pre_t, out_res, out_pre, next_attn_ws))
            rc = self.opcmd.lib.opcmd_moe_ffn_mb(
                self.moe_mb_fn_ptr, p26, rows, rank, flags, *scalars, win_arr
            )
        else:
            stream = int(torch.npu.current_stream(self.device).npu_stream)
            rc = self.moe_mb_fn(p26, rows, rank, flags, *scalars, win_arr, _PTR(stream))
        if rc != 0:
            raise RuntimeError(f"libmoe_mb.so failed at L{layer_id} rows={rows} (rc={rc})")
        if not self._moe_mb_logged and self.rank == 0:
            self._moe_mb_logged = True
            print(
                f"[sgl_npu_mega][tpot41] ACTIVE: Multi-Batch Grouped MoE (libmoe_mb.so, rows={rows}, fused_post={fuse_post}, pre_exp={pre_expanded}, emit_next={do_emit_next}, w13_hybrid_fp4={self.enable_w13_hybrid_fp4})",
                flush=True,
            )

    def run_moe_fused_post(
        self,
        layer_id: int,
        h: torch.Tensor,
        attn: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        *,
        out_res: torch.Tensor | None = None,
        pre_expanded: bool = False,
        next_attn_ws: torch.Tensor | None = None,
        emit_next_tap: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run multi-batch MoE + fused mHC post-merge in 1 launch for 1 <= T <= 64 (chunked by 64 for T > 64)."""
        t = int(h.shape[0])
        if out_res is None:
            out_res = torch.empty((t, 4, D), dtype=torch.bfloat16, device=self.device)
        out_pre = torch.empty((t, 4), dtype=torch.float32, device=self.device)
        if t <= 64:
            self._run_moe_mb_chunk(
                layer_id, h, attn, post, comb, pre, out_res, out_pre,
                fuse_post=True, with_comm=True, pre_expanded=pre_expanded,
                next_attn_ws=next_attn_ws, emit_next_tap=emit_next_tap,
            )
            return out_res, out_pre
        for lo in range(0, t, 64):
            hi = min(t, lo + 64)
            self._run_moe_mb_chunk(
                layer_id, h[lo:hi], attn[lo:hi], post[lo:hi], comb[lo:hi], pre[lo:hi],
                out_res[lo:hi], out_pre[lo:hi], fuse_post=True, with_comm=True,
            )
        return out_res, out_pre

    def run_moe(
        self,
        layer_id: int,
        h: torch.Tensor,
        attn: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = int(h.shape[0])
        if t == 6:
            return self._run_moe_6(layer_id, h, attn, post, comb, pre)
        # Preallocated 6-row fallback when libmoe_mb.so is disabled (0 .clone(), 0 torch.cat).
        res_out = torch.empty((t, 4, D), dtype=torch.bfloat16, device=self.device)
        out_out = torch.empty((t, D), dtype=torch.float32, device=self.device)
        pre_out = torch.empty((t, 4), dtype=torch.float32, device=self.device)
        post_out = torch.empty((t, 4), dtype=torch.float32, device=self.device)
        comb_out = torch.empty((t, 4, 4), dtype=torch.float32, device=self.device)
        for lo in range(0, t, 6):
            r = min(6, t - lo)
            hi = lo + r
            if r == 6:
                r6, o6, pr6, po6, co6 = self._run_moe_6(
                    layer_id, h[lo:hi], attn[lo:hi], post[lo:hi], comb[lo:hi], pre[lo:hi]
                )
            else:
                def _pad6(x: torch.Tensor) -> torch.Tensor:
                    return torch.cat([x, x[:1].expand(6 - r, *x.shape[1:])], dim=0)

                r6, o6, pr6, po6, co6 = self._run_moe_6(
                    layer_id,
                    _pad6(h[lo:hi]),
                    _pad6(attn[lo:hi]),
                    _pad6(post[lo:hi]),
                    _pad6(comb[lo:hi]),
                    _pad6(pre[lo:hi]),
                )
            res_out[lo:hi].copy_(r6[:r])
            out_out[lo:hi].copy_(o6[:r])
            pre_out[lo:hi].copy_(pr6[:r])
            post_out[lo:hi].copy_(po6[:r])
            comb_out[lo:hi].copy_(co6[:r])
        return res_out, out_out, pre_out, post_out, comb_out

    def install_layer_hooks(self, model: Any) -> None:
        """Bind TPOT41 ``libhc.so`` + ``libmoe.so`` onto every DeepseekV4 decoder layer."""
        from sglang.srt.hardware_backend.npu.dsv4 import dsv4_mhc
        from sglang.srt.models import deepseek_v4_mhc as mhc

        rt = self
        use_hc_cube = os.environ.get("MK_TPOT41_HC_CUBE", "1") == "1"

        if rt.engram_fused is not None:
            ef = rt.engram_fused
            hasher = model.model.engram_hasher
            orig_hasher_fwd = hasher.forward

            def _hooked_engram_hasher(self_h, input_ids, forward_batch):
                rt._deferred_pending.clear()
                rt._engram_active.clear()
                n_rows = int(input_ids.shape[0])
                bs_e = int(getattr(forward_batch, "batch_size", 0))
                is_bs1_hash = (bs_e == 1 and n_rows == 6)
                is_mb_hash = (
                    2 <= bs_e <= 8
                    and 9 <= n_rows <= 64
                    and (n_rows % bs_e) == 0
                    and 1 <= (n_rows // bs_e) <= 8
                    and getattr(rt.reducer, "has_mb64", False)
                    and os.environ.get("MK_TPOT41_FUSED_ENGRAM_MB", "1") == "1"
                )
                if (
                    ef["hash_cfg"] is not None
                    and (is_bs1_hash or is_mb_hash)
                    and forward_batch.forward_mode.is_target_verify()
                    and not forward_batch.forward_mode.is_idle()
                    and getattr(forward_batch, "ragged_verify_layout", None) is None
                    and getattr(model.model, "engram_gate_basis", None) is None
                    and getattr(self_h, "history", None) is not None
                    and self_h.history.dtype == torch.int32
                    and self_h.history.is_contiguous()
                ):
                    out_h = rt.run_fused_engram_hash_kv(input_ids, forward_batch, self_h)
                    rt._engram_step_ready = True
                    return out_h
                hash_ids = orig_hasher_fwd(input_ids, forward_batch)
                if (
                    hash_ids.ndim == 3
                    and int(hash_ids.shape[0]) == 6
                    and int(hash_ids.shape[1]) == 2
                    and int(hash_ids.shape[2]) == 24
                    and getattr(forward_batch, "batch_size", 0) == 1
                    and forward_batch.forward_mode.is_target_verify()
                    and not forward_batch.forward_mode.is_idle()
                ):
                    rt.run_fused_engram_kv(hash_ids)
                    rt._engram_step_ready = True
                else:
                    rt._engram_step_ready = False
                return hash_ids

            hasher.forward = types.MethodType(_hooked_engram_hasher, hasher)

            for elid, eidx in ef["layer_map"].items():
                eng_mod = model.model.layers[elid].engram
                orig_eng_fwd = eng_mod.forward

                def _make_eng_fwd(lid_e: int, orig_fn: Any):
                    def _hooked_engram_fwd(
                        self_e,
                        x,
                        hash_ids,
                        forward_batch=None,
                        *,
                        input_ids,
                        cp_all_tokens=False,
                        gate_basis=None,
                    ):
                        bs_e = int(getattr(forward_batch, "batch_size", 0)) if forward_batch is not None else 0
                        nx = int(x.shape[0])
                        if (
                            rt._engram_step_ready
                            and gate_basis is None
                            and forward_batch is not None
                            and forward_batch.forward_mode.is_target_verify()
                            and (
                                (bs_e == 1 and nx == 6 and lid_e in rt._deferred_pending)
                                or (2 <= bs_e <= 8 and 9 <= nx <= 64 and lid_e not in rt._deferred_pending)
                            )
                        ):
                            rt._engram_active[lid_e] = True
                            return x
                        # Fallback safety: materialize any deferred pending residual before original Engram runs
                        pend = rt._deferred_pending.pop(lid_e, None)
                        if pend is not None:
                            x = dsv4_mhc.post_torch(pend[0].to(torch.bfloat16), pend[1], pend[2], pend[3])
                        return orig_fn(
                            x,
                            hash_ids,
                            forward_batch,
                            input_ids=input_ids,
                            cp_all_tokens=cp_all_tokens,
                            gate_basis=gate_basis,
                        )

                    return _hooked_engram_fwd

                eng_mod.forward = types.MethodType(_make_eng_fwd(elid, orig_eng_fwd), eng_mod)

        if rt.fused_tap_layers:
            from sglang.kernels.ops.layernorm import mhc as mhc_ops_mod

            orig_stream_mean = getattr(mhc_ops_mod, "_tpot41_orig_mhc_stream_mean", mhc_ops_mod.mhc_stream_mean)
            mhc_ops_mod._tpot41_orig_mhc_stream_mean = orig_stream_mean
            logged_tap = [False]

            def _hooked_mhc_stream_mean(x: torch.Tensor, out: torch.Tensor | None = None):
                if isinstance(x, torch.Tensor):
                    x_ptr = x.data_ptr()
                    if rt._tap_pending:
                        matched_lid = None
                        for tlid, tpend in rt._tap_pending.items():
                            if tpend[1].data_ptr() == x_ptr:
                                matched_lid = tlid
                                break
                        if matched_lid is not None:
                            if (
                                out is not None
                                and out.dtype == torch.bfloat16
                                and tuple(out.shape) == (6, D)
                                and out.stride(0) == 3 * D
                                and out.stride(1) == 1
                            ):
                                rt._tap_out[matched_lid] = out
                                if not logged_tap[0] and rt.rank == 0:
                                    logged_tap[0] = True
                                    print(
                                        f"[sgl_npu_mega][tpot41] ACTIVE: Fused DSpark Aux Tap (attn_normal tap_gm, layers={sorted(rt.fused_tap_layers)})",
                                        flush=True,
                                    )
                                return out
                            # Fallback: materialize deferred pending residual before original mhc_stream_mean
                            tpend = rt._tap_pending.pop(matched_lid)
                            x = dsv4_mhc.post_torch(tpend[0].to(torch.bfloat16), tpend[1], tpend[2], tpend[3])
                    elif rt._tap_mb_res:
                        matched_lid = None
                        for tlid, tres in rt._tap_mb_res.items():
                            if tres.data_ptr() == x_ptr:
                                matched_lid = tlid
                                break
                        if matched_lid is not None:
                            rt._tap_mb_res.pop(matched_lid, None)
                            if (
                                out is not None
                                and out.dtype == torch.bfloat16
                                and out.ndim == 2
                                and int(out.shape[0]) == int(x.shape[0])
                                and int(out.shape[1]) == D
                                and out.stride(0) == 3 * D
                                and out.stride(1) == 1
                                and (out.data_ptr() & 31) == 0
                            ):
                                rt._tap_out[matched_lid] = out
                                if not logged_tap[0] and rt.rank == 0:
                                    logged_tap[0] = True
                                    print(
                                        f"[sgl_npu_mega][tpot41] ACTIVE: Fused DSpark Aux Tap (attn_normal_mb_hc tap_gm, layers={sorted(rt.fused_tap_layers)})",
                                        flush=True,
                                    )
                                return out
                return orig_stream_mean(x, out=out)

            mhc_ops_mod.mhc_stream_mean = _hooked_mhc_stream_mean

        for idx, layer in enumerate(model.model.layers):
            def _make_forward(lid: int):
                def _forward_hc_tpot41(
                    self_layer,
                    positions,
                    state,
                    input_ids,
                    forward_batch,
                    input_ids_global,
                ):
                    del input_ids, input_ids_global
                    streams = state.streams
                    is_pending = isinstance(streams, mhc.HcPending)
                    t = int(streams.residual.shape[0] if is_pending else streams.shape[0])

                    if lid == 0:
                        rt._pa_step_cache = None
                        rt._tap_pending.clear()
                        rt._tap_mb_res.clear()
                        rt._tap_out.clear()
                        rt._head_pending = None
                        rt._head_pre = None
                        rt._last_moe_pre_collapsed_lid = -2
                        if getattr(rt, "_precomputed_index_q", None):
                            rt._precomputed_index_q.clear()
                        if rt.engram_fused is None:
                            rt._engram_step_ready = False
                    if (
                        rt._prof_layers
                        and rt.rank == 0
                        and lid == 0
                        and t == 6
                        and forward_batch.forward_mode.is_target_verify()
                        and not torch.npu.is_current_stream_capturing()
                    ):
                        rt._prof_step += 1
                        if rt._prof_step == 2:
                            rt._prof_evs.clear()
                    eng_active = rt._engram_active.pop(lid, False)
                    def_pend = rt._deferred_pending.pop(lid, None)
                    tap_pend = rt._tap_pending.pop(lid, None)
                    tap_out = rt._tap_out.pop(lid, None)
                    pre_exp_res: torch.Tensor | None = None
                    attn_pre_expanded = False
                    if (
                        rt.enable_normal_attn_pa
                        and lid in rt.pa_attn_layers
                        and t == 6
                        and getattr(forward_batch, "batch_size", 0) == 1
                        and forward_batch.forward_mode.is_target_verify()
                    ):
                        if eng_active and def_pend is not None and rt.engram_fused is not None:
                            eidx = rt.engram_fused["layer_map"][lid]
                            kv_e = rt.engram_fused.get("kv_cur", rt.engram_fused["kv"])[eidx]
                            hc_res = rt.run_attn_hc_cube_engram(
                                lid,
                                def_pend[1],
                                state.pre,
                                (def_pend[0], def_pend[2], def_pend[3]),
                                kv_e,
                                rt.engram_fused["qk"][eidx],
                            )
                            if lid in rt.index_source_ids:
                                residual, y_attn, pre_for_ffn, attn_post, attn_comb = rt.run_indexed_attn_pa_hybrid(
                                    lid, self_layer, def_pend[1], state.pre, None, positions, forward_batch,
                                    precomputed_hc=hc_res,
                                )
                            else:
                                residual, x_norm, pre_for_ffn, attn_post, attn_comb = hc_res
                                y_attn = rt.run_normal_attn_pa_from_x(lid, x_norm, positions, forward_batch)
                            state.release()
                        elif tap_pend is not None:
                            e_na = rt._prof_begin("normal_pa_attn")
                            residual, y_attn, pre_for_ffn, attn_post, attn_comb = rt.run_normal_attn_pa(
                                lid,
                                tap_pend[1],
                                state.pre,
                                (tap_pend[0], tap_pend[2], tap_pend[3]),
                                positions,
                                forward_batch,
                                tap_out=tap_out,
                            )
                            rt._prof_end("normal_pa_attn", e_na)
                            state.release()
                        else:
                            h_arg = streams.residual if is_pending else streams
                            pend_arg = (streams.rows, streams.post, streams.comb) if is_pending else None
                            if lid in rt.index_source_ids:
                                residual, y_attn, pre_for_ffn, attn_post, attn_comb = rt.run_indexed_attn_pa_hybrid(
                                    lid, self_layer, h_arg, state.pre, pend_arg, positions, forward_batch
                                )
                            else:
                                e_na = rt._prof_begin("normal_pa_attn")
                                residual, y_attn, pre_for_ffn, attn_post, attn_comb = rt.run_normal_attn_pa(
                                    lid, h_arg, state.pre, pend_arg, positions, forward_batch
                                )
                                rt._prof_end("normal_pa_attn", e_na)
                            state.release()
                    else:
                        fused_mb_res = None
                        bs_cur = int(getattr(forward_batch, "batch_size", 0))
                        pre_collapsed_in = (lid > 0 and getattr(rt, "_last_moe_pre_collapsed_lid", -2) == lid - 1)
                        rt._last_moe_pre_collapsed_lid = -2
                        pre_exp_res: torch.Tensor | None = None
                        attn_pre_expanded = False
                        can_fuse_exp = (
                            t != 6
                            and rt.enable_moe_mb
                            and 2 <= bs_cur <= 8
                            and t <= 64
                            and getattr(rt.reducer, "has_mb64", False)
                            and os.environ.get("MK_TPOT41_MTE64", "1") == "1"
                            and os.environ.get("MK_TPOT41_FUSE_ATTN_MOE_EXP", "1") == "1"
                            and forward_batch.forward_mode.is_target_verify()
                            and getattr(forward_batch, "ragged_verify_layout", None) is None
                        )
                        if (
                            rt.enable_attn_mb_hc
                            and not is_pending
                            and not eng_active
                            and lid in rt.pa_attn_layers
                            and lid not in rt.index_source_ids
                            and 2 <= bs_cur <= 8
                            and t <= 64
                            and forward_batch.forward_mode.is_target_verify()
                            and getattr(forward_batch, "ragged_verify_layout", None) is None
                        ):
                            if can_fuse_exp:
                                pre_exp_res = torch.empty((t, 4, D), dtype=torch.bfloat16, device=rt.device)
                            fused_mb_res = rt.run_attn_normal_mb_hc(
                                lid, streams, state.pre, positions, forward_batch,
                                tap_out=tap_out, out_res_exp=pre_exp_res,
                                pre_collapsed=pre_collapsed_in,
                            )
                        if fused_mb_res is not None:
                            residual, y_attn, pre_for_ffn, attn_post, attn_comb = fused_mb_res
                            attn_pre_expanded = bool(getattr(rt, "_last_attn_pre_expanded", False))
                            state.release()
                        else:
                            if tap_out is not None:
                                from sglang.kernels.ops.layernorm import mhc as mhc_ops_mod
                                _orig_sm = getattr(mhc_ops_mod, "_tpot41_orig_mhc_stream_mean", mhc_ops_mod.mhc_stream_mean)
                                _orig_sm(streams.residual if is_pending else streams, out=tap_out)
                            idx_q_mb_precomp = False
                            if (
                                rt.enable_attn_normal_mb
                                and getattr(rt, "enable_indexed_q_prologue_mb", False)
                                and not is_pending
                                and not eng_active
                                and tap_out is None
                                and lid in rt.index_source_ids
                                and lid in rt.idx_q_layers
                                and 2 <= bs_cur <= 8
                                and t <= 64
                                and forward_batch.forward_mode.is_target_verify()
                                and getattr(forward_batch, "ragged_verify_layout", None) is None
                            ):
                                from sglang.srt.model_executor.forward_context import get_attn_backend

                                idx_res = rt.run_indexed_q_prologue_mb(
                                    lid, streams, state.pre, positions, get_attn_backend(),
                                    precomputed_hc=None, pre_collapsed=pre_collapsed_in,
                                )
                                if idx_res is not None:
                                    residual, x, pre_for_ffn, attn_post, attn_comb = idx_res
                                    idx_q_mb_precomp = True
                                    state.release()
                            if not idx_q_mb_precomp:
                                if (
                                    eng_active
                                    and not is_pending
                                    and 9 <= t <= 64
                                    and rt.engram_fused is not None
                                ):
                                    eidx = rt.engram_fused["layer_map"][lid]
                                    kv_e = rt.engram_fused.get("kv_cur", rt.engram_fused["kv"])[eidx]
                                    residual, x, pre_for_ffn, attn_post, attn_comb = rt.run_attn_hc_cube_engram(
                                        lid, streams, state.pre, None, kv_e, rt.engram_fused["qk"][eidx]
                                    )
                                    state.release()
                                elif use_hc_cube and (1 <= t <= 8 or (not is_pending and 9 <= t <= 64)):
                                    if is_pending:
                                        residual, x, pre_for_ffn, attn_post, attn_comb = rt.run_attn_hc_cube(
                                            lid,
                                            streams.residual,
                                            state.pre,
                                            pending=(streams.rows, streams.post, streams.comb),
                                        )
                                    else:
                                        residual, x, pre_for_ffn, attn_post, attn_comb = rt.run_attn_hc_cube(
                                            lid, streams, state.pre, pending=None
                                        )
                                    state.release()
                                else:
                                    if is_pending:
                                        state = state.materialized(self_layer.hc_cfg)
                                    residual = state.residual
                                    x = mhc.combine(self_layer.attn_hc, state, None)
                                    pre_for_ffn, attn_post, attn_comb = mhc.mix_stats_from_state(
                                        self_layer.attn_hc, residual, state, None
                                    )
                                    state.release()

                            y_attn = None
                            if (
                                rt.enable_attn_normal_mb
                                and lid in rt.pa_attn_layers
                                and 2 <= bs_cur <= 8
                                and t <= 64
                                and forward_batch.forward_mode.is_target_verify()
                                and getattr(forward_batch, "ragged_verify_layout", None) is None
                            ):
                                if lid in rt.index_source_ids:
                                    from sglang.srt.model_executor.forward_context import get_attn_backend

                                    attn_b = get_attn_backend()
                                    sa = self_layer.self_attn
                                    if not idx_q_mb_precomp and getattr(rt, "enable_indexed_q_prologue_mb", False) and lid in rt.idx_q_layers:
                                        idx_res = rt.run_indexed_q_prologue_mb(
                                            lid, None, None, positions, attn_b,
                                            precomputed_hc=(residual, x, pre_for_ffn, attn_post, attn_comb),
                                        )
                                        if idx_res is not None:
                                            idx_q_mb_precomp = True
                                    if idx_q_mb_precomp:
                                        attn_b.forward_low_ratio_sources(
                                            layer=sa,
                                            x=x,
                                            q_lora=rt._dummy_qlora_6[:t],
                                            positions=positions,
                                            forward_batch=forward_batch,
                                        )
                                        rt._precomputed_index_q.pop(lid, None)
                                    else:
                                        if getattr(sa, "fuse_wqa_wkv", False):
                                            qkv_a, _ = sa.wqkv_a(x)
                                            q_lora = qkv_a[..., : sa.q_lora_rank]
                                        else:
                                            q_lora, _ = sa.wq_a(x)
                                        q_lora = sa.q_norm(q_lora)
                                        attn_b.forward_low_ratio_sources(
                                            layer=sa,
                                            x=x,
                                            q_lora=q_lora,
                                            positions=positions,
                                            forward_batch=forward_batch,
                                        )
                                fuse_exp_arg = None
                                if can_fuse_exp:
                                    pre_exp_res = torch.empty((t, 4, D), dtype=torch.bfloat16, device=rt.device)
                                    fuse_exp_arg = (residual, attn_post, attn_comb, pre_for_ffn, pre_exp_res)
                                y_attn = rt.run_attn_normal_mb(
                                    lid, x, positions, forward_batch, fuse_expand=fuse_exp_arg,
                                    skip_wqa=idx_q_mb_precomp,
                                )
                                if y_attn is not None:
                                    attn_pre_expanded = bool(getattr(rt, "_last_attn_pre_expanded", False))
                            if y_attn is None:
                                with self_layer.self_attn.maybe_use_decode_attn_tp(forward_batch):
                                    y_attn = self_layer.self_attn(
                                        x=x,
                                        positions=positions,
                                        forward_batch=forward_batch,
                                        x_quant=None,
                                        defer_all_reduce=False,
                                    )

                    if t != 6 and rt.enable_moe_mb:
                        bs_moe = int(getattr(forward_batch, "batch_size", 0))
                        next_lid = lid + 1
                        can_emit_next = (
                            os.environ.get("MK_TPOT41_FUSE_MOE_ATTN_COLLAPSE", "0") == "1"
                            and next_lid < len(rt.moe_layers)
                            and next_lid in rt.pa_attn_layers
                            and (rt.engram_fused is None or next_lid not in rt.engram_fused["layer_map"])
                            and (
                                (rt.enable_attn_mb_hc and next_lid not in rt.index_source_ids)
                                or (
                                    rt.enable_attn_normal_mb
                                    and getattr(rt, "enable_indexed_q_prologue_mb", False)
                                    and next_lid in rt.index_source_ids
                                    and next_lid in rt.idx_q_layers
                                )
                            )
                            and 2 <= bs_moe <= 8
                            and t <= 64
                            and forward_batch.forward_mode.is_target_verify()
                            and getattr(forward_batch, "ragged_verify_layout", None) is None
                            and getattr(rt.reducer, "has_mb64", False)
                            and os.environ.get("MK_TPOT41_MTE64", "1") == "1"
                        )
                        emit_next_tap = can_emit_next and (next_lid in rt.fused_tap_layers)
                        e_moe = rt._prof_begin("moe_40")
                        out_residual, ffn_next_pre = rt.run_moe_fused_post(
                            lid, residual, y_attn, attn_post, attn_comb, pre_for_ffn,
                            out_res=pre_exp_res if attn_pre_expanded else None,
                            pre_expanded=attn_pre_expanded,
                            next_attn_ws=rt.attn_mb_ws if can_emit_next else None,
                            emit_next_tap=emit_next_tap,
                        )
                        rt._prof_end("moe_40", e_moe)
                        rt._last_moe_pre_collapsed_lid = lid if can_emit_next else -2
                        if (
                            (lid + 1) in rt.fused_tap_layers
                            and rt.enable_attn_mb_hc
                            and 2 <= bs_moe <= 8
                            and t <= 64
                            and forward_batch.forward_mode.is_target_verify()
                            and getattr(forward_batch, "ragged_verify_layout", None) is None
                        ):
                            rt._tap_mb_res[lid + 1] = out_residual
                        if lid == len(rt.moe_layers) - 1:
                            rt._pa_step_cache = None
                            if (
                                rt._fused_head_enabled
                                and rt._greedy_top1_mx4_mb
                                and 2 <= bs_moe <= 8
                                and t in (12, 24, 48)
                                and forward_batch.forward_mode.is_target_verify()
                                and getattr(forward_batch, "ragged_verify_layout", None) is None
                                and torch.npu.is_current_stream_capturing()
                                and (out_residual.data_ptr() & 31) == 0
                            ):
                                rt._head_mb_res = out_residual
                                rt._head_mb_pre = None
                            else:
                                rt._head_mb_res = None
                                rt._head_mb_pre = None
                        return mhc.HcState(out_residual, ffn_next_pre)

                    e_moe = rt._prof_begin("moe_40")
                    res_after_attn, summed_moe, ffn_next_pre, ffn_post, ffn_comb = rt.run_moe(
                        lid, residual, y_attn, attn_post, attn_comb, pre_for_ffn
                    )
                    rt._prof_end("moe_40", e_moe)

                    if lid == len(rt.moe_layers) - 1:
                        rt._pa_step_cache = None
                    if (
                        rt._prof_layers
                        and rt.rank == 0
                        and lid == len(rt.moe_layers) - 1
                        and rt._prof_step == 2
                        and rt._prof_evs
                    ):
                        torch.npu.synchronize()
                        parts = [
                            f"{k}({len(evs)})={sum(a.elapsed_time(b) for a, b in evs):.3f}ms"
                            for k, evs in rt._prof_evs.items()
                        ]
                        print("[sgl_npu_mega][tpot41][prof_layers] " + " | ".join(parts), flush=True)
                        rt._prof_evs.clear()

                    if use_hc_cube and t == 6 and lid not in rt.materialize_after:
                        if (
                            rt.engram_fused is not None
                            and (lid + 1) in rt.engram_fused["layer_map"]
                        ):
                            if (
                                rt._engram_step_ready
                                and getattr(forward_batch, "batch_size", 0) == 1
                                and forward_batch.forward_mode.is_target_verify()
                            ):
                                rt._deferred_pending[lid + 1] = (
                                    summed_moe,
                                    res_after_attn,
                                    ffn_post,
                                    ffn_comb,
                                )
                                return mhc.HcState(res_after_attn, ffn_next_pre)
                            # Non-target-verify T=6 batch (e.g. 6-token prefill): materialize before next layer's Engram!
                            out_residual = dsv4_mhc.post_torch(
                                summed_moe.to(torch.bfloat16),
                                res_after_attn,
                                ffn_post,
                                ffn_comb,
                            )
                            return mhc.HcState(out_residual, ffn_next_pre)
                        if (lid + 1) in rt.fused_tap_layers:
                            if (
                                getattr(forward_batch, "batch_size", 0) == 1
                                and forward_batch.forward_mode.is_target_verify()
                            ):
                                rt._tap_pending[lid + 1] = (
                                    summed_moe,
                                    res_after_attn,
                                    ffn_post,
                                    ffn_comb,
                                )
                                return mhc.HcState(res_after_attn, ffn_next_pre)
                            out_residual = dsv4_mhc.post_torch(
                                summed_moe.to(torch.bfloat16),
                                res_after_attn,
                                ffn_post,
                                ffn_comb,
                            )
                            return mhc.HcState(out_residual, ffn_next_pre)
                        if lid == len(rt.moe_layers) - 1:
                            if (
                                rt._fused_head_enabled
                                and getattr(forward_batch, "batch_size", 0) == 1
                                and forward_batch.forward_mode.is_target_verify()
                            ):
                                rt._head_pending = (
                                    summed_moe,
                                    res_after_attn,
                                    ffn_post,
                                    ffn_comb,
                                )
                                return mhc.HcState(res_after_attn, ffn_next_pre)
                            out_residual = dsv4_mhc.post_torch(
                                summed_moe.to(torch.bfloat16),
                                res_after_attn,
                                ffn_post,
                                ffn_comb,
                            )
                            return mhc.HcState(out_residual, ffn_next_pre)
                        return mhc.HcState(
                            mhc.HcPending(summed_moe, res_after_attn, ffn_post, ffn_comb),
                            ffn_next_pre,
                        )
                    out_residual = dsv4_mhc.post_torch(
                        summed_moe.to(torch.bfloat16),
                        res_after_attn,
                        ffn_post,
                        ffn_comb,
                    )
                    return mhc.HcState(out_residual, ffn_next_pre)

                return _forward_hc_tpot41

            layer.forward_hc_pre_from_prev = types.MethodType(_make_forward(idx), layer)

    def _install_batch_small_copy_hook(self) -> bool:
        """Hook `cuda_graph_buffer_registry._grouped_foreach_copy_` to batch <=16 small (<=4 KiB) NPU copies into 1 AIV."""
        if (
            os.environ.get("MK_TPOT41_BATCH_SMALL_COPY", "0") != "1"
            or getattr(self, "pa_small_copy_fn", None) is None
            or (self.opcmd.enabled and not self.opcmd.has_pa_batch_small_copy)
        ):
            return False
        try:
            from sglang.srt.model_executor import cuda_graph_buffer_registry as buf_reg
        except Exception:
            return False
        if getattr(buf_reg, "_tpot41_small_copy_hooked", False):
            return True
        orig_grouped_copy = buf_reg._grouped_foreach_copy_
        rt = self
        logged_sc = [False]

        def _tpot41_grouped_foreach_copy_(dsts, srcs):
            n = len(dsts)
            if n >= 2 and len(srcs) == n:
                fast_d = []
                fast_s = []
                fast_nb = []
                slow_d = []
                slow_s = []
                for d, s in zip(dsts, srcs):
                    nb = int(d.numel()) * int(d.element_size())
                    if (
                        len(fast_d) < 16
                        and d.device.type == "npu"
                        and s.device.type == "npu"
                        and d.dtype == s.dtype
                        and d.numel() == s.numel()
                        and d.is_contiguous()
                        and s.is_contiguous()
                        and 0 < nb <= 4096
                        and (nb & 3) == 0
                        and (d.data_ptr() & 3) == 0
                        and (s.data_ptr() & 3) == 0
                    ):
                        fast_d.append(d)
                        fast_s.append(s)
                        fast_nb.append(nb)
                    else:
                        slow_d.append(d)
                        slow_s.append(s)
                if len(fast_d) >= 2:
                    cnt = len(fast_d)
                    d_ptrs = (_PTR * 16)()
                    s_ptrs = (_PTR * 16)()
                    nb_arr = (ct.c_uint32 * 16)()
                    for i in range(cnt):
                        d_ptrs[i] = fast_d[i].data_ptr()
                        s_ptrs[i] = fast_s[i].data_ptr()
                        nb_arr[i] = fast_nb[i]
                    if rt.opcmd.enabled:
                        rt._opcmd_keep.extend(fast_d)
                        rt._opcmd_keep.extend(fast_s)
                        rc = rt.opcmd.lib.opcmd_pa_batch_small_copy(
                            rt.pa_small_copy_ptr, d_ptrs, s_ptrs, nb_arr, cnt
                        )
                    else:
                        stream = int(torch.npu.current_stream(rt.device).npu_stream)
                        rc = rt.pa_small_copy_fn(d_ptrs, s_ptrs, nb_arr, cnt, _PTR(stream))
                    if rc == 0:
                        if not logged_sc[0] and rt.rank == 0:
                            logged_sc[0] = True
                            print(
                                f"[sgl_npu_mega][tpot41] ACTIVE: BatchSmallCopy "
                                f"(libpa_kv_bridge.so run_pa_batch_small_copy, count={cnt})",
                                flush=True,
                            )
                        if slow_d:
                            orig_grouped_copy(slow_d, slow_s)
                        return
            return orig_grouped_copy(dsts, srcs)

        buf_reg._grouped_foreach_copy_ = _tpot41_grouped_foreach_copy_
        buf_reg._tpot41_small_copy_hooked = True
        if self.rank == 0:
            print(
                "[sgl_npu_mega][tpot41] Hooked cuda_graph_buffer_registry._grouped_foreach_copy_ (1-AIV BatchSmallCopy)",
                flush=True,
            )
        return True

    @staticmethod
    def _install_eager_mirrorless_fix(attn_backend: Any, rank: int, role_label: str) -> bool:
        """Backfill A5 Target & Draft eager mirrorless SWA page table + final KV lens (+n_draft)."""
        if attn_backend is None or getattr(attn_backend, "_tpot41_eager_ml_hooked", False):
            return False
        if (
            getattr(attn_backend, "needs_cpu_seq_lens", True)
            and os.environ.get("SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS", "1") != "0"
        ):
            return False
        orig_init_fm = getattr(attn_backend, "init_forward_metadata", None)
        if orig_init_fm is None:
            return False
        logged_eml = [False]

        def _tpot41_eager_mirrorless_init_fm(self_b, forward_batch):
            orig_init_fm(forward_batch)
            if (
                forward_batch is None
                or getattr(forward_batch, "seq_lens_cpu", None) is not None
                or forward_batch.forward_mode.is_idle()
                or getattr(forward_batch, "ragged_verify_layout", None) is not None
            ):
                return
            fm = getattr(self_b, "forward_metadata", None)
            if fm is None:
                return
            fixed_any = False
            if (
                getattr(self_b, "is_hybrid_swa", False)
                and getattr(fm, "block_tables_swa", None) is None
                and getattr(self_b, "full_to_swa_index_mapping", None) is not None
            ):
                req_to_tok = getattr(self_b, "req_to_token", None)
                if req_to_tok is None and getattr(self_b, "req_to_token_pool", None) is not None:
                    req_to_tok = self_b.req_to_token_pool.req_to_token
                if req_to_tok is not None:
                    full_locs = req_to_tok[forward_batch.req_pool_indices, :: self_b.page_size]
                    fm.block_tables_swa = (
                        (self_b.full_to_swa_index_mapping[full_locs] // self_b.page_size)
                        .to(torch.int32)
                        .contiguous()
                    )
                    fm.swa_page_table = fm.block_tables_swa
                    fixed_any = True
            if (
                forward_batch.forward_mode.is_target_verify()
                and getattr(forward_batch, "spec_info", None) is not None
                and getattr(fm, "seq_lens_cpu_int", None) is None
            ):
                n_draft = int(forward_batch.spec_info.draft_token_num)
                prefix = forward_batch.seq_lens.to(torch.int32)
                fm.actual_seq_lengths_kv = torch.where(prefix > 0, prefix + n_draft, prefix)
                if hasattr(self_b, "_compute_kernel_metadata"):
                    fm.kernel_metadata = self_b._compute_kernel_metadata(forward_batch)
                fixed_any = True
            if fixed_any and hasattr(self_b, "_inject_layer_split_live_pages"):
                self_b._inject_layer_split_live_pages(forward_batch, fm)
            if fixed_any and not logged_eml[0] and rank == 0:
                logged_eml[0] = True
                print(
                    f"[sgl_npu_mega][tpot41] ACTIVE: Eager Mirrorless A5 SWA+KVLen fix "
                    f"({role_label}, bs={int(getattr(forward_batch, 'batch_size', 0))})",
                    flush=True,
                )

        attn_backend.init_forward_metadata = types.MethodType(_tpot41_eager_mirrorless_init_fm, attn_backend)
        attn_backend._tpot41_eager_ml_hooked = True
        return True

    def attach_attn_backend(self, attn_backend: Any) -> bool:
        """Skip dead MQSMLA metadata inside Target graph AND compress bs=1 replay _apply_dsv4_graph_metadata."""
        if os.environ.get("MK_TPOT41_FAST_META", "1") != "1":
            return False
        if attn_backend is None or getattr(attn_backend, "_tpot41_target_meta_hooked", False):
            return False
        orig_fn = getattr(attn_backend, "_dsv41_attention_kernel_metadata", None)
        if orig_fn is None:
            return False

        rt_meta = self

        def _fast_dsv41_attn_kernel_meta(self_b, forward_batch):
            bs = int(getattr(forward_batch, "batch_size", 0))
            mb_ok = (
                getattr(rt_meta, "enable_attn_normal_mb", False)
                and 2 <= bs <= 8
                and not getattr(getattr(self_b, "token_to_kv_pool", None), "uniform_fp8", False)
                and getattr(forward_batch, "ragged_verify_layout", None) is None
                and not (getattr(forward_batch, "actual_forward_mode", None) or forward_batch.forward_mode).is_idle()
            )
            if (
                getattr(self_b, "graph_mode", False)
                and (bs == 1 or mb_ok)
                and forward_batch.forward_mode.is_target_verify()
            ):
                # 40/40 Target layers use tpot41 PA kernels; only keep cmp_topk_length for IndexedAttn.
                for ratio in self_b._dsv41_low_ratios():
                    self_b._dsv41_cmp_topk_length(forward_batch, ratio)
                return {}
            return orig_fn(forward_batch)

        attn_backend._dsv41_attention_kernel_metadata = types.MethodType(
            _fast_dsv41_attn_kernel_meta, attn_backend
        )

        # Stage 6E-2a: Replace ~74 PyTorch/Triton ops (~125 us/step) inside Target Graph's
        # `init_forward_metadata_in_graph` with 1x 1-AIV AscendC kernel + only the consumed QLI/QSLI metadata calls.
        orig_init_in_graph = getattr(attn_backend, "init_forward_metadata_in_graph", None)
        if orig_init_in_graph is not None and self.enable_opt41_verify_in_graph:
            rt_v = self
            logged_vmeta = [False]
            verified_vmeta = [False]

            def _fast_init_forward_metadata_in_graph(self_b, forward_batch):
                fm = self_b.forward_metadata
                fm._tpot41_src_cache = None
                if not getattr(fm, "dsv41_verify_metadata_in_graph", False):
                    return orig_init_in_graph(forward_batch)
                low_ratios = tuple(self_b._dsv41_low_ratios())
                cand_ratio = self_b._dsv41_candidate_ratio()
                page_size = int(self_b.page_size)
                positions = forward_batch.positions.reshape(-1)
                out_loc = forward_batch.out_cache_loc.reshape(-1)
                t_tok = int(positions.numel())
                bt = getattr(fm, "block_tables", None)
                pt1 = getattr(fm, "c1_index_page_table", None)
                pt2 = getattr(fm, "c2_index_page_table", None)
                pos_c1 = getattr(fm, "positions_cmp_padding_c1", None)
                loc_c1 = getattr(fm, "c1_loc", None)
                pos_c2 = getattr(fm, "positions_cmp_padding_c2", None)
                loc_c2 = getattr(fm, "c2_loc", None)
                live_mask = getattr(fm, "dsv41_live_mask_buf", None)
                bs = int(getattr(forward_batch, "batch_size", 0))
                if (
                    1 <= bs <= 8
                    and forward_batch.forward_mode.is_target_verify()
                    and getattr(forward_batch, "ragged_verify_layout", None) is None
                    and t_tok == bs * 6
                    and int(out_loc.numel()) == t_tok
                    and set(low_ratios) == {1, 2}
                    and cand_ratio == 1
                    and page_size == 128
                    and bt is not None
                    and pt1 is not None
                    and pt2 is not None
                    and pos_c1 is not None
                    and loc_c1 is not None
                    and pos_c2 is not None
                    and loc_c2 is not None
                    and int(bt.shape[0]) == bs
                    and int(pt1.shape[0]) == bs
                    and int(pt2.shape[0]) == bs
                    and int(pt1.shape[1]) == int(bt.shape[1]) * 2
                    and int(pt2.shape[1]) == int(bt.shape[1])
                    and fm.actual_seq_lengths_q_pa is not None
                ):
                    tl1 = getattr(fm, "dsv41_cmp_topk_length_c1", None)
                    if tl1 is None or tl1.shape[0] != t_tok:
                        tl1 = torch.empty((t_tok, 1), dtype=torch.int32, device=positions.device)
                        fm.dsv41_cmp_topk_length_c1 = tl1
                    tl2 = getattr(fm, "dsv41_cmp_topk_length_c2", None)
                    if tl2 is None or tl2.shape[0] != t_tok:
                        tl2 = torch.empty((t_tok, 1), dtype=torch.int32, device=positions.device)
                        fm.dsv41_cmp_topk_length_c2 = tl2
                    kv_c1 = rt_v._vmeta_kv_c1[:bs]
                    cmp_c2 = rt_v._vmeta_cmp_c2[:bs]
                    res_c2 = rt_v._vmeta_res_c2[:bs]
                    vis_c1 = rt_v._vmeta_vis_c1[:t_tok]
                    tensors = (
                        positions, out_loc, live_mask, bt, fm.actual_seq_lengths_kv, fm.seqused,
                        pos_c1, loc_c1, tl1, pt1,
                        pos_c2, loc_c2, tl2, pt2,
                        kv_c1, cmp_c2, res_c2, vis_c1,
                    )
                    dflags = 0
                    ptrs = [0] * 18
                    ok = True
                    for idx_t, ten in enumerate(tensors):
                        if ten is None:
                            continue
                        if not ten.is_contiguous():
                            ok = False
                            break
                        if ten.dtype == torch.int64:
                            dflags |= 1 << idx_t
                        elif idx_t == 2 and ten.dtype in (torch.bool, torch.uint8):
                            dflags |= 1 << 16
                        elif ten.dtype != torch.int32:
                            ok = False
                            break
                        ptrs[idx_t] = ten.data_ptr()
                    if ok:
                        from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import _ds41_ops

                        cand_block = int(self_b._dsv41_candidate_block_size)
                        cand_topk_blocks = int(self_b._dsv41_candidate_topk_blocks)
                        index_topk = int(self_b._dsv4_index_topk)
                        cap_c2 = int(pos_c2.shape[0])
                        max_pages = int(bt.shape[1])
                        # W8b-2: For bs > 1 during capture, run 1-AIV replay_meta_batch INSIDE Target Graph
                        # (buffers.req_pool_indices/seq_lens/out_cache_loc are already refreshed by fill_from before replay!)
                        if (
                            bs > 1
                            and torch.npu.is_current_stream_capturing()
                            and rt_v.enable_opt41_meta_batch
                            and os.environ.get("MK_TPOT41_INGRAPH_REPLAY_META", "1") == "1"
                            and getattr(self_b, "is_hybrid_swa", False)
                            and not getattr(fm, "dsv4_explicit_state_block_tables", None)
                            and getattr(forward_batch, "req_pool_indices", None) is not None
                            and getattr(forward_batch, "seq_lens", None) is not None
                        ):
                            full_to_swa_ig = getattr(self_b, "full_to_swa_index_mapping", None)
                            pool_map_ig = getattr(self_b.token_to_kv_pool, "full_to_swa_index_mapping", None)
                            if (
                                full_to_swa_ig is not None
                                and (pool_map_ig is None or pool_map_ig.data_ptr() == full_to_swa_ig.data_ptr())
                            ):
                                n_tok_ig = int(self_b._dsv4_graph_tokens_per_req)
                                max_seq_pages_ig = min(
                                    (int(self_b.req_to_token.shape[1]) + page_size - 1) // page_size,
                                    max_pages,
                                )
                                swa_loc_cap_ig = int(fm.swa_loc.numel())
                                n_loc_ig = min(t_tok, swa_loc_cap_ig)
                                used_ig = _call_opt41_replay_meta_batch(
                                    rt_v.opcmd, rt_v.pa_opt41_meta_batch_fn, rt_v.pa_opt41_meta_batch_ptr, rt_v.device,
                                    bs=bs,
                                    req_to_token=self_b.req_to_token,
                                    req_pool_indices=forward_batch.req_pool_indices[:bs],
                                    full_to_swa_mapping=full_to_swa_ig,
                                    out_cache_loc=out_loc if n_loc_ig > 0 else None,
                                    block_tables=bt if max_pages > 0 else None,
                                    block_tables_swa=fm.block_tables_swa if max_pages > 0 else None,
                                    swa_page_table=fm.swa_page_table if max_pages > 0 else None,
                                    cycle_tbl=getattr(fm, "dsv4_cycle_state_block_table", None),
                                    actual_seq_lengths_kv=fm.actual_seq_lengths_kv,
                                    start_pos=fm.start_pos,
                                    seqused=fm.seqused,
                                    live_mask_buf=live_mask,
                                    swa_loc_out=fm.swa_loc if swa_loc_cap_ig > 0 else None,
                                    seq_lens_dev=forward_batch.seq_lens[:bs],
                                    page_size=page_size,
                                    max_seq_pages=max_seq_pages_ig,
                                    clear_to_pages=max_pages,
                                    n_loc=n_loc_ig,
                                    swa_loc_cap=swa_loc_cap_ig,
                                    n_tok=n_tok_ig,
                                )
                                if used_ig:
                                    fm._tpot41_in_graph_replay_meta = True
                                    if rt_v.rank == 0:
                                        print(
                                            f"[sgl_npu_mega][tpot41] CAPTURED: In-Graph Target Replay FastMeta Batch (bs={bs}, max_pages={max_pages})",
                                            flush=True,
                                        )
                        t_packed = t_tok if bs == 1 else (t_tok | (bs << 16))
                        p18 = (_PTR * 18)(*ptrs)
                        if rt_v.opcmd.enabled:
                            rc = rt_v.opcmd.lib.opcmd_pa_opt41_verify_in_graph_meta(
                                rt_v.pa_opt41_vmeta_ptr, p18,
                                t_packed, cap_c2, page_size, max_pages, index_topk, cand_block, cand_topk_blocks, dflags,
                            )
                        else:
                            stream = int(torch.npu.current_stream(rt_v.device).npu_stream)
                            rc = rt_v.pa_opt41_vmeta_fn(
                                p18, t_packed, cap_c2, page_size, max_pages, index_topk, cand_block, cand_topk_blocks, dflags, stream,
                            )
                        if rc != 0:
                            raise RuntimeError(f"run_pa_opt41_verify_in_graph_meta failed (rc={rc})")

                        ds41 = _ds41_ops()
                        cu_q = fm.actual_seq_lengths_q_pa
                        nh_q = self_b._dsv4_index_n_heads
                        hd = self_b._dsv4_index_head_dim
                        src_layers = tuple(getattr(self_b, "_dsv41_index_source_layers", ()))
                        c_ratios = getattr(self_b, "_dsv4_compress_ratios", ())
                        cand_src = int(getattr(self_b, "_dsv41_candidate_source_layer", -1))
                        need_plain_c1 = any(
                            int(c_ratios[lid]) == 1 and int(lid) != cand_src and (cand_src < 0 or int(lid) < cand_src)
                            for lid in src_layers
                            if 0 <= int(lid) < len(c_ratios)
                        )
                        out_meta = {}
                        out_meta["c2a_qli_metadata"] = ds41.quant_lightning_indexer_metadata_dsl(
                            cu_seqlens_q=cu_q,
                            seqused_q=None,
                            seqused_k=cmp_c2,
                            cmp_residual_k=res_c2,
                            batch_size=bs,
                            num_heads_q=nh_q,
                            num_heads_k=1,
                            head_dim=hd,
                            topk=index_topk,
                            mask_mode=3,
                            cmp_ratio=2,
                            layout_q="TND",
                            layout_k="PA_BBND",
                        )
                        if need_plain_c1:
                            out_meta["c1a_qli_metadata"] = ds41.quant_lightning_indexer_metadata_dsl(
                                cu_seqlens_q=cu_q,
                                seqused_q=None,
                                seqused_k=kv_c1,
                                cmp_residual_k=None,
                                batch_size=bs,
                                num_heads_q=nh_q,
                                num_heads_k=1,
                                head_dim=hd,
                                topk=index_topk,
                                mask_mode=3,
                                cmp_ratio=1,
                                layout_q="TND",
                                layout_k="PA_BBND",
                            )
                        out_meta["c1a_qli_candidate_metadata"] = ds41.quant_lightning_indexer_metadata_dsl(
                            cu_seqlens_q=cu_q,
                            seqused_q=None,
                            seqused_k=kv_c1,
                            cmp_residual_k=None,
                            batch_size=bs,
                            num_heads_q=nh_q,
                            num_heads_k=1,
                            head_dim=hd,
                            topk=index_topk,
                            mask_mode=3,
                            cmp_ratio=1,
                            layout_q="TND",
                            layout_k="PA_BBND",
                            candidate_topk_blocks=cand_topk_blocks,
                            candidate_block_size=cand_block,
                        )
                        if self_b._dsv41_has_candidate_consumers():
                            out_meta["c1a_qsli_metadata"] = ds41.quant_sparse_lightning_indexer_metadata_dsl(
                                candidate_block_length=vis_c1,
                                cu_seqlens_q=cu_q,
                                seqused_q=None,
                                seqused_k=kv_c1,
                                cmp_residual_k=None,
                                batch_size=bs,
                                num_heads_q=nh_q,
                                num_heads_k=1,
                                head_dim=hd,
                                topk=index_topk,
                                quant_mode=1,
                                candidate_block_size=cand_block,
                                mask_mode=3,
                                cmp_ratio=1,
                                layout_q="TND",
                                layout_k="PA_BBND",
                            )
                        for k_m, v_m in out_meta.items():
                            buf_m = fm.kernel_metadata.get(k_m)
                            if buf_m is not None and buf_m.shape == v_m.shape:
                                buf_m.copy_(v_m)
                            else:
                                fm.kernel_metadata[k_m] = v_m

                        if rt_v.enable_opt41_fast_sources:
                            fm._tpot41_src_cache = {
                                "bs": bs,
                                "t_tok": t_tok,
                                "kv_c1": kv_c1,
                                "cmp_c2": cmp_c2,
                                "res_c2": res_c2,
                                "pt_i32": {},
                                "loc_i64": {},
                                "rope": {},
                            }

                        if not logged_vmeta[0] and rt_v.rank == 0:
                            logged_vmeta[0] = True
                            print(
                                f"[sgl_npu_mega][tpot41] ACTIVE: Stage 6E-2a 1-AIV In-Graph VerifyMeta "
                                f"(bs={bs}, T={t_tok}, replaces 74 ops, plain_c1_qli={need_plain_c1})",
                                flush=True,
                            )
                        if (
                            os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                            and not verified_vmeta[0]
                            and not torch.npu.is_current_stream_capturing()
                        ):
                            verified_vmeta[0] = True
                            snaps = {
                                "pos1": pos_c1.clone(), "loc1": loc_c1.clone(), "tl1": tl1.clone(), "pt1": pt1.clone(),
                                "pos2": pos_c2.clone(), "loc2": loc_c2.clone(), "tl2": tl2.clone(), "pt2": pt2.clone(),
                                "qli2": fm.kernel_metadata["c2a_qli_metadata"].clone(),
                                "qlic1": fm.kernel_metadata["c1a_qli_candidate_metadata"].clone(),
                                "qsli1": fm.kernel_metadata["c1a_qsli_metadata"].clone(),
                            }
                            orig_init_in_graph(forward_batch)
                            if rt_v.rank == 0:
                                diffs = {
                                    "pos1": int((snaps["pos1"] != pos_c1).sum().item()),
                                    "loc1": int((snaps["loc1"] != loc_c1).sum().item()),
                                    "tl1": int((snaps["tl1"] != tl1).sum().item()),
                                    "pt1": int((snaps["pt1"] != pt1).sum().item()),
                                    "pos2": int((snaps["pos2"] != pos_c2).sum().item()),
                                    "loc2": int((snaps["loc2"] != loc_c2).sum().item()),
                                    "tl2": int((snaps["tl2"] != tl2).sum().item()),
                                    "pt2": int((snaps["pt2"] != pt2).sum().item()),
                                    "qli2": int((snaps["qli2"] != fm.kernel_metadata["c2a_qli_metadata"]).sum().item()),
                                    "qlic1": int((snaps["qlic1"] != fm.kernel_metadata["c1a_qli_candidate_metadata"]).sum().item()),
                                    "qsli1": int((snaps["qsli1"] != fm.kernel_metadata["c1a_qsli_metadata"]).sum().item()),
                                }
                                print(f"[sgl_npu_mega][s6_parity] OPT41_VERIFY_IN_GRAPH: {diffs}", flush=True)
                        return
                return orig_init_in_graph(forward_batch)

            attn_backend.init_forward_metadata_in_graph = types.MethodType(
                _fast_init_forward_metadata_in_graph, attn_backend
            )

        # Stage 6E-3b: Eliminate redundant FloorDiv/FloorMod/Cast/GatherV2 inside forward_low_ratio_sources
        # for bs=1 T=6 verify graph by reusing 1-AIV VerifyMeta outputs + per-step cached RoPE/page_table/k_norm.
        if (
            self.enable_opt41_fast_sources
            and hasattr(attn_backend, "_low_ratio_compress")
            and hasattr(attn_backend, "_dsv41_index_k_store")
            and hasattr(attn_backend, "_dsv41_index_full_topk")
            and hasattr(attn_backend, "_dsv41_index_qsli_topk")
        ):
            orig_lr_compress = attn_backend._low_ratio_compress
            orig_idx_k_store = attn_backend._dsv41_index_k_store
            orig_idx_full = attn_backend._dsv41_index_full_topk
            orig_idx_qsli = attn_backend._dsv41_index_qsli_topk
            rt_s = self
            logged_fast_src = [False]

            def _get_cached_rope(cache, layer, ratio, positions, kv_dtype):
                from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
                freqs_cis = layer.freqs_cis
                key = (id(freqs_cis), ratio)
                entry = cache["rope"].get(key)
                if entry is None:
                    table = Dsv4NpuRoPE.for_freqs(freqs_cis, getattr(layer, "rotary_emb", None))
                    cos_f32, sin_f32 = table.get_cos_sin(
                        positions, torch.float32, view_4d=False, allow_build=False, cache_dtype=torch.float32
                    )
                    rope_dim = cos_f32.shape[-1]
                    cos_4d = cos_f32.view(-1, 1, 1, rope_dim).to(kv_dtype)
                    sin_4d = sin_f32.view(-1, 1, 1, rope_dim).to(kv_dtype)
                    entry = (cos_f32, sin_f32, cos_4d, sin_4d, rope_dim)
                    cache["rope"][key] = entry
                return entry

            def _fast_low_ratio_compress(self_b, layer, x, pos, forward_batch):
                fm = self_b.forward_metadata
                cache = getattr(fm, "_tpot41_src_cache", None)
                bs = int(getattr(forward_batch, "batch_size", 0))
                if (
                    cache is None
                    or bs != cache.get("bs", 0)
                    or not forward_batch.forward_mode.is_target_verify()
                    or int(x.shape[0]) != cache.get("t_tok", 0)
                ):
                    return orig_lr_compress(layer, x, pos, forward_batch)
                from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import _ds41_ops, is_npu_arch35
                from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
                from sgl_kernel_npu.operators import norm as npu_norm_ops

                if not is_npu_arch35():
                    return orig_lr_compress(layer, x, pos, forward_batch)
                ratio = layer.compress_ratio
                compressor = layer.compressor
                if ratio == 1:
                    kv, _ = compressor.project(x)
                else:
                    state_pool = self_b.token_to_kv_pool._get_state_pool(layer.layer_id, False)
                    kv = _ds41_ops().compressor(
                        x=x.view(-1, x.shape[-1]),
                        wkv=compressor.wkv.weight,
                        wgate=compressor.wgate.weight,
                        seqused=fm.seqused,
                        start_pos=fm.start_pos,
                        cmp_ratio=ratio,
                        cu_seqlens=fm.actual_seq_lengths_q_pa,
                        state_cache=state_pool.state_cache_3d,
                        state_block_table=fm.dsv4_cycle_state_block_table,
                    )
                out_dim = kv.shape[-1]
                positions_cmp = getattr(fm, f"positions_cmp_padding_c{ratio}")
                slot = getattr(fm, f"c{ratio}_loc")
                t_cmp = int(kv.shape[0])
                indexer = getattr(layer, "indexer", None)
                if (
                    rt_s.enable_fused_lr_k_epi
                    and out_dim == 512
                    and 1 <= t_cmp <= 64
                    and layer.layer_id in rt_s.pa_attn_layers
                    and indexer is not None
                    and kv.dtype == torch.bfloat16
                    and kv.is_contiguous()
                    and (kv.data_ptr() & 31) == 0
                    and compressor.norm.weight.dtype == torch.bfloat16
                    and compressor.norm.weight.is_contiguous()
                    and (compressor.norm.weight.data_ptr() & 31) == 0
                    and positions_cmp.dtype == torch.int64
                    and positions_cmp.is_contiguous()
                    and (positions_cmp.data_ptr() & 31) == 0
                    and int(positions_cmp.numel()) >= t_cmp
                    and slot.dtype in (torch.int32, torch.int64)
                    and slot.is_contiguous()
                    and (slot.data_ptr() & 31) == 0
                    and int(slot.numel()) == t_cmp
                ):
                    wk_w = indexer.wk.weight
                    knorm_f32 = getattr(indexer, "_tpot41_knorm_f32", None)
                    if knorm_f32 is None and not torch.npu.is_current_stream_capturing():
                        knorm_f32 = indexer.k_norm.weight.data.to(torch.float32).contiguous()
                        indexer._tpot41_knorm_f32 = knorm_f32
                    pool = self_b.token_to_kv_pool
                    cmp_buf = pool.get_compress_buffer(layer.layer_id)
                    idx_k = pool.get_index_k(layer.layer_id)
                    idx_sc = pool.get_index_scale(layer.layer_id)
                    idx_ent = rt_s.idx_q_layers.get(layer.layer_id)
                    rtbl = idx_ent["table"] if idx_ent is not None else rt_s.pa_attn_layers[layer.layer_id]["table"]
                    if (
                        knorm_f32 is not None
                        and knorm_f32.dtype == torch.float32
                        and knorm_f32.is_contiguous()
                        and int(knorm_f32.numel()) == 128
                        and (knorm_f32.data_ptr() & 31) == 0
                        and wk_w.dtype == torch.bfloat16
                        and wk_w.is_contiguous()
                        and tuple(wk_w.shape) == (128, 512)
                        and (wk_w.data_ptr() & 31) == 0
                        and cmp_buf is not None
                        and idx_k is not None
                        and idx_sc is not None
                    ):
                        cmp_u8 = cmp_buf.view(torch.uint8)
                        idx_k_u8 = idx_k.view(torch.uint8)
                        idx_sc_u8 = idx_sc.view(torch.uint8)
                        if (
                            int(cmp_u8.shape[-1]) == 320
                            and cmp_u8.is_contiguous()
                            and (cmp_u8.data_ptr() & 31) == 0
                            and idx_k_u8.is_contiguous()
                            and (idx_k_u8.data_ptr() & 31) == 0
                            and idx_sc_u8.is_contiguous()
                            and (idx_k_u8.numel() % 64) == 0
                            and (idx_sc_u8.numel() % 4) == 0
                        ):
                            max_cmp_slots = int(cmp_u8.numel() // 320)
                            max_idx_slots = min(int(idx_k_u8.numel() // 64), int(idx_sc_u8.numel() // 4))
                            loc_is_i64 = 1 if slot.dtype == torch.int64 else 0
                            p11 = (_PTR * 11)(
                                kv.data_ptr(),
                                compressor.norm.weight.data_ptr(),
                                rtbl.data_ptr(),
                                positions_cmp.data_ptr(),
                                slot.data_ptr(),
                                wk_w.data_ptr(),
                                knorm_f32.data_ptr(),
                                rt_s.lr_k_ws.data_ptr(),
                                cmp_u8.data_ptr(),
                                idx_k_u8.data_ptr(),
                                idx_sc_u8.data_ptr(),
                            )
                            if rt_s.opcmd.enabled:
                                rt_s._opcmd_keep.extend((kv, positions_cmp, slot, cmp_u8, idx_k_u8, idx_sc_u8))
                                rc = rt_s.opcmd.lib.opcmd_low_ratio_k_epilogue_mb(
                                    rt_s.lr_k_ptr, p11, t_cmp, max_cmp_slots, max_idx_slots,
                                    float(compressor.norm.eps), float(indexer.k_norm.eps), loc_is_i64,
                                )
                            else:
                                stream = int(torch.npu.current_stream(rt_s.device).npu_stream)
                                rc = rt_s.lr_k_fn(
                                    p11, t_cmp, max_cmp_slots, max_idx_slots,
                                    float(compressor.norm.eps), float(indexer.k_norm.eps), loc_is_i64, _PTR(stream),
                                )
                            if rc != 0:
                                raise RuntimeError(f"liblow_ratio_k_mb.so run_low_ratio_k_epilogue_mb failed (rc={rc})")
                            if not getattr(rt_s, "_lr_k_epi_logged", False) and rt_s.rank == 0:
                                rt_s._lr_k_epi_logged = True
                                print(
                                    f"[sgl_npu_mega][tpot41] ACTIVE: Fused Low-Ratio K-Epilogue "
                                    f"(liblow_ratio_k_mb.so, L{layer.layer_id} c{ratio} t_cmp={t_cmp})",
                                    flush=True,
                                )
                            return _LR_K_FUSED_SENTINEL
                kv = npu_norm_ops.rms_norm(kv, compressor.norm.weight, compressor.norm.eps)[0]
                latent = kv.clone()
                _, _, cos_4d, sin_4d, rope_dim = _get_cached_rope(cache, layer, ratio, positions_cmp, kv.dtype)
                Dsv4NpuRoPE.apply_rotary_mul_inplace(
                    kv.view(-1, 1, out_dim), None, cos_4d, sin_4d, qk_nope_dim=out_dim - rope_dim
                )
                self_b.token_to_kv_pool.set_compress_buffer(layer.layer_id, slot, kv, None, False)
                return latent

            def _fast_dsv41_index_k_store(self_b, layer, latent):
                if latent is _LR_K_FUSED_SENTINEL:
                    return
                fm = self_b.forward_metadata
                cache = getattr(fm, "_tpot41_src_cache", None)
                if cache is None or latent is None:
                    return orig_idx_k_store(layer, latent)
                ratio = layer.compress_ratio
                cache_index = getattr(fm, f"c{ratio}_loc", None)
                if cache_index is None or int(latent.shape[0]) != int(cache_index.shape[0]):
                    return orig_idx_k_store(layer, latent)
                from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import _ds41_ops, is_npu_arch35
                from sgl_kernel_npu.operators import data_move as npu_data_move_ops
                import torch_npu

                if not is_npu_arch35():
                    return orig_idx_k_store(layer, latent)
                indexer = layer.indexer
                pool = self_b.token_to_kv_pool
                positions_cmp = getattr(fm, f"positions_cmp_padding_c{ratio}")
                cos_f32, sin_f32, _, _, _ = _get_cached_rope(cache, layer, ratio, positions_cmp, latent.dtype)
                knorm_f32 = getattr(indexer, "_tpot41_knorm_f32", None)
                if knorm_f32 is None:
                    knorm_f32 = indexer.k_norm.weight.to(torch.float32)
                    if not torch.npu.is_current_stream_capturing():
                        indexer._tpot41_knorm_f32 = knorm_f32
                wk_nz = getattr(indexer, "_tpot41_wk_nz", None)
                if wk_nz is None:
                    wk_nz = npu_data_move_ops.format_cast(indexer.wk.weight, torch_npu.Format.FRACTAL_NZ)
                    if not torch.npu.is_current_stream_capturing():
                        indexer._tpot41_wk_nz = wk_nz
                loc_i64 = cache_index if cache_index.dtype == torch.int64 else cache["loc_i64"].get(ratio)
                if loc_i64 is None:
                    loc_i64 = cache_index.to(torch.int64)
                    cache["loc_i64"][ratio] = loc_i64
                _ds41_ops().indexer_prologue_k_dsl(
                    latent=latent.reshape(-1, latent.shape[-1]),
                    wk=wk_nz,
                    norm_weight=knorm_f32,
                    rope_sin=sin_f32,
                    rope_cos=cos_f32,
                    cache_index=loc_i64,
                    norm_eps=indexer.k_norm.eps,
                    k_cache=pool.get_index_k(layer.layer_id),
                    k_scale_cache=pool.get_index_scale(layer.layer_id),
                    storage_mode=0,
                )

            def _fast_dsv41_index_full_topk(self_b, layer, x, q_lora, pos, forward_batch, *, candidate: bool = False):
                fm = self_b.forward_metadata
                cache = getattr(fm, "_tpot41_src_cache", None)
                bs = int(getattr(forward_batch, "batch_size", 0))
                t = int(q_lora.shape[0])
                if (
                    cache is None
                    or bs != cache.get("bs", 0)
                    or not forward_batch.forward_mode.is_target_verify()
                    or t != cache.get("t_tok", 0)
                ):
                    return orig_idx_full(layer, x, q_lora, pos, forward_batch, candidate=candidate)
                from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import _ds41_ops, is_npu_arch35

                if not is_npu_arch35():
                    return orig_idx_full(layer, x, q_lora, pos, forward_batch, candidate=candidate)
                indexer = layer.indexer
                ratio = layer.compress_ratio
                pool = self_b.token_to_kv_pool
                packed_dim = indexer.index_head_dim // 2
                q_packed, descale_q, w = self_b._dsv41_index_q(layer, x, q_lora, pos)
                k = pool.get_index_k(layer.layer_id)
                k_scale = pool.get_index_scale(layer.layer_id)
                pages, page_rows = k.shape[0], k.shape[1]
                k = k.view(pages, page_rows, 1, packed_dim)
                descale_k = k_scale.view(torch.uint8).view(pages, page_rows, 1, 2, 2)
                page_table = getattr(fm, f"c{ratio}_index_page_table")
                bt_i32 = page_table if page_table.dtype == torch.int32 else cache["pt_i32"].get(ratio)
                if bt_i32 is None:
                    bt_i32 = page_table.to(torch.int32)
                    cache["pt_i32"][ratio] = bt_i32
                seqused_k = cache["kv_c1"] if ratio == 1 else cache["cmp_c2"]
                cmp_res_k = None if ratio == 1 else cache["res_c2"]
                topk = self_b._dsv4_index_topk
                key = f"c{ratio}a_qli_candidate_metadata" if candidate else f"c{ratio}a_qli_metadata"
                metadata = fm.kernel_metadata[key]
                result = _ds41_ops().quant_lightning_indexer_dsl(
                    q=q_packed,
                    k=k,
                    w=w,
                    descale_q=descale_q,
                    descale_k=descale_k,
                    cu_seqlens_q=fm.actual_seq_lengths_q_pa,
                    cu_seqlens_k=None,
                    seqused_q=None,
                    seqused_k=seqused_k,
                    cmp_residual_k=cmp_res_k,
                    block_table=bt_i32,
                    output_idx_offset=None,
                    metadata=metadata,
                    topk=topk,
                    quant_mode=1,
                    max_seqlen_q=-1,
                    mask_mode=3,
                    cmp_ratio=ratio,
                    layout_q="TND",
                    layout_k="PA_BBND",
                    return_value=False,
                    candidate_topk_blocks=indexer.candidate_topk_blocks if candidate else -1,
                    candidate_block_size=indexer.candidate_block_size if candidate else -1,
                )
                indices, _, candidate_indices, candidate_lengths = result
                scored = indices.view(t, topk)
                if scored.dtype != torch.int32:
                    scored = scored.to(torch.int32)
                if not logged_fast_src[0] and rt_s.rank == 0:
                    logged_fast_src[0] = True
                    print(
                        "[sgl_npu_mega][tpot41] ACTIVE: Stage 6E-3b Fast Low-Ratio Sources "
                        "(cached RoPE + k_norm_f32 + 1-AIV seqused_k/cmp_res/pt_i32)",
                        flush=True,
                    )
                if not candidate:
                    return scored, None
                return scored, (candidate_indices, candidate_lengths)

            def _fast_dsv41_index_qsli_topk(self_b, layer, x, q_lora, pos, forward_batch):
                fm = self_b.forward_metadata
                cache = getattr(fm, "_tpot41_src_cache", None)
                bs = int(getattr(forward_batch, "batch_size", 0))
                t = int(q_lora.shape[0])
                if (
                    cache is None
                    or bs != cache.get("bs", 0)
                    or not forward_batch.forward_mode.is_target_verify()
                    or t != cache.get("t_tok", 0)
                ):
                    return orig_idx_qsli(layer, x, q_lora, pos, forward_batch)
                from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import _ds41_ops, is_npu_arch35

                if not is_npu_arch35():
                    return orig_idx_qsli(layer, x, q_lora, pos, forward_batch)
                indexer = layer.indexer
                ratio = layer.compress_ratio
                candidate_indices, candidate_lengths = fm.dsv41_candidate_blocks
                q_packed, descale_q, w = self_b._dsv41_index_q(layer, x, q_lora, pos)
                page_table = getattr(fm, f"c{ratio}_index_page_table")
                bt_i32 = page_table if page_table.dtype == torch.int32 else cache["pt_i32"].get(ratio)
                if bt_i32 is None:
                    bt_i32 = page_table.to(torch.int32)
                    cache["pt_i32"][ratio] = bt_i32
                seqused_k = cache["kv_c1"] if ratio == 1 else cache["cmp_c2"]
                metadata = fm.kernel_metadata[f"c{ratio}a_qsli_metadata"]
                topk = self_b._dsv4_index_topk
                pool = self_b.token_to_kv_pool
                indices, _ = _ds41_ops().quant_sparse_lightning_indexer_dsl(
                    q=q_packed,
                    k=pool.get_index_k(layer.layer_id),
                    descale_k=pool.get_index_scale(layer.layer_id),
                    w=w,
                    descale_q=descale_q,
                    candidate_block_indices=candidate_indices,
                    candidate_block_length=candidate_lengths,
                    cu_seqlens_q=fm.actual_seq_lengths_q_pa,
                    cu_seqlens_k=None,
                    seqused_q=None,
                    seqused_k=seqused_k,
                    cmp_residual_k=None,
                    block_table=bt_i32,
                    output_idx_offset=None,
                    metadata=metadata,
                    topk=topk,
                    candidate_block_size=indexer.candidate_block_size,
                    quant_mode=1,
                    max_seqlen_q=-1,
                    mask_mode=3,
                    cmp_ratio=ratio,
                    layout_q="TND",
                    layout_k="PA_BBND",
                    return_value=False,
                )
                scored = indices.view(t, topk)
                if scored.dtype != torch.int32:
                    scored = scored.to(torch.int32)
                return scored

            attn_backend._low_ratio_compress = types.MethodType(_fast_low_ratio_compress, attn_backend)
            attn_backend._dsv41_index_k_store = types.MethodType(_fast_dsv41_index_k_store, attn_backend)
            attn_backend._dsv41_index_full_topk = types.MethodType(_fast_dsv41_index_full_topk, attn_backend)
            attn_backend._dsv41_index_qsli_topk = types.MethodType(_fast_dsv41_index_qsli_topk, attn_backend)

        # Target out-of-graph FastMeta: collapse ~25-30 replay metadata ops + 3 full-width .fill_(0)
        # + duplicate swa_page_table copy down to ~6 minimal ops on bs=1 non-idle verify replay.
        orig_apply = getattr(attn_backend, "_apply_dsv4_graph_metadata", None)
        use_target_replay_fast = (
            orig_apply is not None
            and os.environ.get("MK_TPOT41_TARGET_REPLAY_FAST_META", "1") == "1"
        )
        if use_target_replay_fast:
            rt = self
            last_const_state: list[tuple[int, int] | None] = [None]
            logged_replay_fast = [False]
            opt41_verified = [False]
            prof_step_en = os.environ.get("MK_TPOT41_PROF_STEP", "0") == "1"
            prof_meta_us = [0.0, 0]

            def _fast_target_apply_meta(self_b, *, metadata_key, forward_batch, in_capture):
                rt._pa_step_cache = None
                bs = int(getattr(forward_batch, "batch_size", 0))
                if (
                    not in_capture
                    and not getattr(self_b, "is_draft_worker", False)
                    and getattr(self_b, "is_hybrid_swa", False)
                    and 1 <= bs <= 64
                    and forward_batch.forward_mode.is_target_verify()
                    and getattr(forward_batch, "ragged_verify_layout", None) is None
                    and not (
                        getattr(forward_batch, "actual_forward_mode", None)
                        or forward_batch.forward_mode
                    ).is_idle()
                    and metadata_key in self_b.graph_metadata
                ):
                    metadata = self_b.graph_metadata[metadata_key]
                    if bs > 1:
                        last_const_state[0] = None
                        if (
                            getattr(metadata, "_tpot41_in_graph_replay_meta", False)
                            and (
                                os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") != "1"
                                or getattr(rt, "_opt41_mb_meta_verified", False)
                            )
                        ):
                            seq_lens_cpu = forward_batch.seq_lens_cpu
                            if seq_lens_cpu is not None:
                                n_tok = int(self_b._dsv4_graph_tokens_per_req)
                                sl_c = seq_lens_cpu[:bs].to(torch.int32)
                                fin_c = torch.where(sl_c > 0, sl_c + n_tok, sl_c)
                                metadata.seq_lens_cpu_int = self_b._seq_lens_cpu_int_view(bs)
                                metadata.seq_lens_cpu_int.copy_(fin_c)
                            self_b.forward_metadata = metadata
                            self_b.graph_mode = True
                            if not getattr(rt, "_mb_replay_meta_ig_logged", False) and rt.rank == 0:
                                rt._mb_replay_meta_ig_logged = True
                                print(
                                    f"[sgl_npu_mega][tpot41] ACTIVE: Zero-Launch Target Replay FastMeta (runs inside Target Graph, bs={bs})",
                                    flush=True,
                                )
                            return
                        seq_lens_dev = getattr(forward_batch, "seq_lens", None)
                        full_to_swa = getattr(self_b, "full_to_swa_index_mapping", None)
                        pool_map = getattr(self_b.token_to_kv_pool, "full_to_swa_index_mapping", None)
                        if (
                            rt.enable_opt41_meta_batch
                            and getattr(metadata, "dsv41_verify_metadata_in_graph", False)
                            and not getattr(metadata, "dsv4_explicit_state_block_tables", None)
                            and seq_lens_dev is not None
                            and full_to_swa is not None
                            and (pool_map is None or pool_map.data_ptr() == full_to_swa.data_ptr())
                        ):
                            n_tok = int(self_b._dsv4_graph_tokens_per_req)
                            page_size = int(self_b.page_size)
                            table_cap_pages = int(metadata.block_tables.shape[1])
                            seq_lens_cpu = forward_batch.seq_lens_cpu
                            if seq_lens_cpu is not None:
                                max_len = min(
                                    int(seq_lens_cpu[:bs].max().item()) + int(self_b.speculative_num_draft_tokens),
                                    int(self_b.req_to_token.shape[1]),
                                )
                            else:
                                hint = getattr(forward_batch, "max_seq_len_host", None)
                                max_len = (
                                    min(int(hint) + page_size, int(self_b.req_to_token.shape[1]))
                                    if hint
                                    else int(self_b.req_to_token.shape[1])
                                )
                            max_seq_pages = min((max_len + page_size - 1) // page_size, table_cap_pages)
                            out_loc = forward_batch.out_cache_loc
                            swa_loc_cap = int(metadata.swa_loc.numel())
                            n_loc = min(int(out_loc.numel()), swa_loc_cap)
                            cycle_tbl = getattr(metadata, "dsv4_cycle_state_block_table", None)
                            mask_buf = getattr(metadata, "dsv41_live_mask_buf", None)
                            used_mb = _call_opt41_replay_meta_batch(
                                rt.opcmd, rt.pa_opt41_meta_batch_fn, rt.pa_opt41_meta_batch_ptr, rt.device,
                                bs=bs,
                                req_to_token=self_b.req_to_token,
                                req_pool_indices=forward_batch.req_pool_indices[:bs],
                                full_to_swa_mapping=full_to_swa,
                                out_cache_loc=out_loc if n_loc > 0 else None,
                                block_tables=metadata.block_tables if table_cap_pages > 0 else None,
                                block_tables_swa=metadata.block_tables_swa if table_cap_pages > 0 else None,
                                swa_page_table=metadata.swa_page_table if table_cap_pages > 0 else None,
                                cycle_tbl=cycle_tbl,
                                actual_seq_lengths_kv=metadata.actual_seq_lengths_kv,
                                start_pos=metadata.start_pos,
                                seqused=metadata.seqused,
                                live_mask_buf=mask_buf,
                                swa_loc_out=metadata.swa_loc if swa_loc_cap > 0 else None,
                                seq_lens_dev=seq_lens_dev[:bs],
                                page_size=page_size,
                                max_seq_pages=max_seq_pages,
                                clear_to_pages=table_cap_pages,
                                n_loc=n_loc,
                                swa_loc_cap=swa_loc_cap,
                                n_tok=n_tok,
                            )
                            if used_mb:
                                if seq_lens_cpu is not None:
                                    sl_c = seq_lens_cpu[:bs].to(torch.int32)
                                    fin_c = torch.where(sl_c > 0, sl_c + n_tok, sl_c)
                                    metadata.seq_lens_cpu_int = self_b._seq_lens_cpu_int_view(bs)
                                    metadata.seq_lens_cpu_int.copy_(fin_c)
                                if (
                                    os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                                    and not getattr(rt, "_opt41_mb_meta_verified", False)
                                ):
                                    rt._opt41_mb_meta_verified = True
                                    snaps = {
                                        "bt": metadata.block_tables[:bs, :table_cap_pages].clone(),
                                        "bts": metadata.block_tables_swa[:bs, :table_cap_pages].clone(),
                                        "spt": metadata.swa_page_table[:bs, :table_cap_pages].clone(),
                                        "sl": metadata.swa_loc[:swa_loc_cap].clone(),
                                        "act": metadata.actual_seq_lengths_kv[:bs].clone(),
                                        "sp": metadata.start_pos[:bs].clone(),
                                        "su": metadata.seqused[:bs].clone(),
                                        "lm": mask_buf[: bs * n_tok].clone() if mask_buf is not None else None,
                                    }
                                    orig_apply(metadata_key=metadata_key, forward_batch=forward_batch, in_capture=in_capture)
                                    if rt.rank == 0:
                                        d_sl = int((snaps["sl"] != metadata.swa_loc[:swa_loc_cap]).sum().item())
                                        d_act = int((snaps["act"] != metadata.actual_seq_lengths_kv[:bs]).sum().item())
                                        d_sp = int((snaps["sp"] != metadata.start_pos[:bs]).sum().item())
                                        d_su = int((snaps["su"] != metadata.seqused[:bs]).sum().item())
                                        d_lm = int((snaps["lm"] != mask_buf[: bs * n_tok]).sum().item()) if mask_buf is not None else 0
                                        d_bt = d_bts = d_spt = 0
                                        sl_list = [int(x) for x in seq_lens_dev[:bs].tolist()]
                                        for bi, lv in enumerate(sl_list):
                                            pc = min((lv + n_tok + page_size - 1) // page_size, table_cap_pages) if lv > 0 else 0
                                            if pc > 0:
                                                d_bt += int((snaps["bt"][bi, :pc] != metadata.block_tables[bi, :pc]).sum().item())
                                                d_bts += int((snaps["bts"][bi, :pc] != metadata.block_tables_swa[bi, :pc]).sum().item())
                                                d_spt += int((snaps["spt"][bi, :pc] != metadata.swa_page_table[bi, :pc]).sum().item())
                                        print(
                                            f"[sgl_npu_mega][s6_parity] OPT41_TARGET_META_BATCH (bs={bs}, n_loc={n_loc}/{swa_loc_cap}): "
                                            f"bt={d_bt} bts={d_bts} spt={d_spt} swa_loc={d_sl} act={d_act} sp={d_sp} su={d_su} lm={d_lm}",
                                            flush=True,
                                        )
                                self_b.forward_metadata = metadata
                                self_b.graph_mode = True
                                if not getattr(rt, "_mb_replay_meta_logged", False) and rt.rank == 0:
                                    rt._mb_replay_meta_logged = True
                                    print(
                                        f"[sgl_npu_mega][tpot41] ACTIVE: Target Replay FastMeta Batch (1-AIV OPT-41B, bs={bs}, n_tok={n_tok})",
                                        flush=True,
                                    )
                                return
                        return orig_apply(
                            metadata_key=metadata_key,
                            forward_batch=forward_batch,
                            in_capture=in_capture,
                        )

                    seq_lens_cpu = forward_batch.seq_lens_cpu
                    mirrorless_ok = (
                        seq_lens_cpu is None
                        and rt.enable_opt41_mirrorless_meta
                        and forward_batch.seq_lens is not None
                    )
                    if (
                        getattr(metadata, "dsv41_verify_metadata_in_graph", False)
                        and (seq_lens_cpu is not None or mirrorless_ok)
                        and not getattr(metadata, "dsv4_explicit_state_block_tables", None)
                    ):
                        t0 = time.perf_counter() if (prof_step_en and rt.rank == 0) else 0.0
                        n_tok = int(self_b._dsv4_graph_tokens_per_req)
                        page_size = int(self_b.page_size)
                        req_idx = forward_batch.req_pool_indices[:1]
                        cycle_tbl = getattr(metadata, "dsv4_cycle_state_block_table", None)
                        mask_buf = getattr(metadata, "dsv41_live_mask_buf", None)
                        out_loc = forward_batch.out_cache_loc
                        n_loc = min(int(out_loc.numel()), int(metadata.swa_loc.numel()))
                        full_to_swa = getattr(self_b, "full_to_swa_index_mapping", None)
                        pool_map = getattr(self_b.token_to_kv_pool, "full_to_swa_index_mapping", None)
                        table_cap_pages = int(metadata.block_tables.shape[1])

                        if mirrorless_ok:
                            if (
                                full_to_swa is not None
                                and (pool_map is None or pool_map.data_ptr() == full_to_swa.data_ptr())
                            ):
                                max_seq_pages = min(
                                    (int(self_b.req_to_token.shape[1]) + page_size - 1) // page_size,
                                    table_cap_pages,
                                )
                                used_ml = _call_opt41_replay_meta(
                                    rt.opcmd, rt.pa_opt41_meta_fn, rt.pa_opt41_meta_ptr, rt.device,
                                    req_to_token=self_b.req_to_token,
                                    req_pool_indices=req_idx,
                                    full_to_swa_mapping=full_to_swa,
                                    out_cache_loc=out_loc if n_loc > 0 else None,
                                    block_tables=metadata.block_tables if table_cap_pages > 0 else None,
                                    block_tables_swa=metadata.block_tables_swa if table_cap_pages > 0 else None,
                                    swa_page_table=metadata.swa_page_table if table_cap_pages > 0 else None,
                                    cycle_tbl=cycle_tbl,
                                    actual_seq_lengths_kv=metadata.actual_seq_lengths_kv,
                                    start_pos=metadata.start_pos,
                                    seqused=metadata.seqused,
                                    live_mask_buf=mask_buf,
                                    swa_loc_out=metadata.swa_loc if n_loc > 0 else None,
                                    page_size=page_size,
                                    max_seq_pages=max_seq_pages,
                                    clear_to_pages=table_cap_pages,
                                    n_loc=n_loc,
                                    seqused_val=n_tok,
                                    seq_lens_dev=forward_batch.seq_lens,
                                )
                                if used_ml:
                                    last_const_state[0] = None
                                    if (
                                        os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                                        and not opt41_verified[0]
                                    ):
                                        opt41_verified[0] = True
                                        live_now = int(forward_batch.seq_lens[0].item())
                                        pages_chk = min((live_now + n_tok + page_size - 1) // page_size, max_seq_pages) if live_now > 0 else 0
                                        snaps = {
                                            "bt": metadata.block_tables[:1, :table_cap_pages].clone() if table_cap_pages > 0 else None,
                                            "bts": metadata.block_tables_swa[:1, :table_cap_pages].clone() if table_cap_pages > 0 else None,
                                            "spt": metadata.swa_page_table[:1, :table_cap_pages].clone() if table_cap_pages > 0 else None,
                                            "sl": metadata.swa_loc[:n_loc].clone() if n_loc > 0 else None,
                                            "act": metadata.actual_seq_lengths_kv.clone(),
                                            "sp": metadata.start_pos.clone(),
                                            "su": metadata.seqused.clone(),
                                            "lm": mask_buf.clone() if mask_buf is not None else None,
                                        }
                                        orig_apply(metadata_key=metadata_key, forward_batch=forward_batch, in_capture=in_capture)
                                        if rt.rank == 0:
                                            d_bt = int((snaps["bt"][:, :pages_chk] != metadata.block_tables[:1, :pages_chk]).sum().item()) if pages_chk > 0 else 0
                                            d_bts = int((snaps["bts"][:, :pages_chk] != metadata.block_tables_swa[:1, :pages_chk]).sum().item()) if pages_chk > 0 else 0
                                            d_spt = int((snaps["spt"][:, :pages_chk] != metadata.swa_page_table[:1, :pages_chk]).sum().item()) if pages_chk > 0 else 0
                                            tail_nz = (
                                                int((snaps["bt"][:, pages_chk:] != 0).sum().item())
                                                + int((snaps["bts"][:, pages_chk:] != 0).sum().item())
                                                + int((snaps["spt"][:, pages_chk:] != 0).sum().item())
                                            ) if table_cap_pages > pages_chk else 0
                                            d_sl = int((snaps["sl"] != metadata.swa_loc[:n_loc]).sum().item()) if n_loc > 0 else 0
                                            d_act = int((snaps["act"] != metadata.actual_seq_lengths_kv).sum().item())
                                            d_sp = int((snaps["sp"] != metadata.start_pos).sum().item())
                                            d_su = int((snaps["su"] != metadata.seqused).sum().item())
                                            d_lm = int((snaps["lm"] != mask_buf).sum().item()) if mask_buf is not None else 0
                                            print(
                                                f"[sgl_npu_mega][s6_parity] OPT41_TARGET_META_MIRRORLESS (pages={pages_chk}/{table_cap_pages}, n_loc={n_loc}): "
                                                f"bt={d_bt} bts={d_bts} spt={d_spt} tail_nz={tail_nz} swa_loc={d_sl} act={d_act} sp={d_sp} su={d_su} lm={d_lm}",
                                                flush=True,
                                            )
                                    self_b.forward_metadata = metadata
                                    self_b.graph_mode = True
                                    if not logged_replay_fast[0] and rt.rank == 0:
                                        logged_replay_fast[0] = True
                                        print(
                                            f"[sgl_npu_mega][tpot41] ACTIVE: Target Replay FastMeta (1-AIV OPT-41B Mirrorless, bs=1, n_tok={n_tok})",
                                            flush=True,
                                        )
                                    return
                            last_const_state[0] = None
                            return orig_apply(metadata_key=metadata_key, forward_batch=forward_batch, in_capture=in_capture)

                        live_len = int(seq_lens_cpu[0].item())
                        final_len = live_len + n_tok if live_len > 0 else 0
                        max_len = min(
                            live_len + int(self_b.speculative_num_draft_tokens),
                            int(self_b.req_to_token.shape[1]),
                        )
                        max_seq_pages = min(
                            (max_len + page_size - 1) // page_size,
                            table_cap_pages,
                        )
                        seqused_val = n_tok if live_len > 0 else 0
                        mask_val = 1 if final_len > n_tok else 0
                        cur_state = (seqused_val, mask_val)
                        update_const = last_const_state[0] != cur_state

                        used_opt41 = False
                        if (
                            rt.enable_opt41_meta
                            and full_to_swa is not None
                            and (pool_map is None or pool_map.data_ptr() == full_to_swa.data_ptr())
                        ):
                            used_opt41 = _call_opt41_replay_meta(
                                rt.opcmd, rt.pa_opt41_meta_fn, rt.pa_opt41_meta_ptr, rt.device,
                                req_to_token=self_b.req_to_token,
                                req_pool_indices=req_idx,
                                full_to_swa_mapping=full_to_swa,
                                out_cache_loc=out_loc if n_loc > 0 else None,
                                block_tables=metadata.block_tables if table_cap_pages > 0 else None,
                                block_tables_swa=metadata.block_tables_swa if table_cap_pages > 0 else None,
                                swa_page_table=metadata.swa_page_table if table_cap_pages > 0 else None,
                                cycle_tbl=cycle_tbl,
                                actual_seq_lengths_kv=metadata.actual_seq_lengths_kv,
                                start_pos=metadata.start_pos,
                                seqused=metadata.seqused if update_const else None,
                                live_mask_buf=mask_buf if (update_const and mask_buf is not None) else None,
                                swa_loc_out=metadata.swa_loc if n_loc > 0 else None,
                                page_size=page_size,
                                max_seq_pages=max_seq_pages,
                                clear_to_pages=table_cap_pages,
                                n_loc=n_loc,
                                final_len_val=final_len if final_len > 0 else 1,
                                live_len_val=live_len,
                                seqused_val=seqused_val,
                                mask_val=mask_val,
                            )
                            if used_opt41:
                                if update_const:
                                    last_const_state[0] = cur_state
                                if (
                                    os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                                    and not opt41_verified[0]
                                ):
                                    opt41_verified[0] = True
                                    bt_k = metadata.block_tables[:1, :max_seq_pages].clone() if max_seq_pages > 0 else None
                                    bts_k = metadata.block_tables_swa[:1, :max_seq_pages].clone() if max_seq_pages > 0 else None
                                    spt_k = metadata.swa_page_table[:1, :max_seq_pages].clone() if max_seq_pages > 0 else None
                                    sl_k = metadata.swa_loc[:n_loc].clone() if n_loc > 0 else None
                                    act_k = metadata.actual_seq_lengths_kv.clone()
                                    sp_k = metadata.start_pos.clone()
                                    # Compare against reference PyTorch path
                                    if max_seq_pages > 0:
                                        fpl = self_b.req_to_token[req_idx, 0 : max_len : page_size]
                                        bt_r = fpl // page_size
                                        swa_r = full_to_swa[fpl] // page_size
                                    else:
                                        bt_r = swa_r = None
                                    sl_r = self_b.token_to_kv_pool.translate_loc_from_full_to_swa(out_loc)[:n_loc] if n_loc > 0 else None
                                    if rt.rank == 0:
                                        d_bt = int((bt_k != bt_r).sum().item()) if bt_k is not None else 0
                                        d_bts = int((bts_k != swa_r).sum().item()) if bts_k is not None else 0
                                        d_spt = int((spt_k != swa_r).sum().item()) if spt_k is not None else 0
                                        d_sl = int((sl_k != sl_r).sum().item()) if sl_k is not None else 0
                                        d_act = int((act_k != (final_len if final_len > 0 else 1)).sum().item())
                                        d_sp = int((sp_k != live_len).sum().item())
                                        print(
                                            f"[sgl_npu_mega][s6_parity] OPT41_TARGET_META (pages={max_seq_pages}, n_loc={n_loc}): "
                                            f"bt={d_bt} bts={d_bts} spt={d_spt} swa_loc={d_sl} act={d_act} sp={d_sp}",
                                            flush=True,
                                        )

                        if not used_opt41:
                            if max_seq_pages > 0:
                                full_page_locs = self_b.req_to_token[
                                    req_idx, 0 : max_len : page_size
                                ]
                                metadata.block_tables[:1, :max_seq_pages].copy_(
                                    full_page_locs // page_size
                                )
                                swa_src = self_b.full_to_swa_index_mapping[full_page_locs] // page_size
                                metadata.block_tables_swa[:1, :max_seq_pages].copy_(swa_src)
                                metadata.swa_page_table[:1, :max_seq_pages].copy_(swa_src)
                            if max_seq_pages < table_cap_pages:
                                metadata.block_tables[:1, max_seq_pages:].fill_(0)
                                metadata.block_tables_swa[:1, max_seq_pages:].fill_(0)
                                metadata.swa_page_table[:1, max_seq_pages:].fill_(0)

                            if cycle_tbl is not None:
                                cycle_tbl.copy_(req_idx)

                            metadata.actual_seq_lengths_kv.fill_(final_len if final_len > 0 else 1)
                            metadata.start_pos.fill_(live_len)

                            if update_const:
                                metadata.seqused.fill_(seqused_val)
                                if mask_buf is not None:
                                    mask_buf.fill_(mask_val)
                                last_const_state[0] = cur_state

                            swa_loc = self_b.token_to_kv_pool.translate_loc_from_full_to_swa(out_loc)
                            if n_loc > 0:
                                metadata.swa_loc[:n_loc].copy_(swa_loc[:n_loc])

                        metadata.seq_lens_cpu_int = self_b._seq_lens_cpu_int_view(1)
                        metadata.seq_lens_cpu_int[0] = final_len
                        self_b.forward_metadata = metadata
                        self_b.graph_mode = True
                        if prof_step_en and rt.rank == 0:
                            prof_meta_us[0] += (time.perf_counter() - t0) * 1e6
                            prof_meta_us[1] += 1
                            if prof_meta_us[1] % 50 == 0:
                                print(
                                    f"[sgl_npu_mega][prof_step] target_meta avg={prof_meta_us[0]/prof_meta_us[1]:.1f} us "
                                    f"(n={prof_meta_us[1]}, opt41={used_opt41})",
                                    flush=True,
                                )
                        if not logged_replay_fast[0] and rt.rank == 0:
                            logged_replay_fast[0] = True
                            tag = "1-AIV OPT-41B" if used_opt41 else "PyTorch"
                            print(
                                f"[sgl_npu_mega][tpot41] ACTIVE: Target Replay FastMeta ({tag}, bs=1, n_tok={n_tok})",
                                flush=True,
                            )
                        return
                last_const_state[0] = None
                return orig_apply(
                    metadata_key=metadata_key,
                    forward_batch=forward_batch,
                    in_capture=in_capture,
                )

            attn_backend._apply_dsv4_graph_metadata = types.MethodType(
                _fast_target_apply_meta, attn_backend
            )

        attn_backend._tpot41_target_meta_hooked = True
        if (
            os.environ.get("SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS", "1") == "0"
            and os.environ.get("MK_TPOT41_OPT41_MIRRORLESS_META", "0") == "1"
            and getattr(attn_backend, "needs_cpu_seq_lens", False)
        ):
            attn_backend.needs_cpu_seq_lens = False
            if self.rank == 0:
                print(
                    "[sgl_npu_mega][tpot41] FORCED Target attn_backend.needs_cpu_seq_lens=False "
                    "(SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 + MK_TPOT41_OPT41_MIRRORLESS_META=1)",
                    flush=True,
                )
        Tpot41TargetRuntime._install_eager_mirrorless_fix(attn_backend, self.rank, "Target")
        if self.rank == 0:
            print(
                "[sgl_npu_mega][tpot41] Hooked Target FastMeta (in-graph + bs=1 replay metadata fast path)",
                flush=True,
            )
        return True

    def _init_target_lm_head(self, model: Any) -> bool:
        """Hook ``model.logits_processor.verify_lm_head`` via ``libvocab.so:ag_vocab_logits_f32_mx8``."""
        if os.environ.get("MK_TPOT41_TARGET_LM_HEAD_MX8", "1") != "1":
            return False
        vocab_so = self.build_dir / "libvocab.so"
        lm_head = getattr(model, "lm_head", None)
        logits_proc = getattr(model, "logits_processor", None)
        if not vocab_so.is_file() or lm_head is None or logits_proc is None:
            return False
        if not hasattr(logits_proc, "verify_lm_head"):
            return False
        shard = getattr(lm_head, "shard_indices", None)
        if shard is None:
            return False
        v_start = int(shard.org_vocab_start_index)
        v_end = int(shard.org_vocab_end_index)
        n_local = v_end - v_start
        w = getattr(lm_head, "weight", None)
        if (
            w is None
            or n_local < 32
            or (n_local & 31) != 0
            or int(w.shape[0]) != n_local
            or int(w.shape[1]) != D
        ):
            return False
        dev = self.device
        self.vocab_lib = ct.CDLL(str(vocab_so.resolve(strict=True)))
        self.vocab_lib.ag_vocab_top1_ws_bytes.argtypes = []
        self.vocab_lib.ag_vocab_top1_ws_bytes.restype = ct.c_uint32
        u32 = ct.c_uint32
        self.vocab_logits_fn = self.vocab_lib.ag_vocab_logits_f32_mx8
        self.vocab_logits_fn.argtypes = [_PTR, _PTR, _PTR, _PTR, _PTR, u32, u32, u32, _PTR]
        self.vocab_logits_fn.restype = ct.c_int
        self.vocab_logits_fn_ptr = ct.cast(self.vocab_logits_fn, _PTR).value

        w_local = w.data[:n_local].to(torch.float32)
        raw, scales = _quantize_e4m3_e8m0(w_local)
        nt, kt, n16 = n_local // 32, D // 256, 2
        b_mx = (
            raw.reshape(nt, n16, 16, kt, 8, 32)
            .permute(0, 3, 4, 1, 2, 5)
            .contiguous()
            .view(nt, kt * 32 * 256)
        )
        sb_mx = (
            scales.reshape(nt, n16, 16, kt, 4, 2)
            .permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .view(nt, kt * (32 * 256) // 32)
        )
        packed = torch.cat([sb_mx, b_mx], dim=1).contiguous()
        self.lm_b_mx = packed
        self.lm_sb_mx = packed[:, : sb_mx.size(1)]
        del w_local, raw, scales, b_mx, sb_mx

        ws_bytes = int(self.vocab_lib.ag_vocab_top1_ws_bytes())
        mx4_mb_ws_fn = getattr(self.vocab_lib, "ag_vocab_top1_mx4_mb_ws_bytes", None)
        if mx4_mb_ws_fn is not None:
            mx4_mb_ws_fn.argtypes = []
            mx4_mb_ws_fn.restype = ct.c_uint64
            ws_bytes = max(ws_bytes, int(mx4_mb_ws_fn()))
        self.lm_ws = _alloc_aligned((max(ws_bytes, 1024 * 1024),), torch.uint8, dev, 512)
        self.lm_ws.zero_()
        self.lm_max_b = 96
        self.lm_x_f32 = _alloc_aligned((self.lm_max_b, D), torch.float32, dev, 64)
        self.lm_out_f32 = _alloc_aligned((self.lm_max_b, n_local), torch.float32, dev, 64)
        self.lm_n_local = n_local

        rt = self
        logged_lm = [False]

        def _tpot41_verify_lm_head(hidden_states: torch.Tensor) -> torch.Tensor | None:
            t = int(hidden_states.shape[0])
            if t < 1 or t > rt.lm_max_b or int(hidden_states.shape[-1]) != D:
                return None
            if not (hidden_states.dtype == torch.float32 and hidden_states.data_ptr() == rt.lm_x_f32.data_ptr()):
                rt.lm_x_f32[:t].copy_(hidden_states)
            if rt.opcmd.enabled and rt.opcmd.has_vocab_logits:
                rc = rt.opcmd.lib.opcmd_vocab_logits_mx8(
                    rt.vocab_logits_fn_ptr,
                    rt.lm_x_f32.data_ptr(),
                    rt.lm_b_mx.data_ptr(),
                    rt.lm_sb_mx.data_ptr(),
                    rt.lm_out_f32.data_ptr(),
                    rt.lm_ws.data_ptr(),
                    t,
                    rt.lm_n_local,
                    D,
                )
            else:
                stream = int(torch.npu.current_stream(rt.device).npu_stream)
                rc = rt.vocab_logits_fn(
                    rt.lm_x_f32.data_ptr(),
                    rt.lm_b_mx.data_ptr(),
                    rt.lm_sb_mx.data_ptr(),
                    rt.lm_out_f32.data_ptr(),
                    rt.lm_ws.data_ptr(),
                    t,
                    rt.lm_n_local,
                    D,
                    _PTR(stream),
                )
            if rc != 0:
                raise RuntimeError(f"ag_vocab_logits_f32_mx8 failed (rc={rc})")
            if not logged_lm[0] and rt.rank == 0:
                logged_lm[0] = True
                print(
                    f"[sgl_npu_mega][tpot41] ACTIVE: Target verify_lm_head MXFP8 (libvocab.so, B={t}, N={rt.lm_n_local})",
                    flush=True,
                )
            out_dtype = torch.bfloat16 if hidden_states.dtype == torch.float32 else hidden_states.dtype
            return rt.lm_out_f32[:t].to(out_dtype)

        logits_proc.verify_lm_head = _tpot41_verify_lm_head
        if self.rank == 0:
            print(
                f"[sgl_npu_mega][tpot41] Hooked Target verify_lm_head MXFP8 (libvocab.so, N={n_local}, +85 MB)",
                flush=True,
            )

        # Stage 6B/6E: Zero-HCCL Greedy Verify Head (ag_vocab_head_top1_mx4/mx8 + 1-AIV UbMem ag_comm_allgather_pick)
        # Replaces 1.55 MB logits HCCL AllGather + 3.1 MB FP32 cast + full-vocab argmax + 3x tp_sync broadcasts (-300 us/step).
        self._greedy_verify_active = False
        self._greedy_verify_epilogue_hooked = False
        self.lm_greedy_dummy = None
        use_top1_mx4 = (
            os.environ.get("MK_TPOT41_GREEDY_VERIFY_MX4", "0") == "1"
            and hasattr(self.vocab_lib, "ag_vocab_head_top1_mx4")
            and (not self.opcmd.enabled or self.opcmd.has_vocab_top1_mx4)
        )
        use_vocab_mx4_mb = (
            os.environ.get("MK_TPOT41_VOCAB_MX4_MB", "1") == "1"
            and hasattr(self.vocab_lib, "ag_vocab_head_top1_mx4_mb_mte")
            and (not self.opcmd.enabled or self.opcmd.has_vocab_top1_mx4_mb_mte)
        )
        if (
            os.environ.get("MK_TPOT41_GREEDY_VERIFY", "0") == "1"
            and w.data.dtype == torch.bfloat16
            and w.data.is_contiguous()
            and (use_top1_mx4 or hasattr(self.vocab_lib, "ag_vocab_head_top1_mx8"))
            and (
                not self.opcmd.enabled
                or (
                    (self.opcmd.has_vocab_top1_mx4 if use_top1_mx4 else self.opcmd.has_vocab_top1_mx8)
                    and self.opcmd.has_comm_allgather_pick
                )
            )
        ):
            comm_so = self.build_dir / "libcomm.so"
            if comm_so.is_file():
                comm_lib = getattr(self, "_comm_lib", None) or ct.CDLL(str(comm_so.resolve(strict=True)))
                pick_fn = getattr(comm_lib, "ag_comm_allgather_pick", None)
                if pick_fn is not None:
                    self._comm_lib = comm_lib
                    self._greedy_top1_mx4 = use_top1_mx4
                    self._greedy_top1_mx4_mb = use_vocab_mx4_mb
                    if use_top1_mx4 or use_vocab_mx4_mb:
                        n_pad4 = ((n_local + 63) // 64) * 64
                        w_pad4 = w.data[:n_local].to(torch.float32)
                        if n_pad4 != n_local:
                            w_pad4 = torch.nn.functional.pad(w_pad4, (0, 0, 0, n_pad4 - n_local))
                        raw4, sc4 = _quantize_e2m1_e8m0(w_pad4)
                        nt4, kt4 = n_pad4 // 64, D // 512
                        wb4 = (
                            raw4.reshape(nt4, 4, 16, kt4, 8, 32)
                            .permute(0, 3, 4, 1, 2, 5)
                            .contiguous()
                            .view(nt4, kt4 * 16384)
                        )
                        ws4 = (
                            sc4.reshape(nt4, 4, 16, kt4, 8, 2)
                            .permute(0, 3, 1, 4, 2, 5)
                            .contiguous()
                            .view(nt4, kt4 * 1024)
                        )
                        self.lm_b_mx4 = torch.cat([ws4, wb4], dim=1).contiguous()
                        lm_head._tpot41_lm_b_mx4 = self.lm_b_mx4
                        del w_pad4, raw4, sc4, wb4, ws4
                    else:
                        self.lm_b_mx4 = None
                    if use_top1_mx4:
                        top1_fn = self.vocab_lib.ag_vocab_head_top1_mx4
                        top1_fn.argtypes = [_PTR] * 5 + [u32, u32, u32, u32, _PTR]
                    else:
                        top1_fn = self.vocab_lib.ag_vocab_head_top1_mx8
                        top1_fn.argtypes = [_PTR] * 6 + [u32, u32, u32, u32, _PTR]
                    if use_vocab_mx4_mb:
                        mx4_mte_fn = self.vocab_lib.ag_vocab_head_top1_mx4_mb_mte
                        mx4_mte_fn.argtypes = (
                            [_PTR] * 4 + [ct.c_float] + [_PTR] * 5 + [u32] * 5 + [ct.POINTER(_PTR), _PTR]
                        )
                        mx4_mte_fn.restype = ct.c_int
                        self.vocab_top1_mx4_mb_mte_fn = mx4_mte_fn
                        self.vocab_top1_mx4_mb_mte_ptr = ct.cast(mx4_mte_fn, _PTR).value
                    else:
                        self.vocab_top1_mx4_mb_mte_fn = None
                        self.vocab_top1_mx4_mb_mte_ptr = 0
                    top1_fn.restype = ct.c_int
                    pick_fn.argtypes = [_PTR, _PTR, _PTR, u32, u32, ct.POINTER(_PTR), _PTR]
                    pick_fn.restype = ct.c_int
                    self.vocab_top1_fn = top1_fn
                    self.vocab_top1_fn_ptr = ct.cast(top1_fn, _PTR).value
                    top1_mb_fn = getattr(self.vocab_lib, "ag_vocab_head_top1_mx8_mb", None)
                    if top1_mb_fn is not None and (not self.opcmd.enabled or self.opcmd.has_vocab_top1_mx8):
                        top1_mb_fn.argtypes = [_PTR] * 6 + [u32, u32, u32, u32, _PTR]
                        top1_mb_fn.restype = ct.c_int
                        self.vocab_top1_mb_fn = top1_mb_fn
                        self.vocab_top1_mb_fn_ptr = ct.cast(top1_mb_fn, _PTR).value
                    else:
                        self.vocab_top1_mb_fn = None
                        self.vocab_top1_mb_fn_ptr = 0
                    self.comm_pick_fn = pick_fn
                    self.comm_pick_fn_ptr = ct.cast(pick_fn, _PTR).value
                    self.lm_w_bf16 = w.data[:n_local]
                    self.lm_v_start = v_start
                    self.lm_top1_pairs = _alloc_aligned((64, 2), torch.float32, dev, 64)
                    self.lm_top1_ids = _alloc_aligned((64,), torch.int64, dev, 64)
                    self.lm_greedy_dummy = torch.empty((6, 1), dtype=torch.bfloat16, device=dev)
                    self.lm_greedy_dummies = {1: self.lm_greedy_dummy}
                    for _gbs in (2, 4, 8):
                        self.lm_greedy_dummies[_gbs] = torch.empty((_gbs * 6, 1), dtype=torch.bfloat16, device=dev)
                    self._greedy_verify_active = True

                    orig_get_logits = logits_proc._get_logits
                    logged_gv = set()
                    par_gv = set()
                    gv_tag = "MX4" if use_top1_mx4 else "MX8"

                    def _tpot41_greedy_get_logits(
                        self_lp,
                        hidden_states,
                        lm_head_arg,
                        logits_metadata,
                        embedding_bias=None,
                        use_logits_buffer=True,
                    ):
                        t = int(hidden_states.shape[0])
                        is_cap = torch.npu.is_current_stream_capturing()
                        is_bs1 = (t == 6)
                        is_mb = (
                            t in (12, 24, 48)
                            and (rt.vocab_top1_mx4_mb_mte_fn is not None or rt.vocab_top1_mb_fn is not None)
                            and t <= rt.lm_max_b
                        )
                        want_par = (
                            not is_cap
                            and os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                            and (t not in par_gv)
                        )
                        if (
                            rt._greedy_verify_epilogue_hooked
                            and embedding_bias is None
                            and logits_metadata.forward_mode.is_target_verify()
                            and (is_bs1 or is_mb)
                            and int(hidden_states.shape[-1]) == D
                            and (is_cap or want_par)
                        ):
                            rank, win_arr = rt.reducer.windows()
                            use_mx4_mb_mte = (
                                is_mb
                                and rt._greedy_top1_mx4_mb
                                and rt.vocab_top1_mx4_mb_mte_fn is not None
                                and rt.lm_b_mx4 is not None
                            )
                            if use_mx4_mb_mte:
                                is_fused_mb = (
                                    rt.head_mb_marker is not None
                                    and hidden_states.data_ptr() == rt.head_mb_marker.data_ptr()
                                    and rt._head_mb_res is not None
                                    and rt._head_mb_pre is not None
                                    and rt.head_norm_bf16 is not None
                                )
                                if is_fused_mb:
                                    h_res = rt._head_mb_res
                                    pre_t = rt._head_mb_pre
                                    rt._head_mb_res = None
                                    rt._head_mb_pre = None
                                    h_c = h_res if h_res.is_contiguous() else h_res.contiguous()
                                    pre_c = pre_t if (pre_t.dtype == torch.float32 and pre_t.is_contiguous()) else pre_t.float().contiguous()
                                    p9 = (_PTR * 9)(
                                        0,
                                        h_c.data_ptr(),
                                        pre_c.data_ptr(),
                                        rt.head_norm_bf16.data_ptr(),
                                        rt.lm_b_mx4.data_ptr(),
                                        rt.lm_w_bf16.data_ptr(),
                                        0,
                                        rt.lm_top1_ids.data_ptr(),
                                        rt.lm_ws.data_ptr(),
                                    )
                                    eps_val = float(getattr(rt, "head_eps", 1e-6))
                                else:
                                    rt._head_mb_res = None
                                    rt._head_mb_pre = None
                                    if not (
                                        hidden_states.dtype == torch.float32
                                        and hidden_states.data_ptr() == rt.lm_x_f32.data_ptr()
                                    ):
                                        rt.lm_x_f32[:t].copy_(hidden_states)
                                    h_c = None
                                    pre_c = None
                                    p9 = (_PTR * 9)(
                                        rt.lm_x_f32.data_ptr(),
                                        0,
                                        0,
                                        0,
                                        rt.lm_b_mx4.data_ptr(),
                                        rt.lm_w_bf16.data_ptr(),
                                        0,
                                        rt.lm_top1_ids.data_ptr(),
                                        rt.lm_ws.data_ptr(),
                                    )
                                    eps_val = 1e-6
                                if rt.opcmd.enabled:
                                    if is_fused_mb:
                                        rt._opcmd_keep.extend((h_c, pre_c))
                                    rc1 = rt.opcmd.lib.opcmd_vocab_top1_mx4_mb_mte(
                                        rt.vocab_top1_mx4_mb_mte_ptr,
                                        p9,
                                        eps_val,
                                        t | 0x100,
                                        rt.lm_n_local,
                                        D,
                                        rt.lm_v_start,
                                        rank,
                                        win_arr,
                                    )
                                else:
                                    stream = int(torch.npu.current_stream(rt.device).npu_stream)
                                    rc1 = rt.vocab_top1_mx4_mb_mte_fn(
                                        p9[0], p9[1], p9[2], p9[3], eps_val,
                                        p9[4], p9[5],
                                        p9[6], p9[7], p9[8],
                                        t | 0x100, rt.lm_n_local, D, rt.lm_v_start,
                                        rank, win_arr, _PTR(stream),
                                    )
                                rc2 = 0
                            else:
                                if not (
                                    hidden_states.dtype == torch.float32
                                    and hidden_states.data_ptr() == rt.lm_x_f32.data_ptr()
                                ):
                                    rt.lm_x_f32[:t].copy_(hidden_states)
                                if rt.opcmd.enabled:
                                    if is_mb:
                                        rc1 = rt.opcmd.lib.opcmd_vocab_top1_mx8(
                                            rt.vocab_top1_mb_fn_ptr,
                                            rt.lm_x_f32.data_ptr(),
                                            rt.lm_b_mx.data_ptr(),
                                            rt.lm_sb_mx.data_ptr(),
                                            rt.lm_out_f32.data_ptr(),
                                            rt.lm_top1_pairs.data_ptr(),
                                            rt.lm_ws.data_ptr(),
                                            t,
                                            rt.lm_n_local,
                                            D,
                                            rt.lm_v_start,
                                        )
                                    elif rt._greedy_top1_mx4:
                                        rc1 = rt.opcmd.lib.opcmd_vocab_top1_mx4(
                                            rt.vocab_top1_fn_ptr,
                                            rt.lm_x_f32.data_ptr(),
                                            rt.lm_b_mx4.data_ptr(),
                                            rt.lm_w_bf16.data_ptr(),
                                            rt.lm_top1_pairs.data_ptr(),
                                            rt.lm_ws.data_ptr(),
                                            t,
                                            rt.lm_n_local,
                                            D,
                                            rt.lm_v_start,
                                        )
                                    else:
                                        rc1 = rt.opcmd.lib.opcmd_vocab_top1_mx8(
                                            rt.vocab_top1_fn_ptr,
                                            rt.lm_x_f32.data_ptr(),
                                            rt.lm_b_mx.data_ptr(),
                                            rt.lm_sb_mx.data_ptr(),
                                            rt.lm_w_bf16.data_ptr(),
                                            rt.lm_top1_pairs.data_ptr(),
                                            rt.lm_ws.data_ptr(),
                                            t,
                                            rt.lm_n_local,
                                            D,
                                            rt.lm_v_start,
                                        )
                                    rc2 = rt.opcmd.lib.opcmd_comm_allgather_pick(
                                        rt.comm_pick_fn_ptr,
                                        rt.lm_top1_ids.data_ptr(),
                                        rt.lm_top1_pairs.data_ptr(),
                                        0,
                                        t | 0x100,
                                        rank,
                                        win_arr,
                                    )
                                else:
                                    stream = int(torch.npu.current_stream(rt.device).npu_stream)
                                    if is_mb:
                                        rc1 = rt.vocab_top1_mb_fn(
                                            rt.lm_x_f32.data_ptr(),
                                            rt.lm_b_mx.data_ptr(),
                                            rt.lm_sb_mx.data_ptr(),
                                            rt.lm_out_f32.data_ptr(),
                                            rt.lm_top1_pairs.data_ptr(),
                                            rt.lm_ws.data_ptr(),
                                            t,
                                            rt.lm_n_local,
                                            D,
                                            rt.lm_v_start,
                                            _PTR(stream),
                                        )
                                    elif rt._greedy_top1_mx4:
                                        rc1 = rt.vocab_top1_fn(
                                            rt.lm_x_f32.data_ptr(),
                                            rt.lm_b_mx4.data_ptr(),
                                            rt.lm_w_bf16.data_ptr(),
                                            rt.lm_top1_pairs.data_ptr(),
                                            rt.lm_ws.data_ptr(),
                                            t,
                                            rt.lm_n_local,
                                            D,
                                            rt.lm_v_start,
                                            _PTR(stream),
                                        )
                                    else:
                                        rc1 = rt.vocab_top1_fn(
                                            rt.lm_x_f32.data_ptr(),
                                            rt.lm_b_mx.data_ptr(),
                                            rt.lm_sb_mx.data_ptr(),
                                            rt.lm_w_bf16.data_ptr(),
                                            rt.lm_top1_pairs.data_ptr(),
                                            rt.lm_ws.data_ptr(),
                                            t,
                                            rt.lm_n_local,
                                            D,
                                            rt.lm_v_start,
                                            _PTR(stream),
                                        )
                                    rc2 = rt.comm_pick_fn(
                                        rt.lm_top1_ids.data_ptr(),
                                        rt.lm_top1_pairs.data_ptr(),
                                        0,
                                        t | 0x100,
                                        rank,
                                        win_arr,
                                        _PTR(stream),
                                    )
                            if rc1 != 0 or rc2 != 0:
                                tag_err = "MX4_MB_MTE" if use_mx4_mb_mte else ("MX8_MB" if is_mb else gv_tag)
                                raise RuntimeError(f"Greedy verify head ({tag_err}) failed (rc1={rc1}, rc2={rc2})")
                            if t not in logged_gv and rt.rank == 0:
                                logged_gv.add(t)
                                if use_mx4_mb_mte:
                                    fn_lbl = f"ag_vocab_head_top1_mx4_mb_mte(fused_l39={int(is_fused_mb)})"
                                elif is_mb:
                                    fn_lbl = "ag_vocab_head_top1_mx8_mb + ag_comm_allgather_pick"
                                else:
                                    fn_lbl = f"ag_vocab_head_top1_{gv_tag.lower()} + ag_comm_allgather_pick"
                                print(
                                    f"[sgl_npu_mega][tpot41] ACTIVE: Zero-HCCL Greedy Verify Head "
                                    f"({fn_lbl}, B={t}, 0 HCCL)",
                                    flush=True,
                                )
                            if want_par:
                                par_gv.add(t)
                                ref_logits = orig_get_logits(
                                    hidden_states,
                                    lm_head_arg,
                                    logits_metadata,
                                    embedding_bias,
                                    use_logits_buffer,
                                )
                                ref_ids = ref_logits.argmax(dim=-1)
                                got_ids = rt.lm_top1_ids[:t]
                                eq = int((got_ids == ref_ids).sum().item())
                                if rt.rank == 0:
                                    print(
                                        f"[sgl_npu_mega][s5f_parity] GREEDY_HEAD_TOP1_{'MX8_MB' if is_mb else gv_tag} B={t}: "
                                        f"exact={eq}/{t} got={got_ids[:12].tolist()} ref={ref_ids[:12].tolist()}",
                                        flush=True,
                                    )
                                return ref_logits
                            return rt.lm_greedy_dummies[t // 6]
                        return orig_get_logits(
                            hidden_states,
                            lm_head_arg,
                            logits_metadata,
                            embedding_bias,
                            use_logits_buffer,
                        )

                    logits_proc._get_logits = types.MethodType(_tpot41_greedy_get_logits, logits_proc)
                    if self.rank == 0:
                        print(
                            f"[sgl_npu_mega][tpot41] Hooked Zero-HCCL Greedy Verify Head "
                            f"(ag_vocab_head_top1_{gv_tag.lower()} + ag_comm_allgather_pick, offset={v_start})",
                            flush=True,
                        )
        return True

    def _init_fused_head(self, model: Any) -> bool:
        """Fuse L39 post_torch + mhc_combine + final RMSNorm via `libspec.so:run_ag_head_input` -> `lm_x_f32` (-30 us/step)."""
        if os.environ.get("MK_TPOT41_FUSED_HEAD", "1") != "1":
            return False
        if self.opcmd.enabled and not self.opcmd.has_head_input:
            return False
        spec_so = self.build_dir / "libspec.so"
        base_model = getattr(model, "model", None)
        norm_mod = getattr(base_model, "norm", None) if base_model is not None else None
        if (
            not spec_so.is_file()
            or base_model is None
            or norm_mod is None
            or not getattr(base_model, "hc_pre_from_prev_sublayer", False)
            or not getattr(getattr(base_model, "pp_group", None), "is_last_rank", False)
            or not getattr(model, "capture_aux_hidden_states", False)
            or getattr(self, "lm_x_f32", None) is None
        ):
            return False
        norm_w = getattr(norm_mod, "weight", None)
        if norm_w is None or int(norm_w.numel()) != D:
            return False

        spec_lib = ct.CDLL(str(spec_so.resolve(strict=True)))
        head_fn = getattr(spec_lib, "run_ag_head_input", None)
        if head_fn is None:
            return False
        u32, f32 = ct.c_uint32, ct.c_float
        head_fn.argtypes = [_PTR] * 8 + [u32, u32, u32, f32, _PTR]
        head_fn.restype = ct.c_int

        dev = self.device
        self.spec_lib_head = spec_lib
        self.head_input_fn = head_fn
        self.head_input_fn_ptr = ct.cast(head_fn, _PTR).value
        self.head_norm_f32 = _alloc_aligned((D,), torch.float32, dev, 64)
        self.head_norm_f32.copy_(norm_w.data.float())
        self.head_norm_bf16 = _alloc_aligned((D,), torch.bfloat16, dev, 64)
        self.head_norm_bf16.copy_(norm_w.data.to(torch.bfloat16))
        self.head_tmp_ssq = _alloc_aligned((8 * 512,), torch.float32, dev, 64)
        self.head_marker = _alloc_aligned((6, D), torch.bfloat16, dev, 64)
        self.head_mb_marker = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
        self.head_eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
        self.materialize_after.discard(len(self.moe_layers) - 1)
        self._fused_head_enabled = True

        from sglang.kernels.ops.layernorm import mhc as mhc_ops_mod
        from sglang.srt.hardware_backend.npu.dsv4 import dsv4_mhc

        orig_combine = getattr(mhc_ops_mod, "_tpot41_orig_mhc_combine", mhc_ops_mod.mhc_combine)
        mhc_ops_mod._tpot41_orig_mhc_combine = orig_combine
        rt = self

        def _hooked_mhc_combine(x_flat: torch.Tensor, pre: torch.Tensor, hc_mult: int, out_dtype: torch.dtype):
            if rt._head_pending is not None and isinstance(x_flat, torch.Tensor):
                if (
                    x_flat.data_ptr() == rt._head_pending[1].data_ptr()
                    and int(x_flat.shape[0]) == 6
                    and int(hc_mult) == 4
                ):
                    rt._head_pre = pre
                    return rt.head_marker
                if x_flat.data_ptr() == rt._head_pending[1].data_ptr():
                    hp = rt._head_pending
                    rt._head_pending = None
                    x_flat = dsv4_mhc.post_torch(hp[0].to(torch.bfloat16), hp[1], hp[2], hp[3]).flatten(1)
            if rt._head_mb_res is not None and isinstance(x_flat, torch.Tensor):
                if (
                    x_flat.data_ptr() == rt._head_mb_res.data_ptr()
                    and int(hc_mult) == 4
                    and int(x_flat.shape[0]) in (12, 24, 48)
                    and rt.head_mb_marker is not None
                    and torch.npu.is_current_stream_capturing()
                ):
                    rt._head_mb_pre = pre
                    return rt.head_mb_marker[: int(x_flat.shape[0])]
                rt._head_mb_res = None
                rt._head_mb_pre = None
            return orig_combine(x_flat, pre, hc_mult, out_dtype)

        mhc_ops_mod.mhc_combine = _hooked_mhc_combine

        orig_norm_fwd = getattr(norm_mod, "_tpot41_orig_forward", norm_mod.forward)
        norm_mod._tpot41_orig_forward = orig_norm_fwd
        logged_head = [False]

        def _hooked_norm_fwd(self_n, x: torch.Tensor, *args, **kwargs):
            if (
                rt.head_mb_marker is not None
                and isinstance(x, torch.Tensor)
                and x.data_ptr() == rt.head_mb_marker.data_ptr()
                and rt._head_mb_res is not None
                and rt._head_mb_pre is not None
                and not args
                and not kwargs
            ):
                return x
            if (
                x is rt.head_marker
                and rt._head_pending is not None
                and rt._head_pre is not None
                and not args
                and not kwargs
            ):
                summed_moe, res_after_attn, ffn_post, ffn_comb = rt._head_pending
                last_pre = rt._head_pre
                rt._head_pending = None
                rt._head_pre = None
                pre_c = last_pre if (last_pre.dtype == torch.float32 and last_pre.is_contiguous()) else last_pre.float().contiguous()
                post_c = ffn_post if (ffn_post.dtype == torch.float32 and ffn_post.is_contiguous()) else ffn_post.float().contiguous()
                comb_c = ffn_comb if (ffn_comb.dtype == torch.float32 and ffn_comb.is_contiguous()) else ffn_comb.float().contiguous()
                x_c = summed_moe if summed_moe.is_contiguous() else summed_moe.contiguous()
                h_c = res_after_attn if res_after_attn.is_contiguous() else res_after_attn.contiguous()
                x_is_fp32 = 1 if x_c.dtype == torch.float32 else 0
                if rt.opcmd.enabled:
                    rt._opcmd_keep.extend((h_c, x_c, post_c, comb_c, pre_c))
                    rc = rt.opcmd.lib.opcmd_head_input(
                        rt.head_input_fn_ptr,
                        h_c.data_ptr(), x_c.data_ptr(), post_c.data_ptr(), comb_c.data_ptr(),
                        pre_c.data_ptr(), rt.head_norm_f32.data_ptr(), rt.lm_x_f32.data_ptr(),
                        rt.head_tmp_ssq.data_ptr(), 6, 1, x_is_fp32, rt.head_eps,
                    )
                else:
                    stream = int(torch.npu.current_stream(dev).npu_stream)
                    rc = rt.head_input_fn(
                        h_c.data_ptr(), x_c.data_ptr(), post_c.data_ptr(), comb_c.data_ptr(),
                        pre_c.data_ptr(), rt.head_norm_f32.data_ptr(), rt.lm_x_f32.data_ptr(),
                        rt.head_tmp_ssq.data_ptr(), 6, 1, x_is_fp32, rt.head_eps, _PTR(stream),
                    )
                if rc != 0:
                    raise RuntimeError(f"libspec.so run_ag_head_input failed (rc={rc})")
                if not logged_head[0] and rt.rank == 0:
                    logged_head[0] = True
                    print(
                        "[sgl_npu_mega][tpot41] ACTIVE: Fused L39 Head Input (libspec.so run_ag_head_input -> lm_x_f32, B=6)",
                        flush=True,
                    )
                if (
                    os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                    and not getattr(rt, "_s5f_par_head_done", False)
                    and not torch.npu.is_current_stream_capturing()
                ):
                    rt._s5f_par_head_done = True
                    ref_post = dsv4_mhc.post_torch(summed_moe.to(torch.bfloat16), res_after_attn, ffn_post, ffn_comb)
                    ref_comb = orig_combine(ref_post.flatten(1), last_pre, 4, res_after_attn.dtype)
                    ref_norm = orig_norm_fwd(ref_comb)
                    hd_err = float((rt.lm_x_f32[:6] - ref_norm.float()).abs().max().item())
                    hd_cos = float(torch.nn.functional.cosine_similarity(rt.lm_x_f32[:6].flatten(), ref_norm.float().flatten(), dim=0).item())
                    if rt.rank == 0:
                        print(f"[sgl_npu_mega][s5f_parity] FUSED_HEAD B=6: max_err={hd_err:.6f} cos={hd_cos:.6f}", flush=True)
                return rt.lm_x_f32[:6]
            return orig_norm_fwd(x, *args, **kwargs)

        norm_mod.forward = types.MethodType(_hooked_norm_fwd, norm_mod)
        if self.rank == 0:
            print(
                "[sgl_npu_mega][tpot41] Hooked Fused L39 Head Input (libspec.so run_ag_head_input -> lm_x_f32)",
                flush=True,
            )
        return True

    def attach_verify_epilogue(self, epilogue: Any) -> bool:
        """Hook `DsparkVerifyEpilogue._accept` to consume UbMem `lm_top1_ids` directly (0 HCCL broadcasts)."""
        if not getattr(self, "_greedy_verify_active", False) or epilogue is None:
            return False
        if getattr(epilogue, "_tpot41_greedy_accept_hooked", False):
            self._greedy_verify_epilogue_hooked = True
            return True
        from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptGreedy
        from sglang.srt.speculative.dspark_components.dspark_verify import build_block_accept
        from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

        class _NoOpTpSync:
            @staticmethod
            def sync(*_args: Any, **_kwargs: Any) -> None:
                return None

        noop_sync = _NoOpTpSync()
        orig_accept = epilogue._accept
        rt = self
        logged_acc = [False]

        def _tpot41_accept(
            self_e, *, candidates, logits, draft_tokens, seq_lens, cutoff_verify_lens=None
        ):
            bs = int(candidates.shape[0])
            t_cand = int(candidates.numel())
            dummy_for_bs = getattr(rt, "lm_greedy_dummies", {}).get(bs)
            if (
                dummy_for_bs is not None
                and logits is dummy_for_bs
                and not self_e.simulate_fold
                and self_e.simulated_num_correct_drafts is None
                and t_cand == bs * 6
            ):
                correct_len, bonus, cap_trim_lens = AcceptGreedy.execute(
                    candidates=candidates,
                    target_logits=logits,
                    verify_num_draft_tokens=self_e.stride,
                    cutoff_verify_lens=cutoff_verify_lens,
                    target_predict=rt.lm_top1_ids[:t_cand],
                )
                accept = build_block_accept(
                    correct_len=correct_len,
                    bonus=bonus,
                    cap_trim_lens=cap_trim_lens,
                    prefix_lens=seq_lens[:bs],
                    draft_tokens=draft_tokens,
                    gamma=self_e.gamma,
                    verify_num_draft_tokens=self_e.stride,
                    tp_sync=noop_sync,
                    sync_site=SpecTpSyncSite.DSPARK_ACCEPT_GRAPH,
                    simulated_num_correct_drafts=None,
                    target_logits=None,
                    out=self_e.read_accept(bs),
                    block_accept_lens_out=self_e.read_block_accept_lens(bs),
                )
                if not logged_acc[0] and rt.rank == 0:
                    logged_acc[0] = True
                    print(
                        f"[sgl_npu_mega][tpot41] ACTIVE: Zero-HCCL In-Graph AcceptGreedy (bs={bs}, 0 tp_sync broadcasts)",
                        flush=True,
                    )
                return accept.accept_lens
            return orig_accept(
                candidates=candidates,
                logits=logits,
                draft_tokens=draft_tokens,
                seq_lens=seq_lens,
                cutoff_verify_lens=cutoff_verify_lens,
            )

        epilogue._accept = types.MethodType(_tpot41_accept, epilogue)
        epilogue._tpot41_greedy_accept_hooked = True
        self._greedy_verify_epilogue_hooked = True
        if (
            os.environ.get("MK_TPOT41_FUSED_STATIC_EPILOGUE", "1") == "1"
            and getattr(self, "pa_static_epi_fn", None) is not None
            and (not self.opcmd.enabled or self.opcmd.has_pa_dspark_static_epilogue)
            and hasattr(epilogue, "_static_epilogue")
            and not getattr(epilogue, "_tpot41_static_epi_hooked", False)
        ):
            from sglang.srt.configs.model_execution import draft_model_scope

            orig_static_epi = epilogue._static_epilogue
            logged_sepi = [False]

            def _tpot41_static_epilogue(self_e, out, forward_batch) -> None:
                bs = int(forward_batch.batch_size)
                t_cand = int(forward_batch.input_ids.numel())
                dummy_for_bs = getattr(rt, "lm_greedy_dummies", {}).get(bs)
                ctx = self_e.commit_ctx
                kv_inj = getattr(ctx, "kv_injector", None) if ctx is not None else None
                draft_model = getattr(ctx, "draft_model", None) if ctx is not None else None
                sd = getattr(draft_model, "_tpot41_draft_seed_state", None) if draft_model is not None else None
                if (
                    1 <= bs <= 64
                    and self_e.stride == 6
                    and t_cand == bs * 6
                    and dummy_for_bs is not None
                    and out.next_token_logits is dummy_for_bs
                    and not self_e.simulate_fold
                    and self_e.simulated_num_correct_drafts is None
                    and not self_e._draft_folds_static_commit
                    and self_e.folds_static_commit
                    and ctx is not None
                    and kv_inj is not None
                    and sd is not None
                    and getattr(kv_inj, "draft_kv_ring", None) is None
                    and getattr(kv_inj, "swa_ring_size", None) is None
                    and not (self_e._post_fold and self_e.future_relay is None)
                ):
                    draft_pool = ctx.resolve_pool()
                    full_to_swa = getattr(draft_pool, "full_to_swa_index_mapping", None)
                    engram_hist = self_e.engram_history()
                    cands = forward_batch.input_ids
                    seq_lens = forward_batch.seq_lens
                    req_slots = forward_batch.req_pool_indices
                    out_loc = forward_batch.out_cache_loc
                    v_lens = self_e.verify_lens_buf
                    i_gate = self_e.inject_gate_buf
                    hist_ok = (
                        engram_hist is None
                        or (
                            engram_hist.ndim == 2
                            and engram_hist.stride(1) == 1
                            and 1 <= int(engram_hist.shape[1]) <= 8
                            and engram_hist.dtype in (torch.int32, torch.int64)
                        )
                    )
                    if (
                        getattr(draft_pool, "swa_req_ring_size", None) is None
                        and hasattr(draft_pool, "set_swa_key_buffer_radix_fused_norm_rope")
                        and full_to_swa is not None
                        and full_to_swa.is_contiguous()
                        and full_to_swa.dtype in (torch.int32, torch.int64)
                        and hist_ok
                        and cands.is_contiguous() and cands.dtype in (torch.int32, torch.int64)
                        and seq_lens.is_contiguous() and seq_lens.dtype in (torch.int32, torch.int64)
                        and req_slots.is_contiguous() and req_slots.dtype in (torch.int32, torch.int64)
                        and out_loc.is_contiguous() and out_loc.dtype in (torch.int32, torch.int64)
                        and v_lens.is_contiguous() and v_lens.dtype in (torch.int32, torch.int64)
                        and i_gate.is_contiguous() and i_gate.dtype in (torch.int32, torch.int64)
                    ):
                        fr = self_e.future_relay if self_e._post_fold else None
                        fr_sl = fr.new_seq_lens if fr is not None else None
                        fr_tok = fr.output_tokens if fr is not None else None
                        bal_buf = self_e.block_accept_lens_buf
                        swa_out = sd["loc_i32"]
                        dflags = 0
                        if seq_lens.dtype == torch.int64:
                            dflags |= 1 << 0
                        if req_slots.dtype == torch.int64:
                            dflags |= 1 << 1
                        if out_loc.dtype == torch.int64:
                            dflags |= 1 << 2
                        if v_lens.dtype == torch.int64:
                            dflags |= 1 << 3
                        if i_gate.dtype == torch.int64:
                            dflags |= 1 << 4
                        if self_e.new_seq_lens_buf.dtype == torch.int64:
                            dflags |= 1 << 5
                        if fr_sl is not None and fr_sl.dtype == torch.int64:
                            dflags |= 1 << 6
                        if self_e.num_correct_drafts_buf.dtype == torch.int64:
                            dflags |= 1 << 7
                        if engram_hist is not None and engram_hist.dtype == torch.int32:
                            dflags |= 1 << 8
                        if full_to_swa.dtype == torch.int64:
                            dflags |= 1 << 9
                        if cands.dtype == torch.int32:
                            dflags |= 1 << 10
                        if rt.lm_top1_ids.dtype == torch.int32:
                            dflags |= 1 << 11

                        p20 = (_PTR * 20)(
                            cands.data_ptr(),
                            rt.lm_top1_ids.data_ptr(),
                            seq_lens.data_ptr(),
                            req_slots.data_ptr(),
                            out_loc.data_ptr(),
                            full_to_swa.data_ptr(),
                            v_lens.data_ptr(),
                            i_gate.data_ptr(),
                            self_e.num_correct_drafts_buf.data_ptr(),
                            self_e.bonus_buf.data_ptr(),
                            self_e.cap_trim_lens_buf.data_ptr(),
                            self_e.accept_lens_buf.data_ptr(),
                            self_e.new_seq_lens_buf.data_ptr(),
                            self_e.out_tokens_buf.data_ptr(),
                            bal_buf.data_ptr() if bal_buf is not None else 0,
                            engram_hist.data_ptr() if engram_hist is not None else 0,
                            fr_sl.data_ptr() if fr_sl is not None else 0,
                            fr_tok.data_ptr() if fr_tok is not None else 0,
                            swa_out.data_ptr(),
                            0,
                        )
                        h_stride = int(engram_hist.stride(0)) if engram_hist is not None else 0
                        h_width = int(engram_hist.shape[1]) if engram_hist is not None else 0
                        map_len = int(full_to_swa.numel())
                        if rt.opcmd.enabled:
                            rt._opcmd_keep.extend((cands, seq_lens, req_slots, out_loc, full_to_swa))
                            rc = rt.opcmd.lib.opcmd_pa_dspark_static_epilogue(
                                rt.pa_static_epi_ptr, p20, bs, h_stride, h_width, map_len, dflags
                            )
                        else:
                            stream = int(torch.npu.current_stream(rt.device).npu_stream)
                            rc = rt.pa_static_epi_fn(
                                p20, bs, h_stride, h_width, map_len, dflags, _PTR(stream)
                            )
                        if rc != 0:
                            raise RuntimeError(f"libpa_kv_bridge.so run_pa_dspark_static_epilogue failed (rc={rc})")
                        if engram_hist is not None and torch.npu.is_current_stream_capturing():
                            self_e.folds_engram_commit = True
                        if not logged_sepi[0] and rt.rank == 0:
                            logged_sepi[0] = True
                            print(
                                f"[sgl_npu_mega][tpot41] ACTIVE: Fused DsparkStaticEpilogue "
                                f"(1-AIV libpa_kv_bridge.so, bs={bs}, engram={engram_hist is not None}, "
                                f"fr={fr is not None})",
                                flush=True,
                            )
                        with draft_model_scope(), torch.inference_mode():
                            draft_model.write_target_hidden_kv(
                                main_hidden=out.hidden_states[:t_cand],
                                swa_loc=swa_out[:t_cand],
                                positions=forward_batch.positions[:t_cand],
                                pool=draft_pool,
                            )
                        return
                return orig_static_epi(out, forward_batch)

            epilogue._static_epilogue = types.MethodType(_tpot41_static_epilogue, epilogue)
            epilogue._tpot41_static_epi_hooked = True
            if self.rank == 0:
                print(
                    "[sgl_npu_mega][tpot41] Hooked DsparkVerifyEpilogue._static_epilogue (1-AIV fused accept+engram+relay+swa)",
                    flush=True,
                )
        if self.rank == 0:
            print(
                "[sgl_npu_mega][tpot41] Hooked DsparkVerifyEpilogue._accept (Zero-HCCL UbMem target_predict)",
                flush=True,
            )
        return True

    def attach_draft_seed_from_epilogue(self, epilogue: Any, model_path: str | Path) -> bool:
        """Hook `draft_model.write_target_hidden_kv` BEFORE Target Graph capture records `DsparkVerifyEpilogue`."""
        ctx = getattr(epilogue, "commit_ctx", None)
        draft_model = getattr(ctx, "draft_model", None)
        if draft_model is None:
            return False
        return _attach_fused_draft_seed_to_model(
            draft_model,
            model_path,
            device=self.device,
            rank=self.rank,
            build_dir=self.build_dir,
            opcmd=self.opcmd,
            opcmd_keep=self._opcmd_keep,
            fallback_rope=getattr(self, "rope_uncomp", None),
        )

    def _init_assign_extend_hook(self) -> bool:
        """W8b-1: Hook assign_extend_cache_locs_uniform_func -> 1-AIV kernel (-350 us Host-Gap)."""
        if os.environ.get("MK_TPOT41_FAST_ASSIGN_EXTEND", "1") != "1":
            return False
        if self.pa_assign_extend_fn is None or (
            self.opcmd.enabled and not self.opcmd.has_pa_assign_extend_uniform
        ):
            return False
        try:
            from sglang.kernels.ops.speculative import cache_locs as cl_mod
        except Exception:
            return False
        if getattr(cl_mod, "_tpot41_assign_ext_hooked", False):
            return True
        orig_fn = cl_mod.assign_extend_cache_locs_uniform_func
        rt = self
        logged_ae = [False]
        par_ae = [False]
        p9_buf = (_PTR * 9)()
        draft_loc_buf = _alloc_aligned((64 * 64,), torch.int32, self.device, 64)
        draft_pos_buf = _alloc_aligned((64 * 64,), torch.int64, self.device, 64)
        enable_draft_slice = os.environ.get("MK_TPOT41_FAST_DRAFT_SLICE", "1") == "1"

        def _fast_assign_extend_uniform(
            req_pool_indices: torch.Tensor,
            req_to_token: torch.Tensor,
            start_offset: torch.Tensor,
            batch_size: int,
            draft_token_num: int,
            device,
            *,
            full_v2p=None,
            swa_v2p=None,
            full_out=None,
            swa_out=None,
            page_size: int = 1,
            positions_out=None,
            anchor_src=None,
            anchor_out=None,
        ):
            bs = int(batch_size)
            width = int(draft_token_num)
            if (
                full_v2p is None
                and 1 <= bs <= 64
                and 1 <= width <= 64
                and req_pool_indices.is_contiguous()
                and req_to_token.ndim == 2
                and req_to_token.is_contiguous()
                and start_offset.is_contiguous()
                and int(req_pool_indices.numel()) >= bs
                and int(start_offset.numel()) >= bs
                and (
                    positions_out is None
                    or (positions_out.is_contiguous() and int(positions_out.numel()) >= bs * width)
                )
                and (anchor_out is None) == (anchor_src is None)
                and (
                    anchor_src is None
                    or (
                        anchor_src.is_contiguous()
                        and int(anchor_src.numel()) >= bs
                        and anchor_out.ndim >= 2
                        and int(anchor_out.shape[0]) >= bs
                        and int(anchor_out.stride(1)) == 1
                    )
                )
            ):
                out_cache_loc = torch.empty((bs * width,), dtype=torch.int32, device=device)
                tensors7 = (
                    req_pool_indices,
                    req_to_token,
                    start_offset,
                    out_cache_loc,
                    positions_out,
                    anchor_src,
                    anchor_out,
                )
                dflags = 0
                ok = True
                for i7, t7 in enumerate(tensors7):
                    if t7 is None:
                        p9_buf[i7] = 0
                        continue
                    if t7.dtype == torch.int64:
                        dflags |= 1 << i7
                    elif t7.dtype != torch.int32:
                        ok = False
                        break
                    p9_buf[i7] = t7.data_ptr()
                if ok:
                    do_draft_slice = (
                        enable_draft_slice
                        and bs > 1
                        and width > 1
                        and positions_out is not None
                        and positions_out.dtype == torch.int64
                    )
                    if do_draft_slice:
                        d_len = bs * (width - 1)
                        d_loc_v = draft_loc_buf[:d_len]
                        d_pos_v = draft_pos_buf[:d_len]
                        p9_buf[7] = d_loc_v.data_ptr()
                        p9_buf[8] = d_pos_v.data_ptr()
                        dflags |= 1 << 7
                    else:
                        d_loc_v = d_pos_v = None
                        p9_buf[7] = 0
                        p9_buf[8] = 0
                    pool_len = int(req_to_token.shape[1])
                    a_stride = int(anchor_out.stride(0)) if anchor_out is not None else 0
                    if rt.opcmd.enabled:
                        rt._opcmd_keep.extend(
                            (req_pool_indices, start_offset, out_cache_loc, positions_out, anchor_src, anchor_out)
                        )
                        rc = rt.opcmd.lib.opcmd_pa_assign_extend_uniform(
                            rt.pa_assign_extend_ptr, p9_buf, bs, width, pool_len, a_stride, dflags
                        )
                    else:
                        stream = int(torch.npu.current_stream(rt.device).npu_stream)
                        rc = rt.pa_assign_extend_fn(
                            p9_buf, bs, width, pool_len, a_stride, dflags, _PTR(stream)
                        )
                    if rc == 0:
                        if do_draft_slice:
                            rt._last_assign_draft_slice = (
                                positions_out.data_ptr(),
                                out_cache_loc.data_ptr(),
                                bs,
                                width - 1,
                                d_pos_v.view(bs, width - 1),
                                d_loc_v.view(bs, width - 1),
                            )
                        else:
                            rt._last_assign_draft_slice = None
                        if not logged_ae[0] and rt.rank == 0:
                            logged_ae[0] = True
                            print(
                                f"[sgl_npu_mega][tpot41] ACTIVE: 1-AIV Fused assign_extend_cache_locs_uniform "
                                f"(bs={bs}, width={width}, pos={positions_out is not None}, anchor={anchor_out is not None})",
                                flush=True,
                            )
                        if (
                            os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                            and not par_ae[0]
                            and not torch.npu.is_current_stream_capturing()
                        ):
                            par_ae[0] = True
                            pos_snap = positions_out.clone() if positions_out is not None else None
                            anc_snap = anchor_out.clone() if anchor_out is not None else None
                            ref_loc = orig_fn(
                                req_pool_indices=req_pool_indices,
                                req_to_token=req_to_token,
                                start_offset=start_offset,
                                batch_size=batch_size,
                                draft_token_num=draft_token_num,
                                device=device,
                                full_v2p=full_v2p,
                                swa_v2p=swa_v2p,
                                full_out=full_out,
                                swa_out=swa_out,
                                page_size=page_size,
                                positions_out=positions_out,
                                anchor_src=anchor_src,
                                anchor_out=anchor_out,
                            )
                            d_loc = int((out_cache_loc.to(ref_loc.dtype) != ref_loc).sum().item())
                            d_pos = int((pos_snap != positions_out).sum().item()) if pos_snap is not None else 0
                            d_anc = int((anc_snap != anchor_out).sum().item()) if anc_snap is not None else 0
                            if rt.rank == 0:
                                print(
                                    f"[sgl_npu_mega][s6_parity] PA_ASSIGN_EXTEND_UNIFORM (bs={bs}, w={width}): "
                                    f"loc_diff={d_loc} pos_diff={d_pos} anc_diff={d_anc}",
                                    flush=True,
                                )
                        return out_cache_loc
            rt._last_assign_draft_slice = None
            return orig_fn(
                req_pool_indices=req_pool_indices,
                req_to_token=req_to_token,
                start_offset=start_offset,
                batch_size=batch_size,
                draft_token_num=draft_token_num,
                device=device,
                full_v2p=full_v2p,
                swa_v2p=swa_v2p,
                full_out=full_out,
                swa_out=swa_out,
                page_size=page_size,
                positions_out=positions_out,
                anchor_src=anchor_src,
                anchor_out=anchor_out,
            )

        cl_mod.assign_extend_cache_locs_uniform_func = _fast_assign_extend_uniform
        cl_mod._tpot41_assign_ext_hooked = True
        try:
            import sglang.kernels.ops.speculative as spec_pkg
            if hasattr(spec_pkg, "assign_extend_cache_locs_uniform_func"):
                spec_pkg.assign_extend_cache_locs_uniform_func = _fast_assign_extend_uniform
        except Exception:
            pass
        # W8c-3b: Hook DraftBlockProposer._run_forward (and legacy DsparkDraftExecutor) to swap non-contiguous
        # positions_2d slice with pre-materialized contiguous view AND skip draft_ring_locs slice on bs>1 MK Graph
        # (-240 us/cyc Host-Gap, zero SGLang core edits!).
        if enable_draft_slice:
            try:
                from sglang.srt.mem_cache.kv.alloc.iteration_ids import IdSpaceKind
                from sglang.srt.speculative.dspark_components import dspark_draft as dd_mod

                exec_cls = getattr(dd_mod, "DraftBlockProposer", None) or getattr(dd_mod, "DsparkDraftExecutor", None)
                if exec_cls is not None and not getattr(exec_cls, "_tpot41_contig_slice_hooked", False):
                    orig_run_fwd = exec_cls._run_forward
                    logged_ds = [False]

                    class _ContigIterIdsProxy:
                        __slots__ = ("_orig", "_d_loc_1d", "_c_q", "_loc_ptr")

                        def __init__(self, orig, d_loc_1d, c_q: int, loc_ptr: int):
                            self._orig = orig
                            self._d_loc_1d = d_loc_1d
                            self._c_q = c_q
                            self._loc_ptr = loc_ptr

                        def bind(self, batch, reader, *, cols=None):
                            wv = getattr(self._orig, "write_virtual", None)
                            full_sp = reader.space(IdSpaceKind.FULL)
                            if (
                                cols == slice(0, self._c_q)
                                and not self._orig.is_translated_for(reader)
                                and full_sp is not None
                                and full_sp.write is None
                                and wv is not None
                                and wv.data_ptr() == self._loc_ptr
                            ):
                                batch.iteration_ids = self._orig
                                batch.iteration_cols = cols
                                batch.out_cache_loc = self._d_loc_1d
                                batch.out_cache_loc_virtual = None
                                batch.out_cache_loc_is_physical = True
                                return
                            return self._orig.bind(batch, reader, cols=cols)

                        def __getattr__(self, name):
                            return getattr(self._orig, name)

                    class _ContigVerifyWindowProxy:
                        __slots__ = ("_orig", "positions_2d", "verify_cache_loc_2d", "iteration_ids", "_drop_ring")

                        def __init__(self, orig, pos_2d, loc_2d, iter_ids, drop_ring: bool):
                            self._orig = orig
                            self.positions_2d = pos_2d
                            self.verify_cache_loc_2d = loc_2d
                            self.iteration_ids = iter_ids
                            self._drop_ring = drop_ring

                        def __getattr__(self, name):
                            if self._drop_ring and name == "draft_ring_locs":
                                return None
                            return getattr(self._orig, name)

                    def _fast_draft_run_forward(self_e, *args, **kwargs):
                        vw = kwargs.get("verify_window")
                        bs_arg = kwargs.get("bs")
                        batch_arg = kwargs.get("batch")
                        cached = getattr(rt, "_last_assign_draft_slice", None)
                        cached_slice = cached if isinstance(cached, tuple) else ()
                        if vw is not None and bs_arg is not None and len(cached_slice) == 6:
                            pos_ptr, loc_ptr, c_bs, c_q, d_pos_2d, d_loc_2d = cached_slice
                            vw_pos = getattr(vw, "positions_2d", None)
                            if (
                                int(bs_arg) == c_bs
                                and int(getattr(self_e, "query_token_num", -1)) == c_q
                                and vw_pos is not None
                                and vw_pos.data_ptr() == pos_ptr
                            ):
                                vw_loc = getattr(vw, "verify_cache_loc_2d", None)
                                loc_match = vw_loc is not None and vw_loc.data_ptr() == loc_ptr
                                use_loc_2d = d_loc_2d if loc_match else vw_loc
                                vw_iter = getattr(vw, "iteration_ids", None)
                                use_iter = (
                                    _ContigIterIdsProxy(vw_iter, d_loc_2d.reshape(-1), c_q, loc_ptr)
                                    if (loc_match and vw_iter is not None)
                                    else vw_iter
                                )
                                drop_ring = (
                                    2 <= c_bs <= 8
                                    and bool(getattr(batch_arg, "can_run_decode_cuda_graph", False))
                                    and os.environ.get("MK_TPOT41_DRAFT", "0") == "1"
                                )
                                kwargs["verify_window"] = _ContigVerifyWindowProxy(
                                    vw, d_pos_2d, use_loc_2d, use_iter, drop_ring
                                )
                                if not logged_ds[0] and rt.rank == 0:
                                    logged_ds[0] = True
                                    print(
                                        f"[sgl_npu_mega][tpot41] ACTIVE: Zero-Slice Contiguous Draft Window "
                                        f"({exec_cls.__name__}, bs={c_bs}, q={c_q}, iter_proxy={loc_match and vw_iter is not None}, "
                                        f"drop_ring={drop_ring}, kills SliceAiCore_Slice!)",
                                        flush=True,
                                    )
                        return orig_run_fwd(self_e, *args, **kwargs)

                    exec_cls._run_forward = _fast_draft_run_forward
                    exec_cls._tpot41_contig_slice_hooked = True
                    if self.rank == 0:
                        print(
                            f"[sgl_npu_mega][tpot41] Hooked {exec_cls.__name__}._run_forward (Zero-Slice Contiguous Draft Window)",
                            flush=True,
                        )
            except Exception as exc:
                if self.rank == 0:
                    print(f"[sgl_npu_mega][tpot41] WARN: Draft Zero-Slice hook skipped: {exc}", flush=True)
        if self.rank == 0:
            print(
                "[sgl_npu_mega][tpot41] Hooked 1-AIV Fused assign_extend_cache_locs_uniform (replaces 6 eager ops)",
                flush=True,
            )
        return True

    def _init_skip_prime_rope(self) -> bool:
        """No-op dead `prime_rope_cos_sin` during TPOT41 verify (all 40 layers use precomputed PA tables)."""
        if os.environ.get("MK_TPOT41_SKIP_PRIME_ROPE", "1") != "1":
            return False
        try:
            from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope as dsv4_rope_mod
            from sglang.srt.models import deepseek_v4 as dsv4_mod
        except Exception:
            return False
        orig_fn = getattr(dsv4_rope_mod, "_tpot41_orig_prime_rope_cos_sin", None)
        if orig_fn is None:
            orig_fn = getattr(dsv4_rope_mod, "prime_rope_cos_sin", None)
            if orig_fn is None:
                return False
            dsv4_rope_mod._tpot41_orig_prime_rope_cos_sin = orig_fn
        memo_attr = getattr(dsv4_rope_mod, "_ROPE_MEMO_ATTR", "_dsv4_npu_rope_memo")
        rt = self
        logged_skip = [False]

        def _tpot41_prime_rope_cos_sin(attn_modules, forward_batch, positions) -> None:
            if (
                forward_batch is not None
                and forward_batch.forward_mode.is_target_verify()
                and getattr(forward_batch, "ragged_verify_layout", None) is None
                and not (getattr(forward_batch, "actual_forward_mode", None) or forward_batch.forward_mode).is_idle()
            ):
                bs = int(getattr(forward_batch, "batch_size", 0))
                t = int(positions.shape[0]) if (positions is not None and positions.ndim >= 1) else 0
                if (bs == 1 and t == 6) or (2 <= bs <= 8 and rt.enable_attn_normal_mb and 1 <= t <= 64):
                    setattr(forward_batch, memo_attr, {})
                    if not logged_skip[0] and rt.rank == 0:
                        logged_skip[0] = True
                        print(
                            f"[sgl_npu_mega][tpot41] ACTIVE: Skipping dead prime_rope_cos_sin on TPOT41 verify (bs={bs}, T={t})",
                            flush=True,
                        )
                    return
            return orig_fn(attn_modules, forward_batch, positions)

        dsv4_rope_mod.prime_rope_cos_sin = _tpot41_prime_rope_cos_sin
        if hasattr(dsv4_mod, "prime_rope_cos_sin"):
            dsv4_mod.prime_rope_cos_sin = _tpot41_prime_rope_cos_sin
        if self.rank == 0:
            print(
                "[sgl_npu_mega][tpot41] Hooked dsv4_rope.prime_rope_cos_sin (no-op during TPOT41 target verify)",
                flush=True,
            )
        return True

    @classmethod
    def attach(cls, model: Any, model_path: str | Path) -> Tpot41TargetRuntime:
        existing = getattr(model, _ATTACHED_RUNTIME_ATTR, None)
        if existing is not None:
            return existing
        rt = cls(model, model_path)
        rt.install_layer_hooks(model)
        rt._init_target_lm_head(model)
        rt._init_fused_head(model)
        rt._init_assign_extend_hook()
        rt._init_skip_prime_rope()
        setattr(model, _ATTACHED_RUNTIME_ATTR, rt)
        return rt


@torch.no_grad()
def _draft_nd_to_mx80(w: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    e, n, kh = w.shape
    wu = w.view(torch.uint8)
    t = wu.view(e, n // 64, 4, 2, 8, kh // 128, 8, 16).permute(0, 1, 5, 6, 2, 4, 7, 3).contiguous()
    lo, hi = t[..., 0].contiguous(), t[..., 1].contiguous()
    even = (lo & 15) | ((hi & 15) << 4)
    odd = ((lo >> 4) & 15) | (hi & 240)
    b = torch.stack((even, odd), dim=-1).reshape(e, n, kh).contiguous()
    sb = (
        s.view(e, n // 64, 4, 16, kh // 128, 4, 2)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .reshape(e, n, kh // 16)
        .contiguous()
    )
    return b, sb


@torch.no_grad()
def _draft_redistribute_bank(
    x: torch.Tensor,
    local_experts: int,
    total_experts: int,
    up: bool,
    is_scale: bool,
    rank: int,
    group: Any,
) -> torch.Tensor:
    panels_per_rank = local_experts * 9
    channels = 2 if up else x.shape[1]
    ids = []
    for lane in range(WORLD):
        for e in range(local_experts):
            extra = e % WORLD
            first = lane + int(lane > extra)
            cnt = 1 + int(lane == extra)
            for c in range(channels):
                start = (e * channels + c) * 9 + first
                ids.extend(range(start, start + cnt))
    perm = torch.tensor(ids, device=x.device, dtype=torch.long)
    records = x.contiguous().view(torch.int8).view(len(perm), -1)
    send = records.index_select(0, perm)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv.view(WORLD, -1), send.view(WORLD, -1), group=group)
    t = recv.view(torch.uint8).view_as(x)
    if up:
        if is_scale:
            y = t.view(panels_per_rank, 4, 2, 20, 4, 128).permute(0, 1, 3, 2, 4, 5).contiguous()
        else:
            y = t.view(panels_per_rank, 4, 2, 20, 8, 4, 256).permute(0, 1, 3, 4, 2, 5, 6).contiguous()
        return y.view_as(x)
    pperm_l = [0] * (panels_per_rank * 80)
    for e in range(total_experts):
        prefix = e + (e >> 3) + int((e & 7) > rank)
        blocks = 1 + int((e & 7) == rank)
        for n in range(80):
            for sub in range(blocks):
                pperm_l[(prefix + sub) * 80 + n] = prefix * 80 + n * blocks + sub
    pperm = torch.tensor(pperm_l, dtype=torch.long, device=x.device)
    pm = t.view(panels_per_rank * 80, -1).index_select(0, pperm)
    if is_scale:
        return pm.view(panels_per_rank, 64, 5, 128).contiguous().view_as(x)
    return (
        pm.view(panels_per_rank, 80, 8, 4, 256)
        .permute(0, 2, 1, 3, 4)
        .reshape(panels_per_rank, 8, 64, 5, 256)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .view_as(x)
    )


def _draft_scratch_spec(t: int = 5) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    bf, fp, u8, i32 = torch.bfloat16, torch.float32, torch.uint8, torch.int32
    res, vec, mix = (bf, (t, 1, 4, D)), (fp, (t, 1, 4)), (fp, (t, 1, 4, 4))
    return dict(
        x=(bf, (t, D)),
        a=(u8, (1, D // 256, 4096)),
        sa=(u8, (1, D // 256, 128)),
        da=(u8, (6 * t, 4096)),
        dsa=(u8, (6 * t, 128)),
        ids=(i32, (t, 8)),
        coeff=(fp, (t, 8)),
        up=(fp, (t, 3 * t, 1024)),
        down=(fp, (t, D)),
        logits=(fp, (max(t, 4), E_DRAFT)),
        xq=(bf, (t, D)),
        shared_up=(fp, (t, 2 * H_LOCAL)),
        mid=(bf, (t, H_LOCAL)),
        shared=(fp, (t, D)),
        out=(fp, (t, D)),
        res=res,
        raw=(bf, (t, D)),
        tmp=(fp, (t, 40, 32)),
        next_pre=vec,
        next_post=vec,
        next_comb=mix,
    )


class Tpot41DraftRuntime:
    """Packs all 3 DSpark Draft stages into TPOT41 ``libdraft_attn.so`` (PA) + ``libdraft_ffn.so``."""

    def __init__(self, model: Any, model_path: str | Path):
        self.build_dir = resolve_tpot41_build_dir()
        self.reducer = get_or_init_direct_reduce(self.build_dir)
        self.opcmd = self.reducer.opcmd
        self._opcmd_keep: deque[Any] = deque(maxlen=512)
        self.rank = self.reducer.rank
        self.device = self.reducer.device

        self.ffn_lib = ct.CDLL(str((self.build_dir / "libdraft_ffn.so").resolve(strict=True)))
        self.ffn_fn = self.ffn_lib.project_draft_ffn_tp8_ext
        self.ffn_fn.argtypes = _FFN_ARGTYPES[:-1] + [ct.POINTER(_PTR), _PTR]
        self.ffn_fn.restype = ct.c_int
        self.ffn_fn_ptr = ct.cast(self.ffn_fn, _PTR).value

        self.attn_lib = ct.CDLL(str((self.build_dir / "libdraft_attn.so").resolve(strict=True)))
        u32, f32 = ct.c_uint32, ct.c_float
        self.attn_pa_fn = self.attn_lib.draft_attn_hc_pa_comm
        self.attn_pa_fn.argtypes = [
            ct.POINTER(_PTR), _PTR, _PTR, u32, u32, u32, u32,
            f32, f32, f32, u32, u32, ct.POINTER(_PTR), _PTR,
        ]
        self.attn_pa_fn.restype = ct.c_int
        self.attn_pa_fn_ptr = ct.cast(self.attn_pa_fn, _PTR).value

        self.attn_pa_ori_fn = getattr(self.attn_lib, "draft_attn_hc_pa_ori_comm", None)
        if self.attn_pa_ori_fn is not None:
            self.attn_pa_ori_fn.argtypes = [
                ct.POINTER(_PTR), _PTR, _PTR, u32, u32, u32, u32, u32,
                f32, f32, f32, u32, u32, ct.POINTER(_PTR), _PTR,
            ]
            self.attn_pa_ori_fn.restype = ct.c_int
            self.attn_pa_ori_fn_ptr = ct.cast(self.attn_pa_ori_fn, _PTR).value
        else:
            self.attn_pa_ori_fn_ptr = 0
        self.enable_draft_inline_pa_ori = (
            os.environ.get("MK_TPOT41_DRAFT_INLINE_PA_ORI", "0") == "1"
            and self.attn_pa_ori_fn is not None
            and (not self.opcmd.enabled or self.opcmd.has_draft_attn_pa_ori)
        )
        self._draft_inline_pa_ori_verified = False

        self.bridge_lib = ct.CDLL(str((self.build_dir / "libpa_kv_bridge.so").resolve(strict=True)))
        self.pa_gather_ori_fn = self.bridge_lib.run_pa_gather_ori_kv
        self.pa_gather_ori_fn.argtypes = [_PTR, _PTR, _PTR, _PTR, _PTR, _PTR, u32, _PTR]
        self.pa_gather_ori_fn.restype = ct.c_int
        self.pa_gather_ori_ptr = ct.cast(self.pa_gather_ori_fn, _PTR).value
        self.pa_gather_ori_v4_fn = getattr(self.bridge_lib, "run_pa_gather_ori_kv_v4", None)
        if self.pa_gather_ori_v4_fn is not None:
            self.pa_gather_ori_v4_fn.argtypes = [_PTR, _PTR, _PTR, _PTR, _PTR, _PTR, u32, _PTR]
            self.pa_gather_ori_v4_fn.restype = ct.c_int
            self.pa_gather_ori_v4_ptr = ct.cast(self.pa_gather_ori_v4_fn, _PTR).value
        else:
            self.pa_gather_ori_v4_ptr = 0
        i32 = ct.c_int
        self.pa_opt41_meta_fn = getattr(self.bridge_lib, "run_pa_opt41_replay_meta", None)
        if self.pa_opt41_meta_fn is not None:
            self.pa_opt41_meta_fn.argtypes = [
                ct.POINTER(_PTR), u32, u32, u32, u32, u32, i32, i32, i32, i32, u32, u32, _PTR,
            ]
            self.pa_opt41_meta_fn.restype = ct.c_int
            self.pa_opt41_meta_ptr = ct.cast(self.pa_opt41_meta_fn, _PTR).value
        else:
            self.pa_opt41_meta_ptr = 0
        self.pa_opt41_meta_batch_fn = getattr(self.bridge_lib, "run_pa_opt41_replay_meta_batch", None)
        if self.pa_opt41_meta_batch_fn is not None:
            self.pa_opt41_meta_batch_fn.argtypes = [
                ct.POINTER(_PTR), u32, u32, u32, u32, u32, u32, u32, u32, u32, _PTR,
            ]
            self.pa_opt41_meta_batch_fn.restype = ct.c_int
            self.pa_opt41_meta_batch_ptr = ct.cast(self.pa_opt41_meta_batch_fn, _PTR).value
        else:
            self.pa_opt41_meta_batch_ptr = 0
        self.enable_opt41_meta = (
            os.environ.get("MK_TPOT41_OPT41_META", "0") == "1"
            and self.pa_opt41_meta_fn is not None
            and (not self.opcmd.enabled or self.opcmd.has_opt41_meta)
        )
        self.enable_opt41_mirrorless_meta = (
            os.environ.get("MK_TPOT41_OPT41_MIRRORLESS_META", "0") == "1"
            and self.pa_opt41_meta_fn is not None
            and (not self.opcmd.enabled or self.opcmd.has_opt41_meta)
        )

        # Multi-batch (2 <= bs <= 8, T <= 40) Draft stack: libhc + libattn_normal_mb (608B/WoATN64) + libmoe_mb (E=128, K=3)
        self.enable_draft_mb = False
        hc_so = self.build_dir / "libhc.so"
        amb_so = self.build_dir / "libattn_normal_mb.so"
        mmb_so = self.build_dir / "libmoe_mb.so"
        if (
            os.environ.get("MK_TPOT41_DRAFT_MB", "1") == "1"
            and hc_so.is_file()
            and amb_so.is_file()
            and mmb_so.is_file()
            and (not self.opcmd.enabled or (self.opcmd.has_attn_normal_mb and self.opcmd.has_moe_mb))
        ):
            _hc_l = ct.CDLL(str(hc_so.resolve(strict=True)))
            _amb_l = ct.CDLL(str(amb_so.resolve(strict=True)))
            _mmb_l = ct.CDLL(str(mmb_so.resolve(strict=True)))
            _hc_fn = getattr(_hc_l, "run_ag_hc_boundary_cube", None)
            _amb_fn = getattr(_amb_l, "run_attn_normal_mb", None)
            _amb_ws = getattr(_amb_l, "attn_normal_mb_ws_bytes", None)
            _mmb_fn = getattr(_mmb_l, "project_draft_ffn_tp8_mb", None)
            _mmb_ws = getattr(_mmb_l, "moe_mb_ws_misc_bytes", None)
            if all(x is not None for x in (_hc_fn, _amb_fn, _amb_ws, _mmb_fn, _mmb_ws)):
                u64 = ct.c_uint64
                _hc_fn.argtypes = [_PTR] * 16 + [u32] * 5 + [f32, f32, u32, _PTR]
                _hc_fn.restype = ct.c_int
                _amb_ws.argtypes = []
                _amb_ws.restype = u64
                _amb_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u32, u32, u32, u64,
                    u32, u32, u32, u32, f32, u32, u32, ct.POINTER(_PTR), _PTR,
                ]
                _amb_fn.restype = ct.c_int
                _mmb_ws.argtypes = []
                _mmb_ws.restype = u64
                _mmb_fn.argtypes = [
                    ct.POINTER(_PTR), u32, u32, u32, f32, f32, f32, f32, ct.POINTER(_PTR), _PTR,
                ]
                _mmb_fn.restype = ct.c_int
                self.mb_hc_lib = _hc_l
                self.mb_hc_fn = _hc_fn
                self.mb_hc_ptr = ct.cast(_hc_fn, _PTR).value
                self.mb_attn_lib = _amb_l
                self.mb_attn_fn = _amb_fn
                self.mb_attn_ptr = ct.cast(_amb_fn, _PTR).value
                self.mb_attn_hc_fn = None
                self.mb_attn_hc_ptr = 0
                _amb_hc_fn = getattr(_amb_l, "run_attn_normal_mb_hc", None)
                if (
                    os.environ.get("MK_TPOT41_ATTN_MB_HC", "1") == "1"
                    and _amb_hc_fn is not None
                    and (not self.opcmd.enabled or self.opcmd.has_attn_normal_mb_hc)
                ):
                    _amb_hc_fn.argtypes = [
                        ct.POINTER(_PTR), u32, u32, u32, u32, u64,
                        u32, u32, u32, u32, f32, f32, f32, u32, u32, u32, ct.POINTER(_PTR), _PTR,
                    ]
                    _amb_hc_fn.restype = ct.c_int
                    self.mb_attn_hc_fn = _amb_hc_fn
                    self.mb_attn_hc_ptr = ct.cast(_amb_hc_fn, _PTR).value
                self.mb_moe_lib = _mmb_l
                self.mb_moe_fn = _mmb_fn
                self.mb_moe_ptr = ct.cast(_mmb_fn, _PTR).value
                self.mb_hc_tmp = _alloc_aligned((106496,), torch.float32, self.device, 64)
                self.mb_hc_y = _alloc_aligned((64, D), torch.bfloat16, self.device, 64)
                self.mb_hc_nxt = _alloc_aligned((64, 4), torch.float32, self.device, 64)
                self.mb_hc_post = _alloc_aligned((64, 4), torch.float32, self.device, 64)
                self.mb_hc_comb = _alloc_aligned((64, 4, 4), torch.float32, self.device, 64)
                self.mb_onehot_64 = _alloc_aligned((64, 4), torch.float32, self.device, 64)
                self.mb_onehot_64.zero_()
                self.mb_onehot_64[:, 0] = 1.0
                self.mb_attn_ws = _alloc_aligned((int(_amb_ws()),), torch.uint8, self.device, 64)
                self.mb_attn_ws.zero_()
                self.mb_attn_out = _alloc_aligned((64, D), torch.bfloat16, self.device, 64)
                self.mb_attn_pos = _alloc_aligned((64,), torch.int64, self.device, 64)
                self.mb_moe_ws_misc = _alloc_aligned((int(_mmb_ws()),), torch.uint8, self.device, 64)
                self.mb_moe_ws_a = _alloc_aligned((192, 20, 4096), torch.uint8, self.device, 64)
                self.mb_moe_ws_sa = _alloc_aligned((192, 20, 128), torch.uint8, self.device, 64)
                self.mb_moe_out_bf16 = _alloc_aligned((64, D), torch.bfloat16, self.device, 64)
                self.mb_moe_next_post = _alloc_aligned((64, 4), torch.float32, self.device, 64)
                self.mb_moe_next_comb = _alloc_aligned((64, 4, 4), torch.float32, self.device, 64)
                self.mb_res_buf = [
                    _alloc_aligned((64, 4, D), torch.bfloat16, self.device, 64),
                    _alloc_aligned((64, 4, D), torch.bfloat16, self.device, 64),
                ]
                self.mb_pre_buf = [
                    _alloc_aligned((64, 4), torch.float32, self.device, 64),
                    _alloc_aligned((64, 4), torch.float32, self.device, 64),
                ]
                self._draft_mb_logged = False
                self.enable_draft_mb = True

        stages = model.stages
        hf_cfg = getattr(model, "config", None)
        if hasattr(hf_cfg, "text_config"):
            hf_cfg = hf_cfg.text_config
        max_rope_len = min(int(getattr(hf_cfg, "max_position_embeddings", 131072)), 131072)
        self.rope_table = _build_rope_table(hf_cfg, False, max_rope_len, self.device)
        self.max_rope_pos = max_rope_len

        self.pa_lut_fp8 = (
            torch.arange(256, dtype=torch.uint8, device="cpu")
            .view(torch.float8_e4m3fn)
            .float()
            .to(self.device)
            .contiguous()
        )
        self.pa_ring = _alloc_aligned((128, 512), torch.bfloat16, self.device, 64)
        self.pa_ring.zero_()
        self.pa_win_mask = _alloc_aligned((128,), torch.float32, self.device, 64)
        self.pa_pos_i64 = _alloc_aligned((8,), torch.int64, self.device, 64)
        self.onehot_5 = _alloc_aligned((5, 1, 4), torch.float32, self.device, 64)
        self.onehot_5.zero_()
        self.onehot_5[:, :, 0] = 1.0

        # Keep SGLang's 3 Draft stages' MoE weights (~0.85 GiB total) so bs > 1
        # graph capture / idle fallback to orig_forward_impl remains intact.

        self.enable_w13_hybrid_fp4 = os.environ.get("MK_TPOT41_W13_HYBRID_FP4", "0") == "1"
        lut_buf = _mx4_lut(self.device)
        self._mb_lut_buf = _mx4_hybrid_lut(self.device) if self.enable_w13_hybrid_fp4 else lut_buf
        dspec = _draft_scratch_spec(5)
        shared_keys = (
            "x", "a", "sa", "da", "dsa", "ids", "coeff", "up", "down",
            "logits", "xq", "shared_up", "mid", "shared", "raw", "tmp",
        )
        self.shared_ffn_scratch: dict[str, torch.Tensor] = {}
        for k in shared_keys:
            dt, shp = dspec[k]
            buf = _alloc_aligned(shp, dt, self.device, 64)
            if k in ("a", "da"):
                buf.zero_()
            elif k in ("sa", "dsa"):
                buf.fill_(127)
            self.shared_ffn_scratch[k] = buf

        # Shared DraftAttn transient workspace (serialized across 3 stages on one stream)
        dev = self.device
        self.attn_shared = dict(
            a_x=torch.zeros((20, 4096), dtype=torch.uint8, device=dev),
            sa_x=torch.full((20, 128), 127, dtype=torch.uint8, device=dev),
            both_f32=torch.empty((5, 1792), dtype=torch.float32, device=dev),
            a_qr=torch.zeros((5, 4096), dtype=torch.uint8, device=dev),
            sa_qr=torch.full((5, 128), 127, dtype=torch.uint8, device=dev),
            q_f32=torch.empty((5, 4096), dtype=torch.float32, device=dev),
            new_kv=torch.empty((5, 512), dtype=torch.bfloat16, device=dev),
            tmp_attn=torch.empty((320, 576), dtype=torch.float32, device=dev),
            a_mix=torch.zeros((16, 4096), dtype=torch.uint8, device=dev),
            sa_mix=torch.full((16, 128), 127, dtype=torch.uint8, device=dev),
            down_f32=torch.empty((5, 1024), dtype=torch.float32, device=dev),
            a_down=torch.zeros((4, 4096), dtype=torch.uint8, device=dev),
            sa_down=torch.full((4, 128), 127, dtype=torch.uint8, device=dev),
            tmp_hc=torch.empty((32768,), dtype=torch.float32, device=dev),
        )

        t0 = time.perf_counter()
        reader = _SafetensorSliceReader(model_path)
        self.stage_entries: list[dict[str, Any]] = []
        try:
            for s_idx, stage in enumerate(stages):
                moe_w, attn_w = reader.load_draft_stage_tp8(
                    s_idx, self.rank, self.device, self.reducer.device_group
                )
                mb_moe_w = (
                    reader.load_draft_stage_sym288_mb(
                        s_idx, self.rank, self.device, native_mx4_w13=self.enable_w13_hybrid_fp4
                    )
                    if self.enable_draft_mb
                    else None
                )
                ffn_fn_dual = _pack_fn_dual(stage.hc_ffn_fn.data) if self.enable_draft_mb else None
                gate = stage.mlp.gate
                gate_w = gate.weight.data.to(torch.bfloat16).contiguous()
                bias = _alloc_aligned((E_DRAFT,), torch.float32, dev, 64)
                bias.copy_(gate.e_score_correction_bias.data.float()[:E_DRAFT])

                ffn_fn = _alloc_aligned((24, 4 * D), torch.float32, dev, 64)
                ffn_fn.copy_(stage.hc_ffn_fn.data.float())
                ffn_base = _alloc_aligned((32,), torch.float32, dev, 64)
                ffn_base.zero_()
                ffn_base[:24].copy_(stage.hc_ffn_base.data.float())
                ffn_scale = _alloc_aligned((8,), torch.float32, dev, 64)
                ffn_scale.zero_()
                ffn_scale[:3].copy_(stage.hc_ffn_scale.data.float().flatten()[:3])
                ffn_norm = _alloc_aligned((D,), torch.float32, dev, 64)
                ffn_norm.copy_(stage.post_attention_layernorm.weight.data.float())

                v: dict[str, torch.Tensor] = dict(self.shared_ffn_scratch)
                v.update(
                    gate=gate_w, bias=bias, **moe_w,
                    fn=ffn_fn, base=ffn_base, scale=ffn_scale, norm=ffn_norm, table=lut_buf,
                    out=_alloc_aligned((5, D), torch.float32, dev, 64),
                    res=_alloc_aligned((5, 1, 4, D), torch.bfloat16, dev, 64),
                    # 6 rows (24 floats) so epilogue.asc's 24-float aligned load at B_out=5 stays in-bounds
                    next_pre=_alloc_aligned((6, 1, 4), torch.float32, dev, 64),
                    next_post=_alloc_aligned((6, 1, 4), torch.float32, dev, 64),
                    next_comb=_alloc_aligned((5, 1, 4, 4), torch.float32, dev, 64),
                    h_in=_alloc_aligned((5, 1, 4, D), torch.bfloat16, dev, 64),
                    attn_in=_alloc_aligned((5, 1, D), torch.float32, dev, 64),
                    post_in=_alloc_aligned((5, 1, 4), torch.float32, dev, 64),
                    comb_in=_alloc_aligned((5, 1, 4, 4), torch.float32, dev, 64),
                    pre_in=_alloc_aligned((5, 1, 4), torch.float32, dev, 64),
                )
                ptrs = (_PTR * 39)()
                for slot_i, k in enumerate(_TARGET_SPEC_KEYS):
                    if k in v:
                        ptrs[slot_i] = v[k].data_ptr()
                ptrs[24] = v["h_in"].data_ptr()
                ptrs[25] = v["attn_in"].data_ptr()
                ptrs[26] = v["post_in"].data_ptr()
                ptrs[27] = v["comb_in"].data_ptr()
                ptrs[28] = v["pre_in"].data_ptr()

                hc_cfg = stage.hc_cfg
                routed_scale = float(
                    getattr(stage.mlp, "routed_scaling_factor", None)
                    or getattr(gate, "routed_scaling_factor", 1.5)
                )
                sa = stage.self_attn
                sink_slice = getattr(sa, "_attn_sink_local_slice", slice(self.rank * 8, (self.rank + 1) * 8))
                sink_local = _alloc_aligned((8,), torch.float32, dev, 64)
                sink_local.copy_(sa.attn_sink.data[sink_slice].float())
                attn_base = _alloc_aligned((32,), torch.float32, dev, 64)
                attn_base.zero_()
                attn_base[:24].copy_(stage.hc_attn_base.data.float())
                attn_scale = _alloc_aligned((8,), torch.float32, dev, 64)
                attn_scale.zero_()
                attn_scale[:3].copy_(stage.hc_attn_scale.data.float().flatten()[:3])
                attn_norm = _alloc_aligned((D,), torch.float32, dev, 64)
                attn_norm.copy_(stage.input_layernorm.weight.data.float())

                mb_w_ptrs = None
                if mb_moe_w is not None and ffn_fn_dual is not None:
                    mb_w_ptrs = (
                        gate_w.data_ptr(), bias.data_ptr(), moe_w["shup"].data_ptr(), moe_w["shdown"].data_ptr(),
                        mb_moe_w["b"].data_ptr(), mb_moe_w["sb"].data_ptr(), mb_moe_w["db"].data_ptr(), mb_moe_w["dsb"].data_ptr(),
                        self._mb_lut_buf.data_ptr(),
                        ffn_fn_dual.data_ptr(), ffn_base.data_ptr(), ffn_scale.data_ptr(), ffn_norm.data_ptr(),
                    )
                self.stage_entries.append(
                    dict(
                        layer_id=int(sa.layer_id),
                        ffn_v=v,
                        ffn_ptrs=ptrs,
                        ffn_scalars=(1.0, routed_scale, float(hc_cfg.eps), float(hc_cfg.rms_eps)),
                        mb_moe_w=mb_moe_w,
                        ffn_fn_dual=ffn_fn_dual,
                        mb_w_ptrs=mb_w_ptrs,
                        attn_w=attn_w,
                        q_norm=sa.q_norm.weight.data.float().contiguous(),
                        kv_norm=sa.kv_norm.weight.data.float().contiguous(),
                        q_norm_bf16=sa.q_norm.weight.data.to(torch.bfloat16).contiguous(),
                        kv_norm_bf16=sa.kv_norm.weight.data.to(torch.bfloat16).contiguous(),
                        sink=sink_local,
                        fn_dual=_pack_fn_dual(stage.hc_attn_fn.data),
                        hc_base=attn_base,
                        hc_scale=attn_scale,
                        hc_norm=attn_norm,
                        eps=float(getattr(sa, "eps", hc_cfg.rms_eps)),
                        hc_eps=float(hc_cfg.eps),
                        hc_rms_eps=float(hc_cfg.rms_eps),
                        hc_rounds=int(hc_cfg.sinkhorn_iters),
                        attn_res_out=_alloc_aligned((5, 1, 4, D), torch.bfloat16, dev, 64),
                        attn_out_f32=_alloc_aligned((5, 1, D), torch.float32, dev, 64),
                        attn_next_pre=_alloc_aligned((5, 1, 4), torch.float32, dev, 64),
                        attn_next_post=_alloc_aligned((5, 1, 4), torch.float32, dev, 64),
                        attn_next_comb=_alloc_aligned((5, 1, 4, 4), torch.float32, dev, 64),
                    )
                )
        finally:
            reader.close()

        # Optional fused Draft Tail via libepilogue.so (run_ag_draft_tail_mte:
        # mHC collapse + RMSNorm + MXFP8 lm_head + 5-step Cube Markov + MTE Top-1, 0 HCCL)
        self.enable_draft_tail = os.environ.get("MK_TPOT41_DRAFT_TAIL", "0") == "1"
        self._tail_ready = False
        self._last_tail_state: tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None
        self._debug_draft = os.environ.get("MK_TPOT41_DEBUG_DRAFT", "0") == "1"
        self._debug_step = 0
        self._debug_orig_x: torch.Tensor | None = None
        self._debug_tp_x: torch.Tensor | None = None
        self._debug_stage_outs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if self.enable_draft_tail:
            self._init_draft_tail(model)

        gc.collect()
        torch.npu.empty_cache()
        if self.rank == 0:
            free_gb, total_gb = (x / (1024**3) for x in torch.npu.mem_get_info())
            print(
                f"[sgl_npu_mega][tpot41] Packed 3 DSpark Draft stages (PA-DraftAttn + DraftMoE"
                f"{' + FusedDraftTail(epilogue)' if self.enable_draft_tail and hasattr(self, 'tail_fn') else ''}) in "
                f"{time.perf_counter() - t0:.1f}s | HBM used={total_gb - free_gb:.2f}/{total_gb:.2f} GiB",
                flush=True,
            )

    def _init_draft_tail(self, model: Any) -> None:
        epi_so = self.build_dir / "libepilogue.so"
        lm_head = getattr(model, "lm_head", None)
        mh = getattr(model, "markov_head", None)
        if not epi_so.is_file() or lm_head is None or mh is None:
            return
        if int(getattr(mh, "markov_rank", 0)) != 256:
            return
        shard = getattr(lm_head, "shard_indices", None)
        if shard is None:
            return
        v_start = int(shard.org_vocab_start_index)
        v_end = int(shard.org_vocab_end_index)
        n_local = v_end - v_start
        if n_local < 32 or (n_local & 31) != 0 or n_local > 16384:
            return
        dev = self.device
        self.epi_lib = ct.CDLL(str(epi_so.resolve(strict=True)))
        self.epi_lib.ag_epilogue_ws_bytes.argtypes = []
        self.epi_lib.ag_epilogue_ws_bytes.restype = ct.c_uint32
        u32, f32 = ct.c_uint32, ct.c_float
        self.tail_fn = self.epi_lib.run_ag_draft_tail_mte
        self.tail_fn.argtypes = (
            [_PTR] * 16 + [u32, u32, u32, u32, f32, u32, u32, u32, u32, ct.POINTER(_PTR), _PTR]
        )
        self.tail_fn.restype = ct.c_int
        self.tail_fn_ptr = ct.cast(self.tail_fn, _PTR).value

        w_local = lm_head.weight.data[:n_local].to(torch.float32)
        raw, scales = _quantize_e4m3_e8m0(w_local)
        # epilogue.asc expects interleaved per-tile [sb_mx | b_mx] (pack_head_mx8, stride 168960B/tile)
        nt, kt, n16 = n_local // 32, D // 256, 2
        b_mx = (
            raw.reshape(nt, n16, 16, kt, 8, 32)
            .permute(0, 3, 4, 1, 2, 5)
            .contiguous()
            .view(nt, kt * 32 * 256)
        )
        sb_mx = (
            scales.reshape(nt, n16, 16, kt, 4, 2)
            .permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .view(nt, kt * (32 * 256) // 32)
        )
        packed = torch.cat([sb_mx, b_mx], dim=1).contiguous()
        self.tail_lm_b = packed
        self.tail_lm_sb = packed[:, : sb_mx.size(1)]
        del w_local, raw, scales, b_mx, sb_mx

        self.tail_markov_embed = mh.markov_w1.weight.data.contiguous()
        self.tail_embed_is_fp32 = 1 if self.tail_markov_embed.dtype == torch.float32 else 0
        # Pad markov_w2 local slice to 16384 rows (32 AIC * 512 rows/AIC) for safe preload
        mh_bf16 = _alloc_aligned((16384, 256), torch.bfloat16, dev, 64)
        mh_bf16.zero_()
        mh_bf16[:n_local].copy_(mh.markov_w2.weight.data[v_start:v_end].to(torch.bfloat16))
        self.tail_markov_head_bf16 = mh_bf16

        self.tail_norm_f32 = _alloc_aligned((D,), torch.float32, dev, 64)
        self.tail_norm_f32.copy_(model.stages[-1].norm.weight.data.float())
        ws_bytes = int(self.epi_lib.ag_epilogue_ws_bytes())
        self.tail_ws = _alloc_aligned((max(ws_bytes, 4608 * 1024),), torch.uint8, dev, 512)
        self.tail_ws.zero_()
        self.tail_anchor_i64 = _alloc_aligned((8,), torch.int64, dev, 64)
        self.tail_dummy_x = _alloc_aligned((40, D), torch.bfloat16, dev, 64)
        self.tail_n_local = n_local
        self.tail_offset = v_start
        self.tail_eps = float(getattr(model, "norm_eps", 1e-6))

        # Wave-14E #5: MXFP4 multi-batch Draft Tail with exact per-step Top-8/16 BF16 rescore (0 extra HBM if shared)
        self.tail_mx4_fn = None
        self.tail_mx4_fn_ptr = 0
        self.tail_lm_b_mx4 = None
        self.tail_lm_w_bf16 = None
        mx4_fn = getattr(self.epi_lib, "run_ag_draft_tail_mx4_mb", None)
        if (
            os.environ.get("MK_TPOT41_DRAFT_TAIL_MX4", "1") == "1"
            and mx4_fn is not None
            and lm_head.weight.data.dtype == torch.bfloat16
            and lm_head.weight.data.is_contiguous()
            and (not self.opcmd.enabled or self.opcmd.has_draft_tail_mx4_mb)
        ):
            mx4_fn.argtypes = [ct.POINTER(_PTR), u32, u32, u32, f32, u32, ct.POINTER(_PTR), _PTR]
            mx4_fn.restype = ct.c_int
            shared_mx4 = getattr(lm_head, "_tpot41_lm_b_mx4", None)
            if shared_mx4 is not None and shared_mx4.device == dev:
                self.tail_lm_b_mx4 = shared_mx4
            else:
                n_pad4 = ((n_local + 63) // 64) * 64
                w_pad4 = lm_head.weight.data[:n_local].to(torch.float32)
                if n_pad4 != n_local:
                    w_pad4 = torch.nn.functional.pad(w_pad4, (0, 0, 0, n_pad4 - n_local))
                raw4, sc4 = _quantize_e2m1_e8m0(w_pad4)
                nt4, kt4 = n_pad4 // 64, D // 512
                wb4 = (
                    raw4.reshape(nt4, 4, 16, kt4, 8, 32)
                    .permute(0, 3, 4, 1, 2, 5)
                    .contiguous()
                    .view(nt4, kt4 * 16384)
                )
                ws4 = (
                    sc4.reshape(nt4, 4, 16, kt4, 8, 2)
                    .permute(0, 3, 1, 4, 2, 5)
                    .contiguous()
                    .view(nt4, kt4 * 1024)
                )
                self.tail_lm_b_mx4 = torch.cat([ws4, wb4], dim=1).contiguous()
                del w_pad4, raw4, sc4, wb4, ws4
            self.tail_lm_w_bf16 = lm_head.weight.data[:n_local]
            self.tail_mx4_fn = mx4_fn
            self.tail_mx4_fn_ptr = ct.cast(mx4_fn, _PTR).value
            mx4_ws_fn = getattr(self.epi_lib, "ag_draft_tail_mx4_mb_ws_bytes", None)
            if mx4_ws_fn is not None:
                mx4_ws_fn.argtypes = []
                mx4_ws_fn.restype = ct.c_uint64
                need_ws = int(mx4_ws_fn())
                if need_ws > int(self.tail_ws.numel()):
                    self.tail_ws = _alloc_aligned((need_ws,), torch.uint8, dev, 512)
                    self.tail_ws.zero_()
            if self.rank == 0:
                sh_lbl = "shared lm_b_mx4 (0 extra HBM)" if shared_mx4 is not None else "+44 MB"
                print(
                    f"[sgl_npu_mega][tpot41] Ready: DraftTail MX4 MB ({sh_lbl}, N={n_local}, exact BF16 rescore)",
                    flush=True,
                )

    def attach_draft_sampler(self, sampler: Any) -> bool:
        """Hook ``DsparkDraftSampler._markov_block`` for bs=1 greedy draft via ``run_ag_draft_tail_mte``."""
        if not self.enable_draft_tail or not hasattr(self, "tail_fn"):
            return False
        if getattr(sampler, "_tpot41_tail_hooked", False):
            return True
        if (
            not getattr(sampler, "greedy_draft", False)
            or int(getattr(sampler, "gamma", 0)) != 5
            or getattr(sampler, "confidence_out", None) is not None
            or getattr(sampler, "acceptance_estimator", None) is not None
        ):
            if self.rank == 0:
                print(
                    f"[sgl_npu_mega][tpot41] Skipping FusedDraftTail hook "
                    f"(greedy_draft={getattr(sampler, 'greedy_draft', None)}, "
                    f"gamma={getattr(sampler, 'gamma', None)}, "
                    f"conf={getattr(sampler, 'confidence_out', None) is not None})",
                    flush=True,
                )
            return False

        rt = self
        orig_markov_block = sampler._markov_block

        def _is_mb_state(state, bs: int) -> bool:
            return (
                2 <= bs <= 8
                and isinstance(state, tuple)
                and len(state) == 5
                and state[0] == "mb"
                and state[3] == bs
                and state[4] == bs * 5
            )

        def _is_bs1_state(state, bs: int) -> bool:
            return (
                bs == 1
                and state is not None
                and not (isinstance(state, tuple) and len(state) == 5 and state[0] == "mb")
            )

        def _run_fused_tail_mb(self_s, anchor, bs: int, state, opt_block_ptr: int = 0, keep_vids=None):
            _, dh, dpre, _, t = state
            rt.tail_anchor_i64[:bs].copy_(anchor.reshape(-1)[:bs])
            out_tokens = self_s.out[:t]
            rank, win_arr = rt.reducer.windows()
            if rt.tail_mx4_fn is not None and rt.tail_lm_b_mx4 is not None:
                b_flags = (t & 0xFF) | (5 << 8) | ((1 << 16) if rt.tail_embed_is_fp32 else 0)
                p14 = (_PTR * 14)(
                    dh.data_ptr(),
                    dpre.data_ptr(),
                    rt.tail_norm_f32.data_ptr(),
                    rt.tail_lm_b_mx4.data_ptr(),
                    rt.tail_lm_w_bf16.data_ptr() if rt.tail_lm_w_bf16 is not None else 0,
                    rt.tail_anchor_i64.data_ptr(),
                    rt.tail_markov_embed.data_ptr(),
                    rt.tail_markov_head_bf16.data_ptr(),
                    out_tokens.data_ptr(),
                    opt_block_ptr,
                    0,
                    0,
                    0,
                    rt.tail_ws.data_ptr(),
                )
                if rt.opcmd.enabled and rt.opcmd.has_draft_tail_mx4_mb:
                    rt._opcmd_keep.extend((dh, dpre, out_tokens))
                    if keep_vids is not None:
                        rt._opcmd_keep.append(keep_vids)
                    rc = rt.opcmd.lib.opcmd_draft_tail_mx4_mb(
                        rt.tail_mx4_fn_ptr,
                        p14,
                        b_flags, rt.tail_n_local, rt.tail_offset, rt.tail_eps,
                        rank, win_arr,
                    )
                else:
                    stream = int(torch.npu.current_stream(rt.device).npu_stream)
                    rc = rt.tail_mx4_fn(
                        p14, b_flags, rt.tail_n_local, rt.tail_offset, rt.tail_eps,
                        rank, win_arr, _PTR(stream),
                    )
                if rc != 0:
                    raise RuntimeError(f"run_ag_draft_tail_mx4_mb (bs={bs}) failed (rc={rc})")
                return out_tokens.view(bs, 5), None
            if rt.opcmd.enabled and rt.opcmd.has_draft_tail:
                rt._opcmd_keep.extend((dh, dpre, out_tokens))
                if keep_vids is not None:
                    rt._opcmd_keep.append(keep_vids)
                p16 = (_PTR * 16)(
                    dh.data_ptr(),
                    dh.data_ptr(),
                    dpre.data_ptr(),
                    dpre.data_ptr(),
                    dpre.data_ptr(),
                    rt.tail_norm_f32.data_ptr(),
                    rt.tail_lm_b.data_ptr(),
                    rt.tail_lm_sb.data_ptr(),
                    rt.tail_anchor_i64.data_ptr(),
                    rt.tail_markov_embed.data_ptr(),
                    rt.tail_markov_head_bf16.data_ptr(),
                    out_tokens.data_ptr(),
                    opt_block_ptr,
                    0,
                    0,
                    rt.tail_ws.data_ptr(),
                )
                rc = rt.opcmd.lib.opcmd_draft_tail_mte(
                    rt.tail_fn_ptr,
                    p16,
                    t, 5, 1, 0, rt.tail_eps,
                    rt.tail_n_local, rt.tail_offset, rt.tail_embed_is_fp32,
                    rank, win_arr,
                )
            else:
                stream = int(torch.npu.current_stream(rt.device).npu_stream)
                rc = rt.tail_fn(
                    dh.data_ptr(),
                    dh.data_ptr(),
                    dpre.data_ptr(),
                    dpre.data_ptr(),
                    dpre.data_ptr(),
                    rt.tail_norm_f32.data_ptr(),
                    rt.tail_lm_b.data_ptr(),
                    rt.tail_lm_sb.data_ptr(),
                    rt.tail_anchor_i64.data_ptr(),
                    rt.tail_markov_embed.data_ptr(),
                    rt.tail_markov_head_bf16.data_ptr(),
                    out_tokens.data_ptr(),
                    opt_block_ptr,
                    0,
                    0,
                    rt.tail_ws.data_ptr(),
                    t, 5, 1, 0, rt.tail_eps,
                    rt.tail_n_local, rt.tail_offset, rt.tail_embed_is_fp32,
                    rank, win_arr, _PTR(stream),
                )
            if rc != 0:
                raise RuntimeError(f"run_ag_draft_tail_mte (mb bs={bs}) failed (rc={rc})")
            return out_tokens.view(bs, 5), None

        def _run_fused_tail_bs1(self_s, anchor, state, opt_block_ptr: int = 0, keep_vids=None):
            dh, pending, dpre = state
            rt.tail_anchor_i64[:1].copy_(anchor.reshape(-1)[:1])
            out_tokens = self_s.out[:5]
            rank, win_arr = rt.reducer.windows()
            if rt.opcmd.enabled and rt.opcmd.has_draft_tail:
                rt._opcmd_keep.append(out_tokens)
                if keep_vids is not None:
                    rt._opcmd_keep.append(keep_vids)
                p16 = (_PTR * 16)(
                    dh.data_ptr(),
                    pending[0].data_ptr(),
                    pending[1].data_ptr(),
                    pending[2].data_ptr(),
                    dpre.data_ptr(),
                    rt.tail_norm_f32.data_ptr(),
                    rt.tail_lm_b.data_ptr(),
                    rt.tail_lm_sb.data_ptr(),
                    rt.tail_anchor_i64.data_ptr(),
                    rt.tail_markov_embed.data_ptr(),
                    rt.tail_markov_head_bf16.data_ptr(),
                    out_tokens.data_ptr(),
                    opt_block_ptr,
                    0,
                    0,
                    rt.tail_ws.data_ptr(),
                )
                rc = rt.opcmd.lib.opcmd_draft_tail_mte(
                    rt.tail_fn_ptr,
                    p16,
                    5, 5, 1, 1, rt.tail_eps,
                    rt.tail_n_local, rt.tail_offset, rt.tail_embed_is_fp32,
                    rank, win_arr,
                )
            else:
                stream = int(torch.npu.current_stream(rt.device).npu_stream)
                rc = rt.tail_fn(
                    dh.data_ptr(),
                    pending[0].data_ptr(),
                    pending[1].data_ptr(),
                    pending[2].data_ptr(),
                    dpre.data_ptr(),
                    rt.tail_norm_f32.data_ptr(),
                    rt.tail_lm_b.data_ptr(),
                    rt.tail_lm_sb.data_ptr(),
                    rt.tail_anchor_i64.data_ptr(),
                    rt.tail_markov_embed.data_ptr(),
                    rt.tail_markov_head_bf16.data_ptr(),
                    out_tokens.data_ptr(),
                    opt_block_ptr,
                    0,
                    0,
                    rt.tail_ws.data_ptr(),
                    5, 5, 1, 1, rt.tail_eps,
                    rt.tail_n_local, rt.tail_offset, rt.tail_embed_is_fp32,
                    rank, win_arr, _PTR(stream),
                )
            if rc != 0:
                raise RuntimeError(f"run_ag_draft_tail_mte failed (rc={rc})")
            return out_tokens.view(1, 5), None

        def _tpot41_markov_block(self_s, model_hidden, sample_hidden, anchor, bs: int):
            state = rt._last_tail_state
            rt._last_tail_state = None
            if _is_mb_state(state, bs):
                return _run_fused_tail_mb(self_s, anchor, bs, state)
            if _is_bs1_state(state, bs):
                dbg_orig_x = rt._debug_orig_x
                dbg_tp_x = rt._debug_tp_x
                t_orig_orig = t_orig_tp = None
                if (
                    rt._debug_draft
                    and not torch.npu.is_current_stream_capturing()
                    and dbg_orig_x is not None
                    and dbg_tp_x is not None
                ):
                    rt._debug_orig_x = None
                    rt._debug_tp_x = None
                    orig_markov_block(dbg_orig_x, dbg_orig_x.view(1, 5, -1), anchor, 1)
                    t_orig_orig = self_s.out[:5].clone()
                    orig_markov_block(dbg_tp_x, dbg_tp_x.view(1, 5, -1), anchor, 1)
                    t_orig_tp = self_s.out[:5].clone()
                out_view, conf = _run_fused_tail_bs1(self_s, anchor, state)
                if t_orig_orig is not None and rt.rank == 0:
                    torch.npu.synchronize()
                    print(
                        f"[DEBUG_DRAFT][TAIL] anchor={anchor.reshape(-1).tolist()} | "
                        f"orig_tail(orig_x)={t_orig_orig.tolist()} | "
                        f"orig_tail(tp_x)={t_orig_tp.tolist()} | "
                        f"tp_tail(tp_x)={self_s.out[:5].tolist()}",
                        flush=True,
                    )
                return out_view, conf
            return orig_markov_block(model_hidden, sample_hidden, anchor, bs)

        sampler._markov_block = types.MethodType(_tpot41_markov_block, sampler)
        fast_draft_sampler = os.environ.get("MK_TPOT41_FAST_DRAFT_SAMPLER", "1") == "1"
        if fast_draft_sampler:
            if not torch.npu.is_current_stream_capturing():
                sampler.params.temperatures.fill_(1.0)
                sampler.params.greedy_mask.fill_(True)
                sampler.params.step_temperatures.fill_(0.0)
            params_dirty = [False]
            zero_f32 = torch.zeros((), dtype=torch.float32, device=rt.device)
            logged_fast_call = [False]
            orig_prepare_step = sampler.prepare_step

            def _tpot41_prepare_step(self_s, *, bs: int, sampling_info) -> None:
                orig_prepare_step(bs=bs, sampling_info=sampling_info)
                if sampling_info.facts.all_greedy:
                    if params_dirty[0]:
                        self_s.params.temperatures.fill_(1.0)
                        self_s.params.greedy_mask.fill_(True)
                        self_s.params.step_temperatures.fill_(0.0)
                        params_dirty[0] = False
                else:
                    temps = self_s.params.temperatures[:bs]
                    gmask = self_s.params.greedy_mask[:bs]
                    stemps = self_s.params.step_temperatures[:bs]
                    torch.clamp(
                        sampling_info.temperatures.view(-1)[:bs].to(torch.float32),
                        min=1e-5,
                        out=temps,
                    )
                    torch.le(sampling_info.top_ks.view(-1)[:bs], 1, out=gmask)
                    torch.where(gmask, zero_f32, temps, out=stemps)
                    params_dirty[0] = True

            sampler.prepare_step = types.MethodType(_tpot41_prepare_step, sampler)

            sampler_cls = type(sampler)
            if not getattr(sampler_cls, "_tpot41_call_wrapped", False):
                orig_cls_call = sampler_cls.__call__

                def _dispatch_cls_call(self_s, hidden_states, input_ids, req_pool_indices):
                    fast_fn = getattr(self_s, "_tpot41_fast_call", None)
                    if fast_fn is not None:
                        return fast_fn(hidden_states, input_ids, req_pool_indices)
                    return orig_cls_call(self_s, hidden_states, input_ids, req_pool_indices)

                sampler_cls.__call__ = _dispatch_cls_call
                sampler_cls._tpot41_orig_call = orig_cls_call
                sampler_cls._tpot41_call_wrapped = True

            def _tpot41_fast_call(hidden_states, input_ids, req_pool_indices):
                bs = int(hidden_states.shape[0]) // int(sampler.query_token_num)
                state = rt._last_tail_state
                mb_ok = _is_mb_state(state, bs)
                bs1_ok = _is_bs1_state(state, bs) and not rt._debug_draft
                if (
                    (mb_ok or bs1_ok)
                    and sampler.greedy_draft
                    and sampler.confidence_out is None
                    and sampler.acceptance_estimator is None
                ):
                    rt._last_tail_state = None
                    anchor = input_ids.view(bs, sampler.query_token_num)[:, 0]
                    vids = sampler.verify_ids
                    can_inline_vids = (
                        vids is not None
                        and vids.dtype == torch.int64
                        and vids.is_contiguous()
                        and int(vids.shape[0]) >= bs
                        and int(vids.shape[1]) == 6
                    )
                    opt_block_ptr = vids.data_ptr() if can_inline_vids else 0
                    keep_vids = vids if can_inline_vids else None
                    if mb_ok:
                        _run_fused_tail_mb(sampler, anchor, bs, state, opt_block_ptr=opt_block_ptr, keep_vids=keep_vids)
                    else:
                        _run_fused_tail_bs1(sampler, anchor, state, opt_block_ptr=opt_block_ptr, keep_vids=keep_vids)
                    if vids is not None and not can_inline_vids:
                        torch.cat(
                            [anchor.view(bs, 1), sampler.out[: bs * 5].view(bs, 5)],
                            dim=1,
                            out=vids[:bs],
                        )
                    if not logged_fast_call[0] and rt.rank == 0:
                        logged_fast_call[0] = True
                        print(
                            f"[sgl_npu_mega][tpot41] ACTIVE: Fast Greedy DraftSampler.__call__ bypass "
                            f"(bs={bs}, inline_verify_ids={can_inline_vids}, skips resolve_draft_params_by_slot!)",
                            flush=True,
                        )
                    return None
                params_dirty[0] = True
                return sampler_cls._tpot41_orig_call(sampler, hidden_states, input_ids, req_pool_indices)

            sampler._tpot41_fast_call = _tpot41_fast_call
        sampler._tpot41_tail_hooked = True
        self._tail_ready = True
        if self.rank == 0:
            print(
                f"[sgl_npu_mega][tpot41] Hooked FusedDraftTail (run_ag_draft_tail_mte, "
                f"N={self.tail_n_local}, offset={self.tail_offset}, fast_call={fast_draft_sampler}, 0 HCCL)",
                flush=True,
            )
        return True

    def run_all_stages_5(
        self, h0: torch.Tensor, positions: torch.Tensor, forward_batch: Any
    ) -> torch.Tensor:
        from sglang.srt.hardware_backend.npu.dsv4 import dsv4_mhc
        from sglang.srt.model_executor.forward_context import (
            get_attn_backend,
            get_token_to_kv_pool,
        )
        from sglang.srt.models import deepseek_v4_mhc as mhc

        stream = int(torch.npu.current_stream(self.device).npu_stream)
        rank, win_arr = self.reducer.windows()
        self.pa_pos_i64[:5].copy_(positions.reshape(-1)[:5])
        attn_backend = get_attn_backend()
        fm = attn_backend.forward_metadata
        pool = get_token_to_kv_pool()
        swa_pt = fm.swa_page_table
        if swa_pt.dtype != torch.int32 or not swa_pt.is_contiguous():
            swa_pt = swa_pt.to(torch.int32).contiguous()
        sh = self.attn_shared

        dh = h0.reshape(5, 1, 4, D).contiguous()
        if self.opcmd.enabled:
            self._opcmd_keep.extend((dh, swa_pt))
        dpre = self.onehot_5
        pending = None
        if self._debug_draft and not torch.npu.is_current_stream_capturing():
            self._debug_stage_outs = []
        for s_idx, ent in enumerate(self.stage_entries):
            ori_kv = pool.get_swa_buffer(ent["layer_id"]).view(torch.uint8)
            row_bytes = int(ori_kv.shape[-1])
            aw = ent["attn_w"]
            if pending is None:
                merge_mode = 0
                x_ptr = post_ptr = comb_ptr = 0
            else:
                merge_mode = 1
                x_in, post_in, comb_in = pending
                x_ptr, post_ptr, comb_ptr = x_in.data_ptr(), post_in.data_ptr(), comb_in.data_ptr()

            use_inline_v4 = self.enable_draft_inline_pa_ori and row_bytes == 608
            if use_inline_v4:
                aptrs45 = (_PTR * 45)(
                    0,
                    aw["b_in"].data_ptr(), aw["sb_in"].data_ptr(),
                    ent["q_norm"].data_ptr(), ent["kv_norm"].data_ptr(),
                    aw["b_q"].data_ptr(), aw["sb_q"].data_ptr(),
                    aw["b_a"].data_ptr(), aw["sb_a"].data_ptr(),
                    aw["b_b"].data_ptr(), aw["sb_b"].data_ptr(),
                    self.pa_ring.data_ptr(), self.rope_table.data_ptr(), ent["sink"].data_ptr(),
                    ent["attn_out_f32"].data_ptr(),
                    sh["a_x"].data_ptr(), sh["sa_x"].data_ptr(),
                    sh["both_f32"].data_ptr(),
                    sh["a_qr"].data_ptr(), sh["sa_qr"].data_ptr(),
                    sh["q_f32"].data_ptr(),
                    sh["new_kv"].data_ptr(),
                    sh["tmp_attn"].data_ptr(),
                    sh["a_mix"].data_ptr(), sh["sa_mix"].data_ptr(),
                    sh["down_f32"].data_ptr(),
                    sh["a_down"].data_ptr(), sh["sa_down"].data_ptr(),
                    dh.data_ptr(), dpre.data_ptr(), ent["fn_dual"].data_ptr(),
                    x_ptr, post_ptr, comb_ptr,
                    ent["hc_base"].data_ptr(), ent["hc_scale"].data_ptr(), ent["hc_norm"].data_ptr(),
                    ent["attn_res_out"].data_ptr(),
                    ent["attn_next_pre"].data_ptr(), ent["attn_next_post"].data_ptr(), ent["attn_next_comb"].data_ptr(),
                    sh["tmp_hc"].data_ptr(),
                    ori_kv.data_ptr(), swa_pt.data_ptr(), self.pa_lut_fp8.data_ptr(),
                )
                if self.opcmd.enabled:
                    rc = self.opcmd.lib.opcmd_draft_attn_pa_ori_comm(
                        self.attn_pa_ori_fn_ptr,
                        aptrs45, self.pa_pos_i64.data_ptr(), self.pa_win_mask.data_ptr(),
                        int(swa_pt.shape[1]), 0, self.max_rope_pos, 5, merge_mode,
                        ent["eps"], ent["hc_eps"], ent["hc_rms_eps"], ent["hc_rounds"],
                        rank, win_arr,
                    )
                else:
                    rc = self.attn_pa_ori_fn(
                        aptrs45, self.pa_pos_i64.data_ptr(), self.pa_win_mask.data_ptr(),
                        int(swa_pt.shape[1]), 0, self.max_rope_pos, 5, merge_mode,
                        ent["eps"], ent["hc_eps"], ent["hc_rms_eps"], ent["hc_rounds"],
                        rank, win_arr, stream,
                    )
                if rc != 0:
                    raise RuntimeError(f"draft_attn_hc_pa_ori_comm failed at stage {s_idx} (rc={rc})")
                if (
                    os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                    and not self._draft_inline_pa_ori_verified
                    and not torch.npu.is_current_stream_capturing()
                ):
                    self._draft_inline_pa_ori_verified = True
                    out_inl = ent["attn_out_f32"].clone()
                    ring_inl = self.pa_ring.clone()
                    mask_inl = self.pa_win_mask.clone()
                    aptrs42 = (_PTR * 42)(*[aptrs45[i] for i in range(42)])
                    if self.opcmd.enabled:
                        rc_g = self.opcmd.lib.opcmd_pa_gather_ori(
                            self.pa_gather_ori_v4_ptr,
                            ori_kv.data_ptr(), swa_pt.data_ptr(), self.pa_pos_i64.data_ptr(),
                            self.pa_lut_fp8.data_ptr(), self.pa_ring.data_ptr(), self.pa_win_mask.data_ptr(),
                            int(swa_pt.shape[1]),
                        )
                        rc_a = self.opcmd.lib.opcmd_draft_attn_pa_comm(
                            self.attn_pa_fn_ptr,
                            aptrs42, self.pa_pos_i64.data_ptr(), self.pa_win_mask.data_ptr(),
                            0, self.max_rope_pos, 5, merge_mode,
                            ent["eps"], ent["hc_eps"], ent["hc_rms_eps"], ent["hc_rounds"],
                            rank, win_arr,
                        )
                    else:
                        rc_g = self.pa_gather_ori_v4_fn(
                            ori_kv.data_ptr(), swa_pt.data_ptr(), self.pa_pos_i64.data_ptr(),
                            self.pa_lut_fp8.data_ptr(), self.pa_ring.data_ptr(), self.pa_win_mask.data_ptr(),
                            int(swa_pt.shape[1]), stream,
                        )
                        rc_a = self.attn_pa_fn(
                            aptrs42, self.pa_pos_i64.data_ptr(), self.pa_win_mask.data_ptr(),
                            0, self.max_rope_pos, 5, merge_mode,
                            ent["eps"], ent["hc_eps"], ent["hc_rms_eps"], ent["hc_rounds"],
                            rank, win_arr, stream,
                        )
                    if self.rank == 0:
                        o_err = float((out_inl - ent["attn_out_f32"]).abs().max().item())
                        r_err = float((ring_inl.float() - self.pa_ring.float()).abs().max().item())
                        m_err = float((mask_inl - self.pa_win_mask).abs().max().item())
                        print(
                            f"[sgl_npu_mega][s6_parity] DRAFT_INLINE_PA_ORI S{s_idx} (rc={rc_g}/{rc_a}): "
                            f"out_err={o_err:.6f} ring_err={r_err:.6f} mask_err={m_err:.6f}",
                            flush=True,
                        )
            else:
                if row_bytes == 608:
                    if self.pa_gather_ori_v4_fn is None:
                        raise RuntimeError(
                            "Draft ori_kv is 608B (V4_FP8) but libpa_kv_bridge.so lacks run_pa_gather_ori_kv_v4"
                        )
                    gather_fn, gather_ptr = self.pa_gather_ori_v4_fn, self.pa_gather_ori_v4_ptr
                elif row_bytes == 544:
                    gather_fn, gather_ptr = self.pa_gather_ori_fn, self.pa_gather_ori_ptr
                else:
                    raise RuntimeError(f"Unsupported Draft ori_kv row width: {row_bytes} bytes")
                if self.opcmd.enabled:
                    rc = self.opcmd.lib.opcmd_pa_gather_ori(
                        gather_ptr,
                        ori_kv.data_ptr(), swa_pt.data_ptr(), self.pa_pos_i64.data_ptr(),
                        self.pa_lut_fp8.data_ptr(), self.pa_ring.data_ptr(), self.pa_win_mask.data_ptr(),
                        int(swa_pt.shape[1]),
                    )
                else:
                    rc = gather_fn(
                        ori_kv.data_ptr(),
                        swa_pt.data_ptr(),
                        self.pa_pos_i64.data_ptr(),
                        self.pa_lut_fp8.data_ptr(),
                        self.pa_ring.data_ptr(),
                        self.pa_win_mask.data_ptr(),
                        int(swa_pt.shape[1]),
                        stream,
                    )
                if rc != 0:
                    raise RuntimeError(f"Draft run_pa_gather_ori_kv (row={row_bytes}B) failed at stage {s_idx} (rc={rc})")

                aptrs = (_PTR * 42)(
                    0,
                    aw["b_in"].data_ptr(), aw["sb_in"].data_ptr(),
                    ent["q_norm"].data_ptr(), ent["kv_norm"].data_ptr(),
                    aw["b_q"].data_ptr(), aw["sb_q"].data_ptr(),
                    aw["b_a"].data_ptr(), aw["sb_a"].data_ptr(),
                    aw["b_b"].data_ptr(), aw["sb_b"].data_ptr(),
                    self.pa_ring.data_ptr(), self.rope_table.data_ptr(), ent["sink"].data_ptr(),
                    ent["attn_out_f32"].data_ptr(),
                    sh["a_x"].data_ptr(), sh["sa_x"].data_ptr(),
                    sh["both_f32"].data_ptr(),
                    sh["a_qr"].data_ptr(), sh["sa_qr"].data_ptr(),
                    sh["q_f32"].data_ptr(),
                    sh["new_kv"].data_ptr(),
                    sh["tmp_attn"].data_ptr(),
                    sh["a_mix"].data_ptr(), sh["sa_mix"].data_ptr(),
                    sh["down_f32"].data_ptr(),
                    sh["a_down"].data_ptr(), sh["sa_down"].data_ptr(),
                    dh.data_ptr(), dpre.data_ptr(), ent["fn_dual"].data_ptr(),
                    x_ptr, post_ptr, comb_ptr,
                    ent["hc_base"].data_ptr(), ent["hc_scale"].data_ptr(), ent["hc_norm"].data_ptr(),
                    ent["attn_res_out"].data_ptr(),
                    ent["attn_next_pre"].data_ptr(), ent["attn_next_post"].data_ptr(), ent["attn_next_comb"].data_ptr(),
                    sh["tmp_hc"].data_ptr(),
                )
                if self.opcmd.enabled:
                    rc = self.opcmd.lib.opcmd_draft_attn_pa_comm(
                        self.attn_pa_fn_ptr,
                        aptrs, self.pa_pos_i64.data_ptr(), self.pa_win_mask.data_ptr(),
                        0, self.max_rope_pos, 5, merge_mode,
                        ent["eps"], ent["hc_eps"], ent["hc_rms_eps"], ent["hc_rounds"],
                        rank, win_arr,
                    )
                else:
                    rc = self.attn_pa_fn(
                        aptrs, self.pa_pos_i64.data_ptr(), self.pa_win_mask.data_ptr(),
                        0, self.max_rope_pos, 5, merge_mode,
                        ent["eps"], ent["hc_eps"], ent["hc_rms_eps"], ent["hc_rounds"],
                        rank, win_arr, stream,
                    )
                if rc != 0:
                    raise RuntimeError(f"draft_attn_hc_pa_comm failed at stage {s_idx} (rc={rc})")

            dh_mid = dh if merge_mode == 0 else ent["attn_res_out"]
            fv = ent["ffn_v"]
            fptrs = ent["ffn_ptrs"]
            for slot, key, ten in (
                (24, "h_in", dh_mid),
                (25, "attn_in", ent["attn_out_f32"]),
                (26, "post_in", ent["attn_next_post"]),
                (27, "comb_in", ent["attn_next_comb"]),
                (28, "pre_in", ent["attn_next_pre"]),
            ):
                if ten.is_contiguous() and (ten.data_ptr() & 63) == 0:
                    fptrs[slot] = ten.data_ptr()
                else:
                    fv[key].copy_(ten)
                    fptrs[slot] = fv[key].data_ptr()
            if self.opcmd.enabled:
                rc = self.opcmd.lib.opcmd_draft_ffn(
                    self.ffn_fn_ptr, fptrs, 5, rank, *ent["ffn_scalars"], win_arr
                )
            else:
                rc = self.ffn_fn(fptrs, 5, rank, *ent["ffn_scalars"], win_arr, _PTR(stream))
            if rc != 0:
                raise RuntimeError(f"project_draft_ffn_tp8_ext failed at stage {s_idx} (rc={rc})")

            dh = fv["res"]
            dpre = fv["next_pre"]
            pending = (fv["out"], fv["next_post"], fv["next_comb"])
            if self._debug_draft and not torch.npu.is_current_stream_capturing():
                st_res = dsv4_mhc.post_torch(
                    pending[0].view(5, D).to(torch.bfloat16),
                    dh.view(5, 4, D),
                    pending[1][:5].view(5, 4),
                    pending[2].view(5, 4, 4),
                )
                self._debug_stage_outs.append(
                    (ent["attn_out_f32"].view(5, D).clone(), st_res.clone(), dpre[:5].view(5, 4).clone(), self.pa_ring.clone(), self.pa_win_mask.clone())
                )

        if self._tail_ready and (torch.npu.is_current_stream_capturing() or self._debug_draft):
            self._last_tail_state = (dh, pending, dpre)
            if self._debug_draft and not torch.npu.is_current_stream_capturing():
                x_coll = dsv4_mhc.post_torch(
                    pending[0].view(5, D).to(torch.bfloat16),
                    dh.view(5, 4, D),
                    pending[1][:5].view(5, 4),
                    pending[2].view(5, 4, 4),
                )
                self._debug_tp_x = mhc.combine_premix(x_coll, dpre[:5].view(5, 4)).clone()
            return self.tail_dummy_x[:5]

        self._last_tail_state = None
        x_out = dsv4_mhc.post_torch(
            pending[0].view(5, D).to(torch.bfloat16),
            dh.view(5, 4, D),
            pending[1][:5].view(5, 4),
            pending[2].view(5, 4, 4),
        )
        return mhc.combine_premix(x_out, dpre[:5].view(5, 4))

    def run_all_stages_mb(
        self, h0: torch.Tensor, positions: torch.Tensor, forward_batch: Any
    ) -> torch.Tensor:
        """Run all 3 DSpark Draft stages in multi-batch (2 <= bs <= 8, T = bs * 5 <= 40, 0 HCCL)."""
        from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
        from sglang.srt.models import deepseek_v4_mhc as mhc

        bs = int(forward_batch.batch_size)
        t = int(h0.shape[0])
        n_tok = t // bs
        attn_backend = get_attn_backend()
        fm = attn_backend.forward_metadata
        pool = get_token_to_kv_pool()
        swa_pt = fm.swa_page_table
        # W8b-2: For bs > 1 during Draft capture, run 1-AIV replay_meta_batch INSIDE Draft Graph!
        if (
            bs > 1
            and torch.npu.is_current_stream_capturing()
            and os.environ.get("MK_TPOT41_INGRAPH_REPLAY_META", "1") == "1"
            and getattr(self, "pa_opt41_meta_batch_fn", None) is not None
            and swa_pt is not None
            and swa_pt.dtype == torch.int32
            and swa_pt.is_contiguous()
            and int(swa_pt.shape[0]) >= bs
            and getattr(forward_batch, "req_pool_indices", None) is not None
            and getattr(forward_batch, "seq_lens", None) is not None
        ):
            full_to_swa_ig = getattr(attn_backend, "full_to_swa_index_mapping", None)
            if full_to_swa_ig is not None:
                ps_ig = int(attn_backend.page_size)
                cap_pg_ig = int(swa_pt.shape[1])
                max_pg_ig = min(
                    (int(attn_backend.req_to_token.shape[1]) + ps_ig - 1) // ps_ig,
                    cap_pg_ig,
                )
                used_dig = _call_opt41_replay_meta_batch(
                    self.opcmd, self.pa_opt41_meta_batch_fn, self.pa_opt41_meta_batch_ptr, self.device,
                    bs=bs,
                    req_to_token=attn_backend.req_to_token,
                    req_pool_indices=forward_batch.req_pool_indices[:bs],
                    full_to_swa_mapping=full_to_swa_ig,
                    out_cache_loc=None,
                    block_tables=None,
                    block_tables_swa=None,
                    swa_page_table=swa_pt,
                    cycle_tbl=None,
                    actual_seq_lengths_kv=None,
                    start_pos=None,
                    seqused=None,
                    live_mask_buf=None,
                    swa_loc_out=None,
                    seq_lens_dev=forward_batch.seq_lens[:bs],
                    page_size=ps_ig,
                    max_seq_pages=max_pg_ig,
                    clear_to_pages=cap_pg_ig,
                    n_tok=int(attn_backend.speculative_num_draft_tokens),
                )
                if used_dig:
                    fm._tpot41_draft_in_graph_replay_meta = True
                    if self.rank == 0:
                        print(
                            f"[sgl_npu_mega][tpot41] CAPTURED: In-Graph Draft Replay FastMeta Batch (bs={bs}, cap_pages={cap_pg_ig})",
                            flush=True,
                        )
        if swa_pt.dtype != torch.int32 or not swa_pt.is_contiguous():
            swa_pt = swa_pt.to(torch.int32).contiguous()

        pos_1d = positions.reshape(-1)
        if pos_1d.dtype == torch.int64 and pos_1d.is_contiguous() and (pos_1d.data_ptr() & 31) == 0:
            pos_t = pos_1d
        else:
            self.mb_attn_pos[:t].copy_(pos_1d[:t])
            pos_t = self.mb_attn_pos

        dh = h0 if (h0.dtype == torch.bfloat16 and h0.is_contiguous() and (h0.data_ptr() & 31) == 0) else h0.to(torch.bfloat16).contiguous()
        dpre: torch.Tensor | None = None
        rank, win_arr = self.reducer.windows()
        use_mte64 = getattr(self.reducer, "has_mb64", False) and os.environ.get("MK_TPOT41_MTE64", "1") == "1"
        use_fuse_exp = (
            use_mte64
            and self.mb_attn_hc_fn is not None
            and os.environ.get("MK_TPOT41_FUSE_ATTN_MOE_EXP", "1") == "1"
        )
        use_fuse_col = (
            use_mte64
            and self.mb_attn_hc_fn is not None
            and os.environ.get("MK_TPOT41_FUSE_MOE_ATTN_COLLAPSE", "0") == "1"
        )
        attn_flags = (
            1 | (1 << 1) | (1 << 5)
            | ((1 << 4) if use_mte64 else 0)
            | ((1 << 7) if use_fuse_exp else 0)
        )  # WithComm | IsV4_608 | WoATN64 | MTE64 | FuseExpand
        moe_flags = (
            1 | 2 | 4
            | (8 if use_mte64 else 0)
            | ((1 << 7) if use_fuse_exp else 0)
            | ((1 << 13) if self.enable_w13_hybrid_fp4 else 0)
        )  # AttnIsBf16 | FusePost | WithComm | MTE64 | PreExpanded | W13HybridFp4
        stream = int(torch.npu.current_stream(self.device).npu_stream)

        for s_idx, ent in enumerate(self.stage_entries):
            pre_ptr = self.mb_onehot_64.data_ptr() if dpre is None else dpre.data_ptr()
            ori_kv = pool.get_swa_buffer(ent["layer_id"]).view(torch.uint8)
            max_ori_slots = int(ori_kv.shape[0] * ori_kv.shape[1])
            aw = ent["attn_w"]
            out_res = self.mb_res_buf[s_idx & 1][:t]
            out_pre = self.mb_pre_buf[s_idx & 1][:t]
            s_attn_flags = attn_flags | ((1 << 12) if (use_fuse_col and s_idx > 0) else 0)
            s_emit_next = use_fuse_col and (s_idx + 1 < len(self.stage_entries))
            s_moe_flags = moe_flags | ((1 << 4) if s_emit_next else 0)

            if self.mb_attn_hc_fn is not None:
                # 1+2 FUSED: Stage-0 mHC + Multi-batch Draft SWA Attention (+ Stage 8b fused MTE64 + mHC Expand!)
                base34_d = (
                    dh.data_ptr(),
                    aw["b_in"].data_ptr(), aw["sb_in"].data_ptr(),
                    ent["q_norm_bf16"].data_ptr(), ent["kv_norm_bf16"].data_ptr(),
                    aw["b_q"].data_ptr(), aw["sb_q"].data_ptr(),
                    aw["b_a"].data_ptr(), aw["sb_a"].data_ptr(),
                    aw["b_b"].data_ptr(), aw["sb_b"].data_ptr(),
                    self.rope_table.data_ptr(), ent["sink"].data_ptr(),
                    self.mb_attn_out.data_ptr(), self.mb_attn_ws.data_ptr(),
                    pos_t.data_ptr(),
                    ori_kv.data_ptr(), swa_pt.data_ptr(), self.pa_lut_fp8.data_ptr(), 0,
                    0, 0, 0, 0, 0,
                    pre_ptr, ent["fn_dual"].data_ptr(),
                    ent["hc_base"].data_ptr(), ent["hc_scale"].data_ptr(), ent["hc_norm"].data_ptr(),
                    self.mb_hc_nxt.data_ptr(), self.mb_hc_post.data_ptr(), self.mb_hc_comb.data_ptr(),
                    0,
                )
                if use_fuse_exp:
                    p_d = (_PTR * 36)(*base34_d, out_res.data_ptr(), self.mb_moe_ws_misc.data_ptr())
                else:
                    p_d = (_PTR * 34)(*base34_d)
                if self.opcmd.enabled:
                    self._opcmd_keep.extend((dh, dpre, pos_t, swa_pt, out_res))
                    rc = self.opcmd.lib.opcmd_attn_normal_mb_hc(
                        self.mb_attn_hc_ptr, p_d,
                        bs, n_tok, int(swa_pt.stride(0)), int(swa_pt.shape[1]), max_ori_slots,
                        0, 0, 0, 0, ent["eps"], ent["hc_eps"], ent["hc_rms_eps"], ent["hc_rounds"],
                        rank, s_attn_flags, win_arr,
                    )
                else:
                    rc = self.mb_attn_hc_fn(
                        p_d, bs, n_tok, int(swa_pt.stride(0)), int(swa_pt.shape[1]), max_ori_slots,
                        0, 0, 0, 0, ent["eps"], ent["hc_eps"], ent["hc_rms_eps"], ent["hc_rounds"],
                        rank, s_attn_flags, win_arr, _PTR(stream),
                    )
                if rc != 0:
                    raise RuntimeError(f"Draft MB attn_normal_mb_hc failed at stage {s_idx} T={t} (rc={rc})")
            else:
                # 1. Stage-0 mHC (merge=0, T <= 40 -> 10 us!)
                hc_p16 = (_PTR * 16)(
                    dh.data_ptr(), pre_ptr, ent["fn_dual"].data_ptr(),
                    0, 0, 0, 0, self.mb_hc_tmp.data_ptr(),
                    ent["hc_base"].data_ptr(), ent["hc_scale"].data_ptr(), ent["hc_norm"].data_ptr(),
                    self.mb_hc_y.data_ptr(), self.mb_hc_nxt.data_ptr(),
                    self.mb_hc_post.data_ptr(), self.mb_hc_comb.data_ptr(), 0,
                )
                if self.opcmd.enabled:
                    self._opcmd_keep.extend((dh, dpre))
                    rc = self.opcmd.lib.opcmd_hc_cube(
                        self.mb_hc_ptr, hc_p16, t, 0, 1, 0, 0, ent["hc_eps"], ent["hc_rms_eps"], ent["hc_rounds"]
                    )
                else:
                    rc = self.mb_hc_fn(
                        *[hc_p16[i] for i in range(16)],
                        t, 0, 1, 0, 0, ent["hc_eps"], ent["hc_rms_eps"], ent["hc_rounds"], _PTR(stream),
                    )
                if rc != 0:
                    raise RuntimeError(f"Draft MB hc_cube failed at stage {s_idx} T={t} (rc={rc})")

                # 2. Multi-batch Draft SWA Attention (608B V4_FP8, WoATN64, 1-wave MTE64)
                p25 = (_PTR * 25)(
                    self.mb_hc_y.data_ptr(),
                    aw["b_in"].data_ptr(), aw["sb_in"].data_ptr(),
                    ent["q_norm_bf16"].data_ptr(), ent["kv_norm_bf16"].data_ptr(),
                    aw["b_q"].data_ptr(), aw["sb_q"].data_ptr(),
                    aw["b_a"].data_ptr(), aw["sb_a"].data_ptr(),
                    aw["b_b"].data_ptr(), aw["sb_b"].data_ptr(),
                    self.rope_table.data_ptr(), ent["sink"].data_ptr(),
                    self.mb_attn_out.data_ptr(), self.mb_attn_ws.data_ptr(),
                    pos_t.data_ptr(),
                    ori_kv.data_ptr(), swa_pt.data_ptr(), self.pa_lut_fp8.data_ptr(), 0,
                    0, 0, 0, 0, 0,
                )
                if self.opcmd.enabled:
                    self._opcmd_keep.extend((pos_t, swa_pt))
                    rc = self.opcmd.lib.opcmd_attn_normal_mb(
                        self.mb_attn_ptr, p25,
                        bs, n_tok, int(swa_pt.stride(0)), int(swa_pt.shape[1]), max_ori_slots,
                        0, 0, 0, 0, ent["eps"], rank, attn_flags, win_arr,
                    )
                else:
                    rc = self.mb_attn_fn(
                        p25, bs, n_tok, int(swa_pt.stride(0)), int(swa_pt.shape[1]), max_ori_slots,
                        0, 0, 0, 0, ent["eps"], rank, attn_flags, win_arr, _PTR(stream),
                    )
                if rc != 0:
                    raise RuntimeError(f"Draft MB attn_normal_mb failed at stage {s_idx} T={t} (rc={rc})")

            # 3. Multi-batch Draft MoE (E=128, K=3, sym-288, fused mHC post + 1-wave MTE64 + optional next PreCollapse!)
            base26_d = (
                *ent["mb_w_ptrs"],
                dh.data_ptr(), self.mb_attn_out.data_ptr(),
                self.mb_hc_post.data_ptr(), self.mb_hc_comb.data_ptr(), self.mb_hc_nxt.data_ptr(),
                out_res.data_ptr(), self.mb_moe_out_bf16.data_ptr(),
                out_pre.data_ptr(), self.mb_moe_next_post.data_ptr(), self.mb_moe_next_comb.data_ptr(),
                self.mb_moe_ws_misc.data_ptr(), self.mb_moe_ws_a.data_ptr(), self.mb_moe_ws_sa.data_ptr(),
            )
            p26 = (_PTR * 27)(*base26_d, self.mb_attn_ws.data_ptr()) if s_emit_next else (_PTR * 26)(*base26_d)
            if self.opcmd.enabled:
                self._opcmd_keep.extend((dh, out_res, out_pre))
                rc = self.opcmd.lib.opcmd_moe_ffn_mb(
                    self.mb_moe_ptr, p26, t, rank, s_moe_flags, *ent["ffn_scalars"], win_arr
                )
            else:
                rc = self.mb_moe_fn(p26, t, rank, s_moe_flags, *ent["ffn_scalars"], win_arr, _PTR(stream))
            if rc != 0:
                raise RuntimeError(f"Draft MB project_draft_ffn_tp8_mb failed at stage {s_idx} T={t} (rc={rc})")

            dh = out_res
            dpre = out_pre

        if not self._draft_mb_logged and self.rank == 0:
            self._draft_mb_logged = True
            print(
                f"[sgl_npu_mega][tpot41] ACTIVE: Multi-Batch Draft (3x {'fused_attn_hc_mb' if self.mb_attn_hc_fn is not None else 'hc_mb + attn_normal_mb'} + draft_moe_mb"
                f"{' + FusedDraftTailMB' if (self._tail_ready and n_tok == 5 and bs <= 8) else ''}, "
                f"bs={bs}, T={t}, mte64={use_mte64})",
                flush=True,
            )
        if self._tail_ready and n_tok == 5 and bs <= 8 and torch.npu.is_current_stream_capturing():
            self._last_tail_state = ("mb", dh, dpre, bs, t)
            return self.tail_dummy_x[:t]
        self._last_tail_state = None
        return mhc.combine_premix(dh, dpre)

    def install_hooks(self, model: Any) -> None:
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        rt = self
        orig_forward_impl = model._forward_impl
        rt._logged_active = False

        def _tpot41_draft_forward_impl(self_m, input_ids, positions, forward_batch, input_embeds):
            t = int(input_ids.shape[0]) if input_embeds is None else int(input_embeds.shape[0])
            if (
                t == 5
                and getattr(forward_batch, "batch_size", 0) == 1
                and forward_batch.forward_mode.is_target_verify()
            ):
                if not rt._logged_active and rt.rank == 0:
                    rt._logged_active = True
                    print(
                        "[sgl_npu_mega][tpot41] ACTIVE: Tpot41DraftRuntime "
                        f"(PA-DraftAttn + DraftMoE{' + FusedDraftTail' if rt._tail_ready else ''})!",
                        flush=True,
                    )
                if input_embeds is None:
                    h0 = self_m.forward_embed(input_ids)
                elif input_embeds.dim() == 2:
                    h0 = self_m._expand_hc(input_embeds)
                else:
                    h0 = input_embeds
                x = rt.run_all_stages_5(h0, positions, forward_batch)
                if rt._debug_draft and not torch.npu.is_current_stream_capturing():
                    rt._debug_step += 1
                    if rt.rank == 0 and rt._debug_step <= 5:
                        print(f"[DEBUG_DRAFT] eager step={rt._debug_step} pos={positions.tolist()} ids={input_ids.tolist()}", flush=True)
                    if rt._debug_step == 4:
                        from sglang.srt.layers.attention.dsv4.unified_kv_gate import is_unified_kv_triton
                        from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
                        from sglang.srt.models import deepseek_v4_mhc as mhc

                        saved_tail_state = rt._last_tail_state
                        tp_stages = list(rt._debug_stage_outs)
                        tp_x = rt._debug_tp_x if rt._tail_ready else x.clone()
                        orig_attns: list[torch.Tensor] = []
                        orig_stage_hs: list[torch.Tensor] = []
                        orig_hooks = []
                        for st in self_m.stages:
                            _orig_sa = st.self_attn.forward

                            def _wrap_sa(*a, __fn=_orig_sa, **kw):
                                out_sa = __fn(*a, **kw)
                                orig_attns.append(out_sa.detach().clone())
                                return out_sa

                            st.self_attn.forward = _wrap_sa
                            orig_hooks.append((st.self_attn, _orig_sa))
                        try:
                            ox = h0.clone()
                            opre = None
                            for st in self_m.stages:
                                ox, opre = st(positions, ox, forward_batch, opre)
                                orig_stage_hs.append(ox.detach().clone())
                            x_orig = mhc.combine_premix(ox, opre) if self_m.hc_pre_from_prev_sublayer else ox
                        finally:
                            for sa_m, old_fn in orig_hooks:
                                sa_m.forward = old_fn
                        rt._last_tail_state = saved_tail_state
                        rt._debug_orig_x = x_orig.detach().clone()
                        rt._debug_tp_x = tp_x.detach().clone()
                        if rt.rank == 0:
                            torch.npu.synchronize()
                            ab = get_attn_backend()
                            fm = ab.forward_metadata
                            pool = get_token_to_kv_pool()
                            okv0 = pool.get_swa_buffer(0)
                            sa0 = self_m.stages[0].self_attn
                            mh = self_m.markov_head
                            def _cmp(a, b):
                                af, bf = a.float().reshape(-1), b.float().reshape(-1)
                                cos = F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()
                                mad = (af - bf).abs().max().item()
                                return f"cos={cos:.5f} max_abs={mad:.4f} na={af.norm().item():.2f} nb={bf.norm().item():.2f}"
                            print(
                                f"[DEBUG_DRAFT][META] ids={input_ids.tolist()} pos_shape={tuple(positions.shape)} "
                                f"pos_dtype={positions.dtype} pos={positions.tolist()} "
                                f"ori_kv0={tuple(okv0.shape)}:{okv0.dtype} swa_pt={tuple(fm.swa_page_table.shape)}:{fm.swa_page_table.dtype} "
                                f"swa_pt0={fm.swa_page_table[0, :4].tolist()} unified={is_unified_kv_triton()} "
                                f"uniform_fp8={getattr(pool, 'uniform_fp8', None)} sink={tuple(sa0.attn_sink.shape)} "
                                f"sink_sl={getattr(sa0, '_attn_sink_local_slice', None)} "
                                f"mw1={tuple(mh.markov_w1.weight.shape)}:{mh.markov_w1.weight.dtype} "
                                f"mw2={tuple(mh.markov_w2.weight.shape)}:{mh.markov_w2.weight.dtype} "
                                f"lmh={tuple(self_m.lm_head.weight.shape)}:{self_m.lm_head.weight.dtype} "
                                f"ring_max={tp_stages[0][3].float().abs().max().item():.3f} "
                                f"win_valid={int((tp_stages[0][4] == 0).sum().item())}",
                                flush=True,
                            )
                            for si in range(len(tp_stages)):
                                print(
                                    f"[DEBUG_DRAFT][S{si}] attn: {_cmp(orig_attns[si], tp_stages[si][0])} | "
                                    f"res: {_cmp(orig_stage_hs[si], tp_stages[si][1])}",
                                    flush=True,
                                )
                            print(f"[DEBUG_DRAFT][FINAL_X] {_cmp(x_orig, tp_x)}", flush=True)
                return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)
            bs = int(getattr(forward_batch, "batch_size", 0))
            if (
                rt.enable_draft_mb
                and 2 <= bs <= 8
                and t == 5 * bs
                and forward_batch.forward_mode.is_target_verify()
                and getattr(forward_batch, "ragged_verify_layout", None) is None
                and not (getattr(forward_batch, "actual_forward_mode", None) or forward_batch.forward_mode).is_idle()
            ):
                if input_embeds is None:
                    h0 = self_m.forward_embed(input_ids)
                elif input_embeds.dim() == 2:
                    h0 = self_m._expand_hc(input_embeds)
                else:
                    h0 = input_embeds
                x = rt.run_all_stages_mb(h0, positions, forward_batch)
                return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)
            return orig_forward_impl(input_ids, positions, forward_batch, input_embeds)

        model._forward_impl = types.MethodType(_tpot41_draft_forward_impl, model)

    def attach_attn_backend(self, attn_backend: Any) -> bool:
        """Skip ~1.7ms dead Draft MQSMLA metadata prep on bs=1 replay; refresh only swa_page_table."""
        if os.environ.get("MK_TPOT41_FAST_META", "1") != "1":
            return False
        if attn_backend is None or getattr(attn_backend, "_tpot41_draft_meta_hooked", False):
            return False
        orig_apply = getattr(attn_backend, "_apply_dsv4_graph_metadata", None)
        if orig_apply is None:
            return False

        rt = self
        logged_draft_opt41 = [False]

        def _fast_draft_apply_meta(self_b, *, metadata_key, forward_batch, in_capture):
            bs = int(getattr(forward_batch, "batch_size", 0))
            draft_mb_ok = getattr(rt, "enable_draft_mb", False) and 2 <= bs <= 8
            if (
                not in_capture
                and getattr(self_b, "is_draft_worker", False)
                and getattr(self_b, "is_hybrid_swa", False)
                and (bs == 1 or draft_mb_ok)
                and forward_batch.forward_mode.is_target_verify()
                and getattr(forward_batch, "ragged_verify_layout", None) is None
                and not (getattr(forward_batch, "actual_forward_mode", None) or forward_batch.forward_mode).is_idle()
                and metadata_key in self_b.graph_metadata
            ):
                metadata = self_b.graph_metadata[metadata_key]
                if bs > 1 and getattr(metadata, "_tpot41_draft_in_graph_replay_meta", False):
                    self_b.forward_metadata = metadata
                    self_b.graph_mode = True
                    if not logged_draft_opt41[0] and rt.rank == 0:
                        logged_draft_opt41[0] = True
                        print(
                            f"[sgl_npu_mega][tpot41] ACTIVE: Zero-Launch Draft Replay FastMeta (runs inside Draft Graph, bs={bs})",
                            flush=True,
                        )
                    return
                swa_pt = getattr(metadata, "swa_page_table", None)
                if swa_pt is not None and int(swa_pt.shape[0]) >= bs:
                    page_size = int(self_b.page_size)
                    table_cap_pages = int(swa_pt.shape[1])
                    seq_lens_cpu = forward_batch.seq_lens_cpu
                    if seq_lens_cpu is not None:
                        max_len = int(seq_lens_cpu[:bs].max().item()) + int(self_b.speculative_num_draft_tokens)
                    else:
                        hint = getattr(forward_batch, "max_seq_len_host", None)
                        max_len = (
                            int(hint) + page_size
                            if hint
                            else table_cap_pages * page_size
                        )
                    max_len = min(max_len, int(self_b.req_to_token.shape[1]))
                    max_seq_pages = min((max_len + page_size - 1) // page_size, table_cap_pages)
                    if table_cap_pages > 0:
                        used_opt41 = False
                        full_to_swa = getattr(self_b, "full_to_swa_index_mapping", None)
                        if bs == 1 and rt.enable_opt41_meta and full_to_swa is not None:
                            use_draft_dev = (
                                seq_lens_cpu is None
                                and rt.enable_opt41_mirrorless_meta
                                and forward_batch.seq_lens is not None
                            )
                            used_opt41 = _call_opt41_replay_meta(
                                rt.opcmd, rt.pa_opt41_meta_fn, rt.pa_opt41_meta_ptr, rt.device,
                                req_to_token=self_b.req_to_token,
                                req_pool_indices=forward_batch.req_pool_indices[:1],
                                full_to_swa_mapping=full_to_swa,
                                out_cache_loc=None,
                                block_tables=None,
                                block_tables_swa=None,
                                swa_page_table=swa_pt,
                                cycle_tbl=None,
                                actual_seq_lengths_kv=None,
                                start_pos=None,
                                seqused=None,
                                live_mask_buf=None,
                                swa_loc_out=None,
                                page_size=page_size,
                                max_seq_pages=max_seq_pages,
                                clear_to_pages=table_cap_pages,
                                seqused_val=int(self_b.speculative_num_draft_tokens) if use_draft_dev else 0,
                                seq_lens_dev=forward_batch.seq_lens if use_draft_dev else None,
                            )
                            if used_opt41 and not logged_draft_opt41[0] and rt.rank == 0:
                                logged_draft_opt41[0] = True
                                print(
                                    "[sgl_npu_mega][tpot41] ACTIVE: Draft Replay FastMeta (1-AIV OPT-41B)",
                                    flush=True,
                                )
                        elif (
                            bs > 1
                            and getattr(rt, "pa_opt41_meta_batch_fn", None) is not None
                            and full_to_swa is not None
                            and forward_batch.seq_lens is not None
                        ):
                            used_opt41 = _call_opt41_replay_meta_batch(
                                rt.opcmd, rt.pa_opt41_meta_batch_fn, rt.pa_opt41_meta_batch_ptr, rt.device,
                                bs=bs,
                                req_to_token=self_b.req_to_token,
                                req_pool_indices=forward_batch.req_pool_indices[:bs],
                                full_to_swa_mapping=full_to_swa,
                                out_cache_loc=None,
                                block_tables=None,
                                block_tables_swa=None,
                                swa_page_table=swa_pt,
                                cycle_tbl=None,
                                actual_seq_lengths_kv=None,
                                start_pos=None,
                                seqused=None,
                                live_mask_buf=None,
                                swa_loc_out=None,
                                seq_lens_dev=forward_batch.seq_lens,
                                page_size=page_size,
                                max_seq_pages=max_seq_pages,
                                clear_to_pages=table_cap_pages,
                                n_tok=int(self_b.speculative_num_draft_tokens),
                            )
                            if used_opt41 and not logged_draft_opt41[0] and rt.rank == 0:
                                logged_draft_opt41[0] = True
                                print(
                                    f"[sgl_npu_mega][tpot41] ACTIVE: Draft Replay FastMeta (1-AIV OPT-41B, bs={bs})",
                                    flush=True,
                                )
                        if not used_opt41:
                            if max_seq_pages > 0:
                                full_page_locs = self_b.req_to_token[
                                    forward_batch.req_pool_indices[:bs],
                                    0 : max_len : page_size,
                                ]
                                swa_src = self_b.full_to_swa_index_mapping[full_page_locs] // page_size
                                swa_pt[:bs, :max_seq_pages].copy_(swa_src)
                            if max_seq_pages < table_cap_pages:
                                swa_pt[:bs, max_seq_pages:].fill_(0)
                    self_b.forward_metadata = metadata
                    self_b.graph_mode = True
                    return
            return orig_apply(
                metadata_key=metadata_key,
                forward_batch=forward_batch,
                in_capture=in_capture,
            )

        attn_backend._apply_dsv4_graph_metadata = types.MethodType(
            _fast_draft_apply_meta, attn_backend
        )
        attn_backend._tpot41_draft_meta_hooked = True
        if (
            os.environ.get("SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS", "1") == "0"
            and os.environ.get("MK_TPOT41_OPT41_MIRRORLESS_META", "0") == "1"
            and getattr(attn_backend, "needs_cpu_seq_lens", False)
        ):
            attn_backend.needs_cpu_seq_lens = False
            if self.rank == 0:
                print(
                    "[sgl_npu_mega][tpot41] FORCED Draft attn_backend.needs_cpu_seq_lens=False "
                    "(SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 + MK_TPOT41_OPT41_MIRRORLESS_META=1)",
                    flush=True,
                )
        Tpot41TargetRuntime._install_eager_mirrorless_fix(attn_backend, self.rank, "Draft")
        if self.rank == 0:
            print(
                "[sgl_npu_mega][tpot41] Hooked Draft FastMeta (bs=1 replay refreshes swa_page_table only)",
                flush=True,
            )
        return True

    def _init_draft_mte_embed(self, model: Any) -> bool:
        """Replace Draft `embed_tokens` HCCL AllReduce with `libcomm.so:ag_comm_sharded_embed_bf16` (-20 us/step)."""
        if os.environ.get("MK_TPOT41_MTE_EMBED", "1") != "1":
            return False
        if self.opcmd.enabled and not self.opcmd.has_comm_embed:
            return False
        if (
            os.environ.get("MK_TPOT41_MTE64_EMBED", "1") == "1"
            and hasattr(model, "_expand_hc")
            and not getattr(model, "_tpot41_expand_hc_hooked", False)
        ):
            orig_expand_hc = model._expand_hc

            def _tpot41_expand_hc(self_m, embeds: torch.Tensor) -> torch.Tensor:
                if int(getattr(self_m, "hc_mult", 0)) == 4 and isinstance(embeds, torch.Tensor) and embeds.ndim == 2:
                    o4 = _MTE64_EMBED_MARKERS.get(embeds.data_ptr())
                    if o4 is not None:
                        return o4[: int(embeds.shape[0])]
                return orig_expand_hc(embeds)

            model._expand_hc = types.MethodType(_tpot41_expand_hc, model)
            model._tpot41_expand_hc_hooked = True
            global _MTE64_EXPAND_HC_HOOKED
            _MTE64_EXPAND_HC_HOOKED = True

        comm_so = self.build_dir / "libcomm.so"
        embed = getattr(model, "embed_tokens", None) or getattr(getattr(model, "model", None), "embed_tokens", None)
        if not comm_so.is_file() or embed is None:
            return False
        if getattr(embed, "_tpot41_mte_embed_hooked", False):
            return True
        w = getattr(embed, "weight", None)
        if (
            w is None
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or (w.data_ptr() & 31) != 0
            or int(w.shape[1]) != D
            or int(getattr(embed, "tp_size", 0)) != WORLD
        ):
            return False
        rows_per_rank = int(w.shape[0])
        shard = getattr(embed, "shard_indices", None)
        v_start = int(getattr(shard, "org_vocab_start_index", getattr(embed, "vocab_start_index", -1)))
        if v_start != self.rank * rows_per_rank:
            return False
        if int(getattr(embed, "num_embeddings", 0)) > rows_per_rank * WORLD:
            return False

        comm_lib = ct.CDLL(str(comm_so.resolve(strict=True)))
        fn = getattr(comm_lib, "ag_comm_sharded_embed_bf16", None)
        if fn is None:
            return False
        u32 = ct.c_uint32
        fn.argtypes = [_PTR, _PTR, _PTR, u32, u32, u32, u32, ct.POINTER(_PTR), _PTR]
        fn.restype = ct.c_int
        fn_ptr = ct.cast(fn, _PTR).value

        fn_mte64 = None
        fn_mte64_ptr = 0
        if (
            os.environ.get("MK_TPOT41_MTE64_EMBED", "1") == "1"
            and getattr(self.reducer, "has_mb64", False)
            and (not self.opcmd.enabled or self.opcmd.has_comm_embed_mte64)
        ):
            fn_mte64 = getattr(comm_lib, "ag_comm_sharded_embed_mte64", None)
            if fn_mte64 is not None:
                fn_mte64.argtypes = [_PTR, _PTR, _PTR, u32, u32, u32, u32, u32, ct.POINTER(_PTR), _PTR]
                fn_mte64.restype = ct.c_int
                fn_mte64_ptr = ct.cast(fn_mte64, _PTR).value

        dev = self.device
        out_buf = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
        ids_i64 = _alloc_aligned((64,), torch.int64, dev, 64)
        out4_buf = None
        marker_buf = None
        if fn_mte64 is not None:
            out4_buf = _alloc_aligned((64, 4, D), torch.bfloat16, dev, 64)
            marker_buf = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
            _MTE64_EMBED_MARKERS[marker_buf.data_ptr()] = out4_buf
        self._draft_mte_embed = dict(
            lib=comm_lib, fn=fn, fn_ptr=fn_ptr,
            fn_mte64=fn_mte64, fn_mte64_ptr=fn_mte64_ptr,
            out=out_buf, out4=out4_buf, marker=marker_buf, ids=ids_i64,
            logged=False, logged_mte64=False,
        )
        orig_fwd = embed.forward
        rt = self
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        def _draft_mte_embed_fwd(self_e, input_: torch.Tensor) -> torch.Tensor:
            if (
                input_.ndim == 1
                and 1 <= int(input_.shape[0]) <= 64
                and not get_attn_tp_context().input_scattered
            ):
                n = int(input_.shape[0])
                rank, win_arr = rt.reducer.windows()
                if n > 9 and fn_mte64 is not None:
                    if input_.dtype in (torch.int32, torch.int64) and input_.is_contiguous():
                        id_t = input_
                        id_is_i32 = 1 if input_.dtype == torch.int32 else 0
                    else:
                        ids_i64[:n].copy_(input_)
                        id_t = ids_i64
                        id_is_i32 = 0
                    fuse_rep4 = (
                        out4_buf is not None
                        and marker_buf is not None
                        and _MTE64_EXPAND_HC_HOOKED
                        and torch.npu.is_current_stream_capturing()
                    )
                    dst_t = out4_buf if fuse_rep4 else out_buf
                    rep_rows = 4 if fuse_rep4 else 1
                    if rt.opcmd.enabled:
                        rt._opcmd_keep.append(id_t)
                        rc = rt.opcmd.lib.opcmd_comm_sharded_embed_mte64(
                            fn_mte64_ptr, dst_t.data_ptr(), id_t.data_ptr(), self_e.weight.data.data_ptr(),
                            n, rows_per_rank, rep_rows, id_is_i32, rank, win_arr,
                        )
                    else:
                        stream = int(torch.npu.current_stream(dev).npu_stream)
                        rc = fn_mte64(
                            dst_t.data_ptr(), id_t.data_ptr(), self_e.weight.data.data_ptr(),
                            n, rows_per_rank, rep_rows, id_is_i32, rank, win_arr, _PTR(stream),
                        )
                    if rc != 0:
                        raise RuntimeError(f"libcomm.so Draft ag_comm_sharded_embed_mte64 failed (rc={rc})")
                    if not rt._draft_mte_embed["logged_mte64"] and rt.rank == 0:
                        rt._draft_mte_embed["logged_mte64"] = True
                        print(
                            f"[sgl_npu_mega][tpot41] ACTIVE: Draft MTE64 embed_tokens "
                            f"(libcomm.so ag_comm_sharded_embed_mte64, T={n}, rep={rep_rows}, 1 wave)",
                            flush=True,
                        )
                    if fuse_rep4:
                        return marker_buf[:n]
                    return out_buf[:n]
                if input_.dtype == torch.int64 and input_.is_contiguous():
                    id_t = input_
                else:
                    ids_i64[:n].copy_(input_)
                    id_t = ids_i64
                if rt.opcmd.enabled:
                    rt._opcmd_keep.append(id_t)
                    rc = rt.opcmd.lib.opcmd_comm_sharded_embed(
                        fn_ptr, out_buf.data_ptr(), id_t.data_ptr(), self_e.weight.data.data_ptr(),
                        n, rows_per_rank, D, rank, win_arr,
                    )
                else:
                    stream = int(torch.npu.current_stream(dev).npu_stream)
                    rc = fn(
                        out_buf.data_ptr(), id_t.data_ptr(), self_e.weight.data.data_ptr(),
                        n, rows_per_rank, D, rank, win_arr, _PTR(stream),
                    )
                if rc != 0:
                    raise RuntimeError(f"libcomm.so Draft ag_comm_sharded_embed_bf16 failed (rc={rc})")
                if not rt._draft_mte_embed["logged"] and rt.rank == 0:
                    rt._draft_mte_embed["logged"] = True
                    print(f"[sgl_npu_mega][tpot41] ACTIVE: Draft MTE embed_tokens (libcomm.so, T={n}, 0 HCCL)", flush=True)
                if (
                    os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                    and not getattr(rt, "_s5f_par_demb_done", False)
                    and not torch.npu.is_current_stream_capturing()
                ):
                    rt._s5f_par_demb_done = True
                    ref_emb = orig_fwd(input_)
                    emb_err = float((out_buf[:n].float() - ref_emb.float()).abs().max().item())
                    if rt.rank == 0:
                        print(f"[sgl_npu_mega][s5f_parity] DRAFT_MTE_EMBED T={n}: max_err={emb_err:.6f}", flush=True)
                return out_buf[:n]
            return orig_fwd(input_)

        embed.forward = types.MethodType(_draft_mte_embed_fwd, embed)
        embed._tpot41_mte_embed_hooked = True
        if self.rank == 0:
            print(f"[sgl_npu_mega][tpot41] Hooked Draft MTE embed_tokens (libcomm.so, rows/rank={rows_per_rank})", flush=True)
        return True

    def _init_draft_seed(self, model: Any, model_path: str | Path) -> bool:
        """Fuse post-verify `draft_model.write_target_hidden_kv` into 1 `libspec.so:run_ag_seed_sgl_mx8` kernel (-95 us/step)."""
        return _attach_fused_draft_seed_to_model(
            model,
            model_path,
            device=self.device,
            rank=self.rank,
            build_dir=self.build_dir,
            opcmd=self.opcmd,
            opcmd_keep=self._opcmd_keep,
            fallback_rope=getattr(self, "rope_table", None),
        )

    @classmethod
    def attach(cls, model: Any, model_path: str | Path) -> Tpot41DraftRuntime:
        existing = getattr(model, _ATTACHED_DRAFT_RUNTIME_ATTR, None)
        if existing is not None:
            return existing
        rt = cls(model, model_path)
        rt.install_hooks(model)
        rt._init_draft_mte_embed(model)
        rt._init_draft_seed(model, model_path)
        setattr(model, _ATTACHED_DRAFT_RUNTIME_ATTR, rt)
        return rt


def _attach_fused_draft_seed_to_model(
    model: Any,
    model_path: str | Path,
    *,
    device: torch.device,
    rank: int,
    build_dir: Path,
    opcmd: Any,
    opcmd_keep: list[Any],
    fallback_rope: torch.Tensor | None = None,
) -> bool:
    """Idempotently hook `draft_model.write_target_hidden_kv` -> `libspec.so:run_ag_seed_sgl_mx8`."""
    if os.environ.get("MK_TPOT41_FUSED_DRAFT_SEED", "1") != "1":
        return False
    if getattr(model, "_tpot41_draft_seed_state", None) is not None:
        return True
    if opcmd.enabled and not opcmd.has_seed_sgl_mx8:
        return False
    spec_so = build_dir / "libspec.so"
    stages = getattr(model, "stages", None)
    if not spec_so.is_file() or stages is None or len(stages) != 3 or not hasattr(model, "write_target_hidden_kv"):
        return False

    spec_lib = ct.CDLL(str(spec_so.resolve(strict=True)))
    seed_fn = getattr(spec_lib, "run_ag_seed_sgl_mx8", None)
    if seed_fn is None:
        return False
    u32, u64, f32 = ct.c_uint32, ct.c_uint64, ct.c_float
    seed_fn.argtypes = [ct.POINTER(_PTR), u32, f32, f32, u64, _PTR]
    seed_fn.restype = ct.c_int
    seed_fn_ptr = ct.cast(seed_fn, _PTR).value

    seed_mb_fn = getattr(spec_lib, "run_ag_seed_sgl_mx8_mb", None)
    if seed_mb_fn is not None:
        seed_mb_fn.argtypes = [ct.POINTER(_PTR), u32, f32, f32, u64, _PTR]
        seed_mb_fn.restype = ct.c_int
        seed_mb_fn_ptr = ct.cast(seed_mb_fn, _PTR).value
    else:
        seed_mb_fn_ptr = 0

    dev = device
    reader = _SafetensorSliceReader(model_path)
    try:
        b_wm, sb_wm = reader._load_proj_mx8_slice(("mtp.0.main_proj",), None, rank, 80, dev)
        b_wk, sb_wk = reader._load_proj_mx8_slice(
            ("mtp.0.attn.wkv", "mtp.1.attn.wkv", "mtp.2.attn.wkv"), None, rank, 48, dev
        )
    finally:
        reader.close()

    mn_f32 = _alloc_aligned((D,), torch.float32, dev, 64)
    mn_f32.copy_(stages[0].main_norm.weight.data.float())
    kn_f32 = _alloc_aligned((3, 512), torch.float32, dev, 64)
    for si, stg in enumerate(stages):
        kn_f32[si].copy_(stg.self_attn.kv_norm.weight.data.float())
    fc0 = getattr(stages[0].self_attn, "freqs_cis", None)
    if fc0 is not None and fc0.is_complex() and int(fc0.shape[-1]) == 32:
        table_f32 = torch.stack((fc0.real.float(), fc0.imag.float()), dim=1).contiguous().to(dev)
    elif fallback_rope is not None:
        table_f32 = fallback_rope
    else:
        return False

    eps_main = float(getattr(stages[0].main_norm, "variance_epsilon", getattr(stages[0].main_norm, "eps", 1e-6)))
    eps_kv = float(getattr(stages[0].self_attn, "eps", 1e-6))

    # Sized for 4 m_tiles (T <= 64) to support both bs=1 (T<=6) and multi-batch (T<=64)
    a_x = _alloc_aligned((4 * 60 * 4096,), torch.uint8, dev, 64)
    sa_x = _alloc_aligned((4 * 60 * 128,), torch.uint8, dev, 64)
    main_f32 = _alloc_aligned((64, D), torch.float32, dev, 64)
    a_main = _alloc_aligned((4 * 40 * 2048,), torch.uint8, dev, 64)
    sa_main = _alloc_aligned((4 * 40 * 64,), torch.uint8, dev, 64)
    sa_tmp = _alloc_aligned((64 * 32,), torch.uint8, dev, 64)
    kv_f32 = _alloc_aligned((64, 1536), torch.float32, dev, 64)
    pos_i64 = _alloc_aligned((64,), torch.int64, dev, 64)
    loc_i32 = _alloc_aligned((64,), torch.int32, dev, 64)

    sd = dict(
        lib=spec_lib, fn=seed_fn, fn_ptr=seed_fn_ptr,
        mb_fn=seed_mb_fn, mb_fn_ptr=seed_mb_fn_ptr,
        b_wm=b_wm, sb_wm=sb_wm, mn_f32=mn_f32,
        b_wk=b_wk, sb_wk=sb_wk, kn_f32=kn_f32, table_f32=table_f32,
        a_x=a_x, sa_x=sa_x, main_f32=main_f32,
        a_main=a_main, sa_main=sa_main, sa_tmp=sa_tmp, kv_f32=kv_f32,
        pos_i64=pos_i64, loc_i32=loc_i32,
        eps_main=eps_main, eps_kv=eps_kv, logged=False, par_done=False,
    )
    model._tpot41_draft_seed_state = sd

    orig_write = getattr(model, "_tpot41_orig_write_target_hidden_kv", model.write_target_hidden_kv)
    model._tpot41_orig_write_target_hidden_kv = orig_write

    def _tpot41_write_target_hidden_kv(
        self_m, *, main_hidden: torch.Tensor, swa_loc: torch.Tensor, positions: torch.Tensor, pool: Any
    ) -> None:
        t = int(main_hidden.shape[0])
        pos_1d = positions.reshape(-1)
        loc_1d = swa_loc.reshape(-1)
        max_t = 64 if sd["mb_fn"] is not None else 6
        if (
            1 <= t <= max_t
            and main_hidden.ndim == 2
            and int(main_hidden.shape[1]) == 3 * D
            and main_hidden.dtype == torch.bfloat16
            and int(pos_1d.numel()) >= t
            and int(loc_1d.numel()) >= t
            and not getattr(pool, "uniform_fp8", False)
            and hasattr(pool, "get_swa_buffer")
        ):
            ori0 = pool.get_swa_buffer(self_m.stages[0].self_attn.layer_id).view(torch.uint8)
            if int(ori0.shape[-1]) == 608:
                ori1 = pool.get_swa_buffer(self_m.stages[1].self_attn.layer_id).view(torch.uint8)
                ori2 = pool.get_swa_buffer(self_m.stages[2].self_attn.layer_id).view(torch.uint8)
                hid_c = main_hidden if main_hidden.is_contiguous() else main_hidden.contiguous()
                if (
                    pos_1d.dtype == torch.int64
                    and pos_1d.is_contiguous()
                    and (pos_1d.data_ptr() & 31) == 0
                ):
                    pos_t = pos_1d
                else:
                    sd["pos_i64"][:t].copy_(pos_1d[:t])
                    pos_t = sd["pos_i64"]
                if (
                    loc_1d.dtype == torch.int32
                    and loc_1d.is_contiguous()
                    and loc_1d.data_ptr() == sd["loc_i32"].data_ptr()
                ):
                    loc_t = sd["loc_i32"]
                else:
                    sd["loc_i32"][:t].copy_(loc_1d[:t])
                    loc_t = sd["loc_i32"]
                max_slots = int(ori0.numel() // 608)
                do_par = (
                    os.environ.get("MK_TPOT41_VERIFY_S5F_PARITY", "0") == "1"
                    and not sd["par_done"]
                    and not torch.npu.is_current_stream_capturing()
                )
                ref_s0 = None
                slots_list: list[int] = []
                if do_par:
                    slots_list = [int(x) for x in loc_1d[:t].tolist() if 0 <= int(x) < max_slots]
                    if slots_list:
                        sd["par_done"] = True
                        orig_write(main_hidden=main_hidden, swa_loc=swa_loc, positions=positions, pool=pool)
                        ref_s0 = ori0.view(-1, 608)[slots_list].clone()
                p20 = (_PTR * 20)(
                    hid_c.data_ptr(),
                    sd["b_wm"].data_ptr(), sd["sb_wm"].data_ptr(), sd["mn_f32"].data_ptr(),
                    sd["b_wk"].data_ptr(), sd["sb_wk"].data_ptr(), sd["kn_f32"].data_ptr(), sd["table_f32"].data_ptr(),
                    ori0.data_ptr(), ori1.data_ptr(), ori2.data_ptr(),
                    sd["a_x"].data_ptr(), sd["sa_x"].data_ptr(), sd["main_f32"].data_ptr(),
                    sd["a_main"].data_ptr(), sd["sa_main"].data_ptr(), sd["sa_tmp"].data_ptr(), sd["kv_f32"].data_ptr(),
                    pos_t.data_ptr(), loc_t.data_ptr(),
                )
                use_mb = t > 6
                fn_call = sd["mb_fn"] if use_mb else sd["fn"]
                fn_ptr_call = sd["mb_fn_ptr"] if use_mb else sd["fn_ptr"]
                if opcmd.enabled:
                    opcmd_keep.extend((hid_c, pos_t, loc_t))
                    rc = opcmd.lib.opcmd_seed_sgl_mx8(
                        fn_ptr_call, p20, t, sd["eps_main"], sd["eps_kv"], max_slots
                    )
                else:
                    stream = int(torch.npu.current_stream(dev).npu_stream)
                    rc = fn_call(p20, t, sd["eps_main"], sd["eps_kv"], max_slots, _PTR(stream))
                if rc != 0:
                    raise RuntimeError(f"libspec.so run_ag_seed_sgl_mx8 failed (rc={rc})")
                if not sd["logged"] and rank == 0:
                    sd["logged"] = True
                    print(
                        f"[sgl_npu_mega][tpot41] ACTIVE: Fused Draft Seed (libspec.so run_ag_seed_sgl_mx8 -> 3x 608B V4_FP8, T={t})",
                        flush=True,
                    )
                if ref_s0 is not None and rank == 0:
                    got_s0 = ori0.view(-1, 608)[slots_list]
                    rope_err = float((got_s0[:, :128].view(torch.bfloat16).float() - ref_s0[:, :128].view(torch.bfloat16).float()).abs().max().item())
                    def _deq_nope(r):
                        fp8 = r[:, 128:576].view(torch.float8_e4m3fn).float().view(-1, 7, 64)
                        sc = r[:, 576:590].view(torch.bfloat16).float().view(-1, 7, 1)
                        return (fp8 * sc).reshape(-1, 448)
                    dn_g, dn_r = _deq_nope(got_s0), _deq_nope(ref_s0)
                    nope_err = float((dn_g - dn_r).abs().max().item())
                    nope_cos = float(torch.nn.functional.cosine_similarity(dn_g.flatten(), dn_r.flatten(), dim=0).item())
                    print(
                        f"[sgl_npu_mega][s5f_parity] FUSED_DRAFT_SEED T={t} slots={len(slots_list)}: rope_max_err={rope_err:.5f} nope_max_err={nope_err:.5f} nope_cos={nope_cos:.6f}",
                        flush=True,
                    )
                return
        return orig_write(main_hidden=main_hidden, swa_loc=swa_loc, positions=positions, pool=pool)

    model.write_target_hidden_kv = types.MethodType(_tpot41_write_target_hidden_kv, model)
    if rank == 0:
        print(
            "[sgl_npu_mega][tpot41] Hooked Fused Draft Seed (libspec.so run_ag_seed_sgl_mx8 -> 3x 608B V4_FP8, +90 MB)",
            flush=True,
        )
    return True


if __name__ == "__main__":
    # Bit-exact self-check of pack_sym288_local against TPOT41's _redistribute_sym288
    torch.manual_seed(42)
    ep = 2
    e_tot = ep * 8
    w13_all = torch.randint(0, 256, (e_tot, 2 * H, D // 2), dtype=torch.uint8)
    w13s_all = torch.randint(0, 256, (e_tot, 2 * H, D // 32), dtype=torch.uint8)
    w2_all = torch.randint(0, 256, (e_tot, D, H // 2), dtype=torch.uint8)
    w2s_all = torch.randint(0, 256, (e_tot, D, H // 32), dtype=torch.uint8)

    for rk in (0, 3, 7):
        bm_l, bt_l, sbm_l, sbt_l, db_l, dsb_l = [], [], [], [], [], []
        for src in range(8):
            u8_13 = w13_all[src * ep : (src + 1) * ep]
            s8_13 = w13s_all[src * ep : (src + 1) * ep]
            u8_2 = w2_all[src * ep : (src + 1) * ep]
            s8_2 = w2s_all[src * ep : (src + 1) * ep]
            wq2 = u8_13.view(ep, 2, 8, H_LOCAL, D // 2).permute(2, 0, 1, 3, 4).contiguous()
            ws2 = s8_13.view(ep, 2, 8, H_LOCAL, D // 32).permute(2, 0, 1, 3, 4).contiguous()
            wqm = wq2[:, :, :, :256, :].reshape(8 * ep * 4, 8, 2, 8, 20, 8, 16).permute(0, 4, 5, 1, 3, 6, 2).contiguous()
            lo, hi = wqm[..., 0], wqm[..., 1]
            bm_l.append(torch.stack(((lo & 15) | ((hi & 15) << 4), ((lo >> 4) & 15) | (hi & 240)), dim=-1).reshape(8, -1)[rk])
            wqt = wq2[:, :, :, 256:, :].reshape(8 * ep, 4, 2, 8, 20, 8, 16).permute(0, 4, 5, 1, 3, 6, 2).contiguous()
            lot, hit = wqt[..., 0], wqt[..., 1]
            bt_l.append(torch.stack(((lot & 15) | ((hit & 15) << 4), ((lot >> 4) & 15) | (hit & 240)), dim=-1).reshape(8, -1)[rk])
            sbm_l.append(ws2[:, :, :, :256, :].reshape(8, ep, 4, 8, 16, 20, 4, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(8, -1)[rk])
            sbt_l.append(ws2[:, :, :, 256:, :].reshape(8, ep, 1, 4, 16, 20, 4, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(8, -1)[rk])
            w2q = u8_2.view(ep, 64, 5, 2, 8, 8, 9, 16).permute(5, 0, 1, 6, 2, 4, 7, 3).contiguous()
            lo2, hi2 = w2q[..., 0], w2q[..., 1]
            db_l.append(torch.stack(((lo2 & 15) | ((hi2 & 15) << 4), ((lo2 >> 4) & 15) | (hi2 & 240)), dim=-1).reshape(8, -1)[rk])
            w2s = F.pad(s8_2.view(ep, D, 8, 9).permute(2, 0, 1, 3), (0, 1), value=127).contiguous()
            dsb_l.append(w2s.view(8, ep, 64, 5, 16, 5, 2).permute(0, 1, 2, 3, 5, 4, 6).reshape(8, -1)[rk])

        rb = torch.cat([torch.cat(bm_l), torch.cat(bt_l)]).view(ep, 72, 20, 8192)
        rsb = torch.cat([torch.cat(sbm_l), torch.cat(sbt_l)]).view(ep, 72, 20, 512)
        rdb = torch.cat(db_l).view(ep, 80, 9, 8192)
        rdsb = torch.cat(dsb_l).view(e_tot, 64, 800)

        w13_loc = w13_all.view(e_tot, 2, 8, H_LOCAL, D // 2)[:, :, rk].contiguous()
        w13s_loc = w13s_all.view(e_tot, 2, 8, H_LOCAL, D // 32)[:, :, rk].contiguous()
        w2_loc = w2_all[:, :, rk * 144 : (rk + 1) * 144].contiguous()
        w2s_loc = w2s_all[:, :, rk * 9 : (rk + 1) * 9].contiguous()
        lb, lsb, ldb, ldsb = pack_sym288_local(w13_loc, w13s_loc, w2_loc, w2s_loc)
        assert torch.equal(rb, lb), f"b mismatch rank={rk}"
        assert torch.equal(rsb, lsb), f"sb mismatch rank={rk}"
        assert torch.equal(rdb, ldb), f"db mismatch rank={rk}"
        assert torch.equal(rdsb, ldsb), f"dsb mismatch rank={rk}"
    print("pack_sym288_local bit-exact self-check PASSED (ranks 0, 3, 7)!")
