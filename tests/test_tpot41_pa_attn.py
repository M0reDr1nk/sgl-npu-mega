#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""1-card accuracy self-check for PA_BBND KV Bridge + TPOT41 NormalAttn PA mode.

Verifies:
  1. run_pa_gather_ori_kv  (V41_SWA_FP8 544B) at pos < 128 and pos >= 128
  2. run_pa_gather_cmp_kv  (V41_CMP_FP4 320B) for ratio=2 (page=64) and ratio=1 (page=128), including empty/partial chunks
  3. run_pa_scatter_ori_kv (exact mxfp8_bf16 round-trip into SGLang ori_kv)
  4. Full fused Stage-0 mHC + MXFP8 NormalAttn (ag_run_hc_pa_mx8) vs PyTorch FP32 reference across all 4 edge cases
"""
from __future__ import annotations

import ctypes as ct
import math
import os
from pathlib import Path
import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
except ImportError as exc:
    raise SystemExit(f"torch_npu required: {exc}")

D = 5120
_PTR = ct.c_void_p
_FP4_VALS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def quantize_e4m3_e8m0(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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


def pack_mx8_weight(w: torch.Tensor, tn: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev = w.device
    raw, scales = quantize_e4m3_e8m0(w.cpu())
    n, k = raw.shape
    nt, kt, n16 = n // tn, k // 256, tn // 16
    b = raw.reshape(nt, n16, 16, kt, 8, 32).permute(0, 3, 4, 1, 2, 5).contiguous().view(nt, kt, tn * 256)
    sb = scales.reshape(nt, n16, 16, kt, 4, 2).permute(0, 3, 1, 4, 2, 5).contiguous().view(nt, kt, (tn * 256) // 32)
    return b.to(dev), sb.to(dev)


def pack_fn_dual(fn: torch.Tensor) -> torch.Tensor:
    f32 = fn.float().contiguous()
    hi = f32.to(torch.bfloat16)
    lo = (f32 - hi.float()).to(torch.bfloat16)
    return torch.cat([hi, lo], dim=0).contiguous()


def encode_ori_rows_ref(bf16_rows: torch.Tensor) -> torch.Tensor:
    """Reference V41_SWA_FP8 544B encoder: 512B E4M3 + 16x uint16 BF16 power-of-2 scales."""
    codes, exps = quantize_e4m3_e8m0(bf16_rows.cpu())
    bf_sc_u16 = (exps.to(torch.int32) << 7).to(torch.uint16)
    out = torch.empty((bf16_rows.shape[0], 544), dtype=torch.uint8)
    out[:, :512] = codes
    out[:, 512:] = bf_sc_u16.view(torch.uint8)
    return out


def decode_ori_rows_ref(rows_544: torch.Tensor) -> torch.Tensor:
    lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    codes = rows_544[:, :512].long()
    sc_bf16 = rows_544[:, 512:].contiguous().view(torch.bfloat16).float()
    vals = lut[codes].view(-1, 16, 32) * sc_bf16.unsqueeze(-1)
    return vals.view(-1, 512).to(torch.bfloat16)


def make_random_cmp_rows(n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate random valid 320B V41_CMP_FP4 rows + their exact BF16 decoded reference."""
    nib_lo = torch.randint(0, 16, (n_rows, 256), dtype=torch.uint8)
    nib_hi = torch.randint(0, 16, (n_rows, 256), dtype=torch.uint8)
    packed = nib_lo | (nib_hi << 4)
    sc_bf16 = (torch.randn(n_rows, 32) * 0.25).abs().clamp(min=0.05, max=2.0).to(torch.bfloat16)
    raw = torch.empty((n_rows, 320), dtype=torch.uint8)
    raw[:, :256] = packed
    raw[:, 256:] = sc_bf16.view(torch.uint8)
    lut = torch.tensor(_FP4_VALS, dtype=torch.float32)
    vals = torch.stack([lut[nib_lo.long()], lut[nib_hi.long()]], dim=-1).view(n_rows, 32, 16)
    ref = (vals * sc_bf16.float().unsqueeze(-1)).view(n_rows, 512).to(torch.bfloat16)
    return raw, ref


def _rope_table(max_len: int, device: torch.device) -> torch.Tensor:
    d = 64
    lane = torch.arange(d // 2, dtype=torch.float32, device=device)
    freq = 1.0 / (10000.0 ** (lane * 2 / d))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    phase = torch.outer(pos, freq)
    return torch.stack((phase.cos(), phase.sin()), dim=1).contiguous()


def _rotate(x: torch.Tensor, table: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    width = table.size(-1)
    shape = (x.size(0), *((1,) * (x.ndim - 2)), width)
    c, s = table[:, 0].reshape(shape), table[:, 1].reshape(shape)
    if inverse:
        s = -s
    re, im = x[..., -2 * width :].float().unflatten(-1, (width, 2)).unbind(-1)
    rot = torch.stack((re * c - im * s, re * s + im * c), dim=-1).flatten(-2)
    return torch.cat((x[..., : -2 * width], rot.to(x.dtype)), -1)


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def _sinkhorn(scores: torch.Tensor, rounds: int, eps: float) -> torch.Tensor:
    a = scores.softmax(-1) + eps
    a = a / (a.sum(-2, keepdim=True) + eps)
    for _ in range(1, rounds):
        a = a / (a.sum(-1, keepdim=True) + eps)
        a = a / (a.sum(-2, keepdim=True) + eps)
    return a


def main() -> None:
    os.environ["TASK_QUEUE_ENABLE"] = "0"
    torch.manual_seed(1234)
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)

    build_dir = Path(os.environ.get("MK_TPOT41_BUILD_DIR", "/home/xupengpeng/dsv41-sglang-mk/tpot41/csrc/build"))
    bridge = ct.CDLL(str((build_dir / "libpa_kv_bridge.so").resolve(strict=True)))
    attn_lib = ct.CDLL(str((build_dir / "libattn_normal.so").resolve(strict=True)))

    u32, u64, f32 = ct.c_uint32, ct.c_uint64, ct.c_float
    bridge.run_pa_gather_ori_kv.argtypes = [_PTR, _PTR, _PTR, _PTR, _PTR, _PTR, u32, _PTR]
    bridge.run_pa_gather_ori_kv.restype = ct.c_int
    bridge.run_pa_gather_cmp_kv.argtypes = [_PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, u32, u32, u32, _PTR]
    bridge.run_pa_gather_cmp_kv.restype = ct.c_int
    bridge.run_pa_scatter_ori_kv.argtypes = [_PTR, _PTR, _PTR, u32, u32, u64, _PTR]
    bridge.run_pa_scatter_ori_kv.restype = ct.c_int

    attn_lib.ag_run_hc_pa_mx8.argtypes = [
        ct.POINTER(_PTR), _PTR, _PTR, _PTR, u32, u32, u32, u32, u32, f32, u32, f32, f32, u32, u32, _PTR
    ]
    attn_lib.ag_run_hc_pa_mx8.restype = ct.c_int

    lut_fp8 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(dev).contiguous()
    lut_fp4 = torch.zeros(64, dtype=torch.float32, device=dev)
    lut_fp4[:16].copy_(torch.tensor(_FP4_VALS, dtype=torch.float32))

    stream = int(torch.npu.current_stream(dev).npu_stream)

    # 1. Test ori_kv gather + scatter (pos=20 and pos=500)
    num_pages = 8
    ori_bf16_src = (torch.randn(num_pages * 128, 512) * 0.5).to(torch.bfloat16)
    ori_raw_cpu = encode_ori_rows_ref(ori_bf16_src)
    ori_dec_ref = decode_ori_rows_ref(ori_raw_cpu)
    ori_kv = ori_raw_cpu.view(num_pages, 128, 1, 544).to(dev).contiguous()
    swa_pt = torch.tensor([[5, 2, 7, 1, 4, 0, -1, -1]], dtype=torch.int32, device=dev)

    pa_ring = torch.empty((128, 512), dtype=torch.bfloat16, device=dev)
    win_mask = torch.empty((128,), dtype=torch.float32, device=dev)

    for test_pos in (0, 20, 128, 500):
        pos_t = torch.arange(test_pos, test_pos + 6, dtype=torch.int64, device=dev)
        rc = bridge.run_pa_gather_ori_kv(
            ori_kv.data_ptr(), swa_pt.data_ptr(), pos_t.data_ptr(),
            lut_fp8.data_ptr(), pa_ring.data_ptr(), win_mask.data_ptr(), num_pages, stream,
        )
        assert rc == 0
        torch.npu.synchronize()
        ring_cpu = pa_ring.cpu()
        mask_cpu = win_mask.cpu()
        pt_cpu = swa_pt[0].cpu().tolist()
        for s in range(128):
            logical = -1 if test_pos == 0 else (test_pos - 1) - (((test_pos - 1) - s) & 127)
            if logical >= 0:
                pg = pt_cpu[logical >> 7]
                phys = pg * 128 + (logical & 127)
                assert mask_cpu[s].item() == 0.0, f"pos={test_pos} s={s} mask={mask_cpu[s]}"
                diff = (ring_cpu[s].float() - ori_dec_ref[phys].float()).abs().max().item()
                assert diff == 0.0, f"ori_kv mismatch pos={test_pos} s={s} diff={diff}"
            else:
                assert mask_cpu[s].item() < -1e20, f"pos={test_pos} s={s} mask={mask_cpu[s]}"
                assert ring_cpu[s].float().abs().max().item() == 0.0
    print("[PASS] run_pa_gather_ori_kv bit-exact across pos={0, 20, 128, 500}!")

    # 2. Test cmp_kv gather (ratio=2 page=64 & ratio=1 page=128)
    pa_cp = torch.empty((6, 512, 512), dtype=torch.bfloat16, device=dev)
    cmp_mask = torch.empty((6, 512), dtype=torch.float32, device=dev)
    for ratio, pg_sz in ((2, 64), (1, 128)):
        cmp_raw, cmp_ref = make_random_cmp_rows(num_pages * pg_sz)
        cmp_kv = cmp_raw.view(num_pages, pg_sz, 1, 320).to(dev).contiguous()
        cmp_pt = torch.tensor([[3, 6, 1, 4, 2, 0, 5, 7]], dtype=torch.int32, device=dev)
        topk = torch.randint(0, num_pages * pg_sz, (6, 512), dtype=torch.int32, device=dev)
        topk[0, 17:] = -1
        topk_len = torch.tensor([[17], [0], [128], [250], [512], [64]], dtype=torch.int32, device=dev)
        rc = bridge.run_pa_gather_cmp_kv(
            cmp_kv.data_ptr(), cmp_pt.data_ptr(), topk.data_ptr(), topk_len.data_ptr(),
            lut_fp4.data_ptr(), pa_cp.data_ptr(), cmp_mask.data_ptr(), 6, pg_sz, num_pages, stream,
        )
        assert rc == 0
        torch.npu.synchronize()
        cp_cpu, cm_cpu = pa_cp.cpu(), cmp_mask.cpu()
        tk_cpu, tl_cpu = topk.cpu(), topk_len.view(-1).cpu().tolist()
        pt_list = cmp_pt[0].cpu().tolist()
        for b in range(6):
            for col in range(512):
                log_i = tk_cpu[b, col].item() if col < tl_cpu[b] else -1
                if log_i >= 0:
                    phys = pt_list[log_i // pg_sz] * pg_sz + (log_i % pg_sz)
                    assert cm_cpu[b, col].item() == 0.0
                    diff = (cp_cpu[b, col].float() - cmp_ref[phys].float()).abs().max().item()
                    assert diff == 0.0, f"cmp_kv mismatch ratio={ratio} b={b} col={col} diff={diff}"
                else:
                    assert cm_cpu[b, col].item() < -1e20
                    assert cp_cpu[b, col].float().abs().max().item() == 0.0
    print("[PASS] run_pa_gather_cmp_kv bit-exact for ratio=2(page=64) & ratio=1(page=128)!")

    # 3. Test scatter_ori_kv bit-exactness
    new_kv_bf16 = (torch.randn(6, 512) * 0.7).to(torch.bfloat16)
    expected_544 = encode_ori_rows_ref(new_kv_bf16)
    dst_ori = torch.zeros((num_pages, 128, 1, 544), dtype=torch.uint8, device=dev)
    swa_loc = torch.tensor([13, 129, 255, 512, 700, 1023], dtype=torch.int64, device=dev)
    rc = bridge.run_pa_scatter_ori_kv(
        new_kv_bf16.to(dev).contiguous().data_ptr(), swa_loc.data_ptr(), dst_ori.data_ptr(),
        6, 1, num_pages * 128, stream,
    )
    assert rc == 0
    torch.npu.synchronize()
    dst_flat = dst_ori.view(-1, 544).cpu()
    for r, sl in enumerate(swa_loc.cpu().tolist()):
        assert torch.equal(dst_flat[sl], expected_544[r]), f"scatter byte mismatch row={r}"
    print("[PASS] run_pa_scatter_ori_kv bit-exact against mxfp8_bf16 encoder!")

    # 4. End-to-end fused PA NormalAttn (ag_run_hc_pa_mx8) vs PyTorch FP32 reference!
    ws = torch.zeros(6 * 1024 * 1024, dtype=torch.uint8, device=dev)
    table = _rope_table(1024, dev)
    w_in = (torch.randn(1792, D) * 0.02).to(torch.bfloat16).to(dev)
    w_q = (torch.randn(4096, 1280) * 0.02).to(torch.bfloat16).to(dev)
    w_a = (torch.randn(1024, 4096) * 0.02).to(torch.bfloat16).to(dev)
    w_b = (torch.randn(D, 1024) * 0.02).to(torch.bfloat16).to(dev)
    b_in, sb_in = pack_mx8_weight(w_in, 64)
    b_q, sb_q = pack_mx8_weight(w_q, 128)
    b_a, sb_a = pack_mx8_weight(w_a, 32)
    b_b, sb_b = pack_mx8_weight(w_b, 80)

    qn = (torch.ones(1280) + 0.1 * torch.randn(1280)).to(torch.bfloat16).to(dev)
    kn = (torch.ones(512) + 0.1 * torch.randn(512)).to(torch.bfloat16).to(dev)
    sink = (torch.randn(8) * 0.5).float().to(dev)
    hc_fn = (torch.randn(24, 4 * D) * 0.01).float().to(dev)
    fn_dual = pack_fn_dual(hc_fn)
    hc_base = torch.zeros(32, dtype=torch.float32, device=dev)
    hc_base[:24] = torch.randn(24) * 0.1
    hc_scale = torch.zeros(8, dtype=torch.float32, device=dev)
    hc_scale[:3] = torch.tensor([0.1, 0.1, 0.1])
    hc_norm = (torch.ones(D) + 0.1 * torch.randn(D)).float().to(dev)

    h_in = (torch.randn(6, 1, 4, D) * 0.3).to(torch.bfloat16).to(dev)
    pre_in = torch.softmax(torch.randn(6, 1, 4), dim=-1).float().to(dev)
    x_prev = (torch.randn(6, D) * 0.2).float().to(dev)
    post_prev = (torch.rand(6, 1, 4) * 0.5 + 0.5).float().to(dev)
    comb_prev = _sinkhorn(torch.randn(6, 1, 4, 4), 20, 1e-6).float().to(dev)

    out_f32 = torch.empty((1, 6, D), dtype=torch.float32, device=dev)
    res_out = torch.empty((6, 1, 4, D), dtype=torch.bfloat16, device=dev)
    next_pre = torch.empty((6, 1, 4), dtype=torch.float32, device=dev)
    next_post = torch.empty((6, 1, 4), dtype=torch.float32, device=dev)
    next_comb = torch.empty((6, 1, 4, 4), dtype=torch.float32, device=dev)

    eps = 1e-20
    hc_eps = 1e-6

    cases = [
        ("pos=20 ncp=0 merge=0", 20, 0, 128, 0, [0]*6),
        ("pos=20 ncp=512 partial_r2 merge=0", 20, 512, 64, 0, [10, 10, 11, 11, 12, 12]),
        ("pos=500 ncp=512 all_empty merge=1", 500, 512, 64, 1, [0, 0, 0, 0, 0, 0]),
        ("pos=500 ncp=512 full_r1 merge=1", 500, 512, 128, 1, [500, 501, 502, 503, 504, 505]),
    ]

    for name, test_pos, ncp, cmp_pg_sz, merge_mode, cmp_lens in cases:
        pos_t = torch.arange(test_pos, test_pos + 6, dtype=torch.int64, device=dev)
        assert bridge.run_pa_gather_ori_kv(
            ori_kv.data_ptr(), swa_pt.data_ptr(), pos_t.data_ptr(),
            lut_fp8.data_ptr(), pa_ring.data_ptr(), win_mask.data_ptr(), num_pages, stream,
        ) == 0

        if ncp > 0:
            cmp_raw, _ = make_random_cmp_rows(num_pages * cmp_pg_sz)
            cmp_kv = cmp_raw.view(num_pages, cmp_pg_sz, 1, 320).to(dev).contiguous()
            cmp_pt = torch.tensor([[3, 6, 1, 4, 2, 0, 5, 7]], dtype=torch.int32, device=dev)
            topk = torch.randint(0, num_pages * cmp_pg_sz, (6, 512), dtype=torch.int32, device=dev)
            tl = torch.tensor([[v] for v in cmp_lens], dtype=torch.int32, device=dev)
            assert bridge.run_pa_gather_cmp_kv(
                cmp_kv.data_ptr(), cmp_pt.data_ptr(), topk.data_ptr(), tl.data_ptr(),
                lut_fp4.data_ptr(), pa_cp.data_ptr(), cmp_mask.data_ptr(), 6, cmp_pg_sz, num_pages, stream,
            ) == 0
        else:
            cmp_mask.fill_(-1e30)

        arr = (_PTR * 31)(
            b_in.data_ptr(), sb_in.data_ptr(), qn.data_ptr(), kn.data_ptr(),
            b_q.data_ptr(), sb_q.data_ptr(), b_a.data_ptr(), sb_a.data_ptr(),
            b_b.data_ptr(), sb_b.data_ptr(), pa_ring.data_ptr(), pa_cp.data_ptr(),
            table.data_ptr(), sink.data_ptr(), out_f32.data_ptr(), ws.data_ptr(),
            h_in.data_ptr(), pre_in.data_ptr(), fn_dual.data_ptr(),
            x_prev.data_ptr() if merge_mode else 0,
            post_prev.data_ptr() if merge_mode else 0,
            comb_prev.data_ptr() if merge_mode else 0,
            hc_base.data_ptr(), hc_scale.data_ptr(), hc_norm.data_ptr(),
            res_out.data_ptr() if merge_mode else 0, 0, 0,
            next_pre.data_ptr(), next_post.data_ptr(), next_comb.data_ptr(),
        )
        rc = attn_lib.ag_run_hc_pa_mx8(
            arr, pos_t.data_ptr(), win_mask.data_ptr(), cmp_mask.data_ptr(),
            test_pos, ncp, 512 * 512 if ncp else 0, 6, merge_mode,
            eps, 1 if merge_mode else 0, hc_eps, eps, 20, 9, stream,
        )
        assert rc == 0
        torch.npu.synchronize()

        # Check zero NaN/Inf
        assert torch.isfinite(out_f32).all(), f"{name}: NaN/Inf in out_f32!"
        assert torch.isfinite(next_pre).all() and torch.isfinite(next_post).all() and torch.isfinite(next_comb).all()

        # PyTorch FP32 reference
        if merge_mode == 1:
            h_eff = (
                torch.matmul(comb_prev.squeeze(1).transpose(-1, -2), h_in.squeeze(1).float())
                + post_prev.squeeze(1).unsqueeze(-1) * x_prev.to(torch.bfloat16).float().unsqueeze(-2)
            ).to(torch.bfloat16)
        else:
            h_eff = h_in.squeeze(1)
        x_raw = (h_eff.float() * pre_in.squeeze(1).unsqueeze(-1)).sum(-2)
        x_in_ref = (x_raw * torch.rsqrt(x_raw.square().mean(-1, keepdim=True) + eps) * hc_norm).to(torch.bfloat16)

        qkv = F.linear(x_in_ref.float(), w_in.float())
        qr_ref = _rmsnorm(qkv[:, :1280].to(torch.bfloat16), qn, eps)
        new_kv_ref = _rotate(_rmsnorm(qkv[:, 1280:].to(torch.bfloat16), kn, eps), table[test_pos : test_pos + 6])
        q_ref = _rotate(F.linear(qr_ref.float(), w_q.float()).view(6, 8, 512).to(torch.bfloat16), table[test_pos : test_pos + 6])

        ring_f = pa_ring.float()
        wm_f = win_mask.float()
        cp_f = pa_cp.float()
        cm_f = cmp_mask.float()
        attn_outs = []
        for b in range(6):
            k_win = ring_f.clone()
            m_win = wm_f.clone()
            for d in range(b + 1):
                sl = (test_pos + d) & 127
                k_win[sl] = new_kv_ref[b if False else d].float()
                m_win[sl] = 0.0
            if ncp > 0:
                k_all = torch.cat([k_win, cp_f[b]], dim=0)
                m_all = torch.cat([m_win, cm_f[b]], dim=0)
            else:
                k_all = k_win
                m_all = m_win
            scores = (q_ref[b].float() @ k_all.T) * (512.0 ** -0.5)
            scores = scores.masked_fill(m_all.unsqueeze(0) < -1e20, -float("inf"))
            scores_cat = torch.cat([scores, sink.unsqueeze(1)], dim=-1)
            probs = torch.softmax(scores_cat, dim=-1)[:, :-1]
            attn_outs.append((probs @ k_all).to(torch.bfloat16))
        mixed = torch.stack(attn_outs, dim=0)
        mixed_inv = _rotate(mixed, table[test_pos : test_pos + 6], inverse=True).view(6, 4096)
        down_ref = F.linear(mixed_inv.float(), w_a.float()).to(torch.bfloat16)
        out_ref = F.linear(down_ref.float(), w_b.float())

        cos = F.cosine_similarity(out_f32.view(-1), out_ref.view(-1), dim=0).item()
        rel = (out_f32.view(-1) - out_ref.view(-1)).norm().item() / (out_ref.view(-1).norm().item() + 1e-8)
        print(f"  [CASE] {name:38s} | cos={cos:.6f} rel_l2={rel:.4f}")
        assert cos > 0.995, f"{name}: cosine too low ({cos})"

    print("ALL PA_BBND KV BRIDGE + TPOT41 NORMAL ATTN TESTS PASSED!")


if __name__ == "__main__":
    main()
