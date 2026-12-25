#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Multi-batch regression & NPU parity tests for DeepSeek-V4.1-Flash TPOT41.

CPU tests validate `_call_opt41_replay_meta_batch` argument bounds/packing and
`Tpot41TargetRuntime.run_moe_fused_post` chunking/flag logic.

With `--npu [--build-dir PATH]`, tests the live Ascend 950DT kernels:
  1. `run_pa_opt41_replay_meta_batch` (mixed lengths, padded row, non-64B-aligned
     bt_stride=66, negative full_loc sentinel, swa_loc zero-tail) + opcmd null guard.
  2. `ag_vocab_logits_f32_mx8` multi-batch path (`B=12, 24, 48`) vs `B=6` & FP32 ref.
  3. `project_ffn_tp8_mb` (`libmoe_mb.so`) vs `project_ffn_tp8_local` (`libmoe.so`)
     across `rows=1, 6, 12, 19, 24, 48, 64`, BF16/FP32 attn, fused mHC post, and
     adversarial >16-token same-expert routing + opcmd null guard.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import os
from pathlib import Path
import sys
import types
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ref_mhc_post(res: torch.Tensor, x: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """Reference bf16 mHC post-merge matching moe_mb.asc:post_merge_128_vf & dsv4_mhc.post_torch."""
    h = res.float()  # [T, 4, D]
    xf = x.to(torch.bfloat16).float()  # [T, D]
    c = comb.float().reshape(-1, 4, 4)  # [T, 4, 4]
    p = post.float().reshape(-1, 4)  # [T, 4]
    # out[:, s, :] = sum_j h[:, j, :] * comb[:, j, s] + x * post[:, s]
    y = torch.einsum("tjd,tjs->tsd", h, c) + xf[:, None, :] * p[:, :, None]
    return y.to(torch.bfloat16)


def test_python_multibs_guards() -> None:
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import (
        D,
        Tpot41TargetRuntime,
        _call_opt41_replay_meta_batch,
    )

    seen: dict = {}

    def _fake_batch_opcmd(
        fn_ptr, parr, bs, req_stride, bt_stride, ps, pages_packed, map_len, n_loc_packed, n_tok, dflags
    ):
        seen["fn_ptr"] = fn_ptr
        seen["ptrs"] = [parr[i] for i in range(14)]
        seen["bs"] = bs
        seen["bt_stride"] = bt_stride
        seen["pages_packed"] = pages_packed
        seen["n_loc_packed"] = n_loc_packed
        seen["n_tok"] = n_tok
        seen["dflags"] = dflags
        return 0

    fake_opcmd = types.SimpleNamespace(
        enabled=True,
        has_opt41_meta_batch=True,
        lib=types.SimpleNamespace(opcmd_pa_opt41_replay_meta_batch=_fake_batch_opcmd),
    )

    req_to_tok = torch.zeros((8, 512), dtype=torch.int32)
    req_idx = torch.arange(4, dtype=torch.int32)
    f2s = torch.arange(512, dtype=torch.int32)
    out_loc = torch.arange(24, dtype=torch.int32)
    bt = torch.zeros((4, 66), dtype=torch.int32)
    swa_loc = torch.zeros((24,), dtype=torch.int32)
    seq_dev = torch.tensor([130, 390, 0, 250], dtype=torch.int32)

    ok = _call_opt41_replay_meta_batch(
        fake_opcmd, object(), 456, "cpu",
        req_to_token=req_to_tok, req_pool_indices=req_idx, full_to_swa_mapping=f2s,
        out_cache_loc=out_loc, block_tables=bt, block_tables_swa=None, swa_page_table=None,
        cycle_tbl=None, actual_seq_lengths_kv=None, start_pos=None, seqused=None,
        live_mask_buf=None, swa_loc_out=swa_loc, seq_lens_dev=seq_dev,
        bs=4, n_tok=6, page_size=128, max_seq_pages=4, clear_to_pages=66, n_loc=18, swa_loc_cap=24,
    )
    assert ok
    assert seen["bs"] == 4 and seen["bt_stride"] == 66 and seen["n_tok"] == 6
    assert seen["pages_packed"] == (4 | (66 << 16))
    assert seen["n_loc_packed"] == (18 | (24 << 16))
    assert seen["ptrs"][13] == seq_dev.data_ptr()

    # Reject out-of-range bs / pages / mismatched table strides / missing seq_lens_dev
    for bad_kw in (
        dict(bs=0),
        dict(bs=65),
        dict(page_size=0),
        dict(max_seq_pages=0x10000),
        dict(clear_to_pages=0x10000),
        dict(seq_lens_dev=None),
        dict(seq_lens_dev=torch.zeros((3,), dtype=torch.int32)),
        dict(block_tables_swa=torch.zeros((4, 32), dtype=torch.int32)),
    ):
        kw = dict(
            req_to_token=req_to_tok, req_pool_indices=req_idx, full_to_swa_mapping=f2s,
            out_cache_loc=out_loc, block_tables=bt, block_tables_swa=None, swa_page_table=None,
            cycle_tbl=None, actual_seq_lengths_kv=None, start_pos=None, seqused=None,
            live_mask_buf=None, swa_loc_out=swa_loc, seq_lens_dev=seq_dev,
            bs=4, n_tok=6, page_size=128, max_seq_pages=4, clear_to_pages=66, n_loc=18, swa_loc_cap=24,
        )
        kw.update(bad_kw)
        assert not _call_opt41_replay_meta_batch(fake_opcmd, object(), 456, "cpu", **kw), f"should reject {bad_kw}"

    # Verify run_moe_fused_post 64-row chunking & call count
    rt = Tpot41TargetRuntime.__new__(Tpot41TargetRuntime)
    rt.device = torch.device("cpu")
    chunks: list[tuple[int, bool, bool]] = []

    def _fake_chunk(lid, h, attn, post, comb, pre, out_res, out_pre, *, fuse_post=True, with_comm=True):
        chunks.append((int(h.shape[0]), fuse_post, with_comm))
        out_res.fill_(1.0)
        out_pre.fill_(0.25)

    rt._run_moe_mb_chunk = _fake_chunk
    for t_in, exp_chunks in ((12, [12]), (48, [48]), (64, [64]), (70, [64, 6])):
        chunks.clear()
        out_res, out_pre = rt.run_moe_fused_post(
            0,
            torch.zeros((t_in, 4, D), dtype=torch.bfloat16),
            torch.zeros((t_in, D), dtype=torch.bfloat16),
            torch.zeros((t_in, 4), dtype=torch.float32),
            torch.zeros((t_in, 4, 4), dtype=torch.float32),
            torch.zeros((t_in, 4), dtype=torch.float32),
        )
        assert out_res.shape == (t_in, 4, D) and out_pre.shape == (t_in, 4)
        assert [c[0] for c in chunks] == exp_chunks
        assert all(c[1] and c[2] for c in chunks)

    print("[PASS] Python multi-batch guards & chunking checks!")


def _test_npu_opt41_meta_batch(bridge, opcmd_lib, dev: torch.device, stream: int) -> None:
    _PTR, u32, i32 = ct.c_void_p, ct.c_uint32, ct.c_int
    bridge.run_pa_opt41_replay_meta_batch.argtypes = [ct.POINTER(_PTR)] + [u32] * 9 + [_PTR]
    bridge.run_pa_opt41_replay_meta_batch.restype = i32
    opcmd_lib.opcmd_pa_opt41_replay_meta_batch.argtypes = [_PTR, ct.POINTER(_PTR)] + [u32] * 9
    opcmd_lib.opcmd_pa_opt41_replay_meta_batch.restype = i32

    assert opcmd_lib.opcmd_pa_opt41_replay_meta_batch(0, None, 4, 512, 66, 128, 4 | (66 << 16), 512, 0, 6, 0) == -1

    bs, n_tok, ps, bt_stride, req_stride, map_len = 4, 6, 128, 66, 1024, 2048
    req_to_tok = torch.full((8, req_stride), -1, dtype=torch.int32, device=dev)
    f2s = torch.full((map_len,), -1, dtype=torch.int32, device=dev)
    for loc in range(0, map_len, 128):
        f2s[loc] = (loc + 128) % map_len
    f2s[512] = -1  # intentionally unmapped SWA page

    # Row 0 (req 2): live=130 -> final=136 -> 2 pages
    req_to_tok[2, 0] = 128
    req_to_tok[2, 128] = 512
    # Row 1 (req 5): live=390 -> final=396 -> 4 pages
    req_to_tok[5, 0] = 256
    req_to_tok[5, 128] = 384
    req_to_tok[5, 256] = 640
    req_to_tok[5, 384] = 768
    # Row 2 (req 0): PADDED DUMMY ROW live=0!
    req_to_tok[0, 0] = 896
    # Row 3 (req 7): live=250 -> final=256 -> 2 pages, page 1 has negative sentinel -5
    req_to_tok[7, 0] = 1024
    req_to_tok[7, 128] = -5

    req_idx = torch.tensor([2, 5, 0, 7], dtype=torch.int32, device=dev)
    seq_dev = torch.tensor([130, 390, 0, 250], dtype=torch.int32, device=dev)
    out_loc = torch.tensor(
        [128, 256, -1, -5, 9999, 512] * 3 + [384] * 6, dtype=torch.int32, device=dev
    )  # 24 elems, pass n_loc=18, swa_loc_cap=24 -> [18..24) must be zeroed!
    bt = torch.full((bs, bt_stride), 77, dtype=torch.int32, device=dev)
    bts = torch.full((bs, bt_stride), 77, dtype=torch.int32, device=dev)
    spt = torch.full((bs, bt_stride), 77, dtype=torch.int32, device=dev)
    act = torch.full((bs,), -9, dtype=torch.int32, device=dev)
    sp = torch.full((bs,), -9, dtype=torch.int32, device=dev)
    su = torch.full((bs,), -9, dtype=torch.int32, device=dev)
    lm = torch.full((bs * n_tok,), -9, dtype=torch.int32, device=dev)
    slo = torch.full((24,), 99, dtype=torch.int32, device=dev)

    p14 = (_PTR * 14)(
        req_to_tok.data_ptr(), req_idx.data_ptr(), f2s.data_ptr(), out_loc.data_ptr(),
        bt.data_ptr(), bts.data_ptr(), spt.data_ptr(), 0,
        act.data_ptr(), sp.data_ptr(), su.data_ptr(), lm.data_ptr(), slo.data_ptr(), seq_dev.data_ptr(),
    )
    rc = bridge.run_pa_opt41_replay_meta_batch(
        p14, bs, req_stride, bt_stride, ps, 4 | (bt_stride << 16),
        map_len, 18 | (24 << 16), n_tok, 0, stream,
    )
    assert rc == 0, f"run_pa_opt41_replay_meta_batch rc={rc}"
    torch.npu.synchronize()

    bt_c, bts_c, spt_c = bt.cpu(), bts.cpu(), spt.cpu()
    assert bt_c[0, :6].tolist() == [1, 4, 0, 0, 0, 0] and bt_c[0, 2:].abs().sum().item() == 0
    assert bts_c[0, :6].tolist() == [2, -1, 0, 0, 0, 0] and bts_c[0, 2:].abs().sum().item() == 0
    assert bt_c[1, :6].tolist() == [2, 3, 5, 6, 0, 0] and bt_c[1, 4:].abs().sum().item() == 0
    assert bts_c[1, :6].tolist() == [3, 4, 6, 7, 0, 0] and bts_c[1, 4:].abs().sum().item() == 0
    assert bt_c[2].abs().sum().item() == 0 and bts_c[2].abs().sum().item() == 0 and spt_c[2].abs().sum().item() == 0
    assert bt_c[3, :6].tolist() == [8, -1, 0, 0, 0, 0] and bt_c[3, 2:].abs().sum().item() == 0
    assert bts_c[3, :6].tolist() == [9, -1, 0, 0, 0, 0] and bts_c[3, 2:].abs().sum().item() == 0
    assert torch.equal(bts_c, spt_c)
    assert act.cpu().tolist() == [136, 396, 1, 256]
    assert sp.cpu().tolist() == [130, 390, 0, 250]
    assert su.cpu().tolist() == [6, 6, 0, 6]
    assert lm.cpu().tolist() == [1] * 6 + [1] * 6 + [0] * 6 + [1] * 6
    exp_slo = [256, 384, -1, -1, -1, -1] * 3 + [0] * 6
    assert slo.cpu().tolist() == exp_slo, f"slo={slo.cpu().tolist()} vs {exp_slo}"
    print("[PASS] NPU run_pa_opt41_replay_meta_batch (bs=4, bt_stride=66, padded row, swa_loc tail)!")


def _test_npu_vocab_mb(vocab_lib, dev: torch.device, stream: int) -> None:
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import D, _alloc_aligned, _quantize_e4m3_e8m0

    _PTR, u32, i32 = ct.c_void_p, ct.c_uint32, ct.c_int
    vocab_lib.ag_vocab_top1_ws_bytes.argtypes = []
    vocab_lib.ag_vocab_top1_ws_bytes.restype = u32
    vocab_lib.ag_vocab_logits_f32_mx8.argtypes = [_PTR] * 5 + [u32, u32, u32, _PTR]
    vocab_lib.ag_vocab_logits_f32_mx8.restype = i32

    torch.manual_seed(42)
    n_local = 16160  # real DeepSeek-V4.1 TP8 vocab shard (my_tiles=16 -> exercises L0C double-buffer wrap!)
    w_f32 = (torch.randn((n_local, D), dtype=torch.float32, device=dev) * 0.1).contiguous()
    raw, scales = _quantize_e4m3_e8m0(w_f32)
    nt, kt, n16 = n_local // 32, D // 256, 2
    b_mx = raw.reshape(nt, n16, 16, kt, 8, 32).permute(0, 3, 4, 1, 2, 5).contiguous().view(nt, kt * 32 * 256)
    sb_mx = scales.reshape(nt, n16, 16, kt, 4, 2).permute(0, 3, 1, 4, 2, 5).contiguous().view(nt, kt * (32 * 256) // 32)
    packed = torch.cat([sb_mx, b_mx], dim=1).contiguous()
    sb_view = packed[:, : sb_mx.size(1)]
    ws = _alloc_aligned((max(int(vocab_lib.ag_vocab_top1_ws_bytes()), 1024 * 1024),), torch.uint8, dev, 512)
    ws.zero_()

    for b_sz in (12, 24, 48):
        x = _alloc_aligned((b_sz, D), torch.float32, dev, 64)
        x.copy_(torch.randn((b_sz, D), dtype=torch.float32, device=dev) * 0.25)
        out_mb = _alloc_aligned((b_sz, n_local), torch.float32, dev, 64)
        out_mb.fill_(-1234.0)
        rc = vocab_lib.ag_vocab_logits_f32_mx8(
            x.data_ptr(), packed.data_ptr(), sb_view.data_ptr(), out_mb.data_ptr(), ws.data_ptr(),
            b_sz, n_local, D, _PTR(stream),
        )
        assert rc == 0, f"ag_vocab_logits_f32_mx8 B={b_sz} rc={rc}"
        torch.npu.synchronize()

        # Compare every 6-row slice against B=6 single-batch kernel AND against FP32 matmul!
        ref_chunks = []
        for lo in range(0, b_sz, 6):
            x6 = _alloc_aligned((6, D), torch.float32, dev, 64)
            x6.copy_(x[lo : lo + 6])
            o6 = _alloc_aligned((6, n_local), torch.float32, dev, 64)
            rc6 = vocab_lib.ag_vocab_logits_f32_mx8(
                x6.data_ptr(), packed.data_ptr(), sb_view.data_ptr(), o6.data_ptr(), ws.data_ptr(),
                6, n_local, D, _PTR(stream),
            )
            assert rc6 == 0
            torch.npu.synchronize()
            ref_chunks.append(o6.cpu())
        ref_b6 = torch.cat(ref_chunks, dim=0)
        got = out_mb.cpu()
        max_abs = float((got - ref_b6).abs().max().item())
        fp32_ref = (x.float() @ w_f32.t()).cpu()
        cos = float(torch.nn.functional.cosine_similarity(got.flatten(), fp32_ref.flatten(), dim=0).item())
        assert max_abs <= 1e-4, f"vocab MB B={b_sz} vs B=6 mismatch: max_abs={max_abs}"
        assert cos >= 0.999, f"vocab MB B={b_sz} vs FP32 cos={cos}"
        print(f"  [OK] vocab_mb B={b_sz}: max_abs_vs_B6={max_abs:.2e}, cos_vs_fp32={cos:.6f}")
    print("[PASS] NPU ag_vocab_logits_f32_mx8 multi-batch (B=12, 24, 48)!")


def _test_npu_moe_mb(moe_lib, moe_mb_lib, opcmd_lib, dev: torch.device, stream: int) -> None:
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import (
        D,
        E_TARGET,
        H_LOCAL,
        _TARGET_SPEC_KEYS,
        _alloc_aligned,
        _mx4_lut,
        pack_sym288_local,
        _target_scratch_spec,
    )

    _PTR, u32, f32, i32 = ct.c_void_p, ct.c_uint32, ct.c_float, ct.c_int
    moe_local = moe_lib.project_ffn_tp8_local
    moe_local.argtypes = [ct.POINTER(_PTR), u32, u32, f32, f32, f32, f32, _PTR]
    moe_local.restype = i32

    mb_ws_fn = moe_mb_lib.moe_mb_ws_misc_bytes
    mb_ws_fn.argtypes = []
    mb_ws_fn.restype = ct.c_uint64
    mb_fn = moe_mb_lib.project_ffn_tp8_mb
    mb_fn.argtypes = [ct.POINTER(_PTR), u32, u32, u32, f32, f32, f32, f32, ct.POINTER(_PTR), _PTR]
    mb_fn.restype = i32

    opcmd_lib.opcmd_moe_ffn_mb.argtypes = [
        _PTR, ct.POINTER(_PTR), u32, u32, u32, f32, f32, f32, f32, ct.POINTER(_PTR)
    ]
    opcmd_lib.opcmd_moe_ffn_mb.restype = i32
    assert opcmd_lib.opcmd_moe_ffn_mb(0, None, 6, 0, 0, 1.0, 1.5, 1e-6, 1e-6, None) == -1

    # Build one synthetic sym-288 layer with real MXFP4 packing (takes ~1s on NPU)
    torch.manual_seed(123)
    w13_q = torch.randint(0, 256, (E_TARGET, 2, H_LOCAL, D // 2), dtype=torch.uint8, device=dev)
    w13_s = torch.randint(120, 126, (E_TARGET, 2, H_LOCAL, D // 32), dtype=torch.uint8, device=dev)
    w2_q = torch.randint(0, 256, (E_TARGET, D, H_LOCAL // 2), dtype=torch.uint8, device=dev)
    w2_s = torch.randint(120, 126, (E_TARGET, D, H_LOCAL // 32), dtype=torch.uint8, device=dev)
    b, sb, db, dsb = pack_sym288_local(w13_q, w13_s, w2_q, w2_s)
    del w13_q, w13_s, w2_q, w2_s

    gate = (torch.randn((E_TARGET, D), dtype=torch.float32, device=dev) * 0.05).to(torch.bfloat16).contiguous()
    bias = (torch.randn((E_TARGET,), dtype=torch.float32, device=dev) * 0.05).contiguous()
    shup = (torch.randn((2 * H_LOCAL, D), dtype=torch.float32, device=dev) * 0.05).to(torch.bfloat16).contiguous()
    shdown = (torch.randn((D, H_LOCAL), dtype=torch.float32, device=dev) * 0.05).to(torch.bfloat16).contiguous()
    fn = (torch.randn((24, 4 * D), dtype=torch.float32, device=dev) * 0.02).contiguous()
    base = _alloc_aligned((32,), torch.float32, dev, 64)
    base.zero_()
    base[:24].copy_(torch.randn((24,), dtype=torch.float32, device=dev) * 0.1)
    hc_scale = _alloc_aligned((8,), torch.float32, dev, 64)
    hc_scale.zero_()
    hc_scale[:3].fill_(0.05)
    norm = (torch.ones((D,), dtype=torch.float32, device=dev) + 0.05 * torch.randn((D,), device=dev)).contiguous()
    table = _mx4_lut(dev)
    scalars = (1.0, 1.5, 1e-6, 1e-6)

    # Setup libmoe.so 6-row reference buffers
    spec6 = _target_scratch_spec(6)
    v6 = {k: _alloc_aligned(shp, dt, dev, 64) for k, (dt, shp) in spec6.items()}
    v6.update(
        gate=gate, bias=bias, shup=shup, shdown=shdown,
        b=b, sb=sb, db=db, dsb=dsb, table=table,
        fn=fn, base=base, scale=hc_scale, norm=norm,
    )
    for k, shp, dt in (
        ("h", (6, 1, 4, D), torch.bfloat16),
        ("attn", (6, 1, D), torch.float32),
        ("post", (6, 1, 4), torch.float32),
        ("comb", (6, 1, 4, 4), torch.float32),
        ("pre", (6, 1, 4), torch.float32),
    ):
        v6[k] = _alloc_aligned(shp, dt, dev, 64)
    ptrs39 = (_PTR * 39)(*[v6[k].data_ptr() for k in _TARGET_SPEC_KEYS])

    def _run_ref6(h_in, attn_f32_in, post_in, comb_in, pre_in):
        t = int(h_in.shape[0])
        res_l, out_l, pre_l, post_l, comb_l = [], [], [], [], []
        for lo in range(0, t, 6):
            r = min(6, t - lo)
            hi = lo + r
            def _pad(x):
                return x if r == 6 else torch.cat([x, x[:1].expand(6 - r, *x.shape[1:])], dim=0)
            v6["h"].copy_(_pad(h_in[lo:hi]).reshape(6, 1, 4, D))
            v6["attn"].copy_(_pad(attn_f32_in[lo:hi]).reshape(6, 1, D))
            v6["post"].copy_(_pad(post_in[lo:hi]).reshape(6, 1, 4))
            v6["comb"].copy_(_pad(comb_in[lo:hi]).reshape(6, 1, 4, 4))
            v6["pre"].copy_(_pad(pre_in[lo:hi]).reshape(6, 1, 4))
            rc = moe_local(ptrs39, 6, 0, *scalars, _PTR(stream))
            assert rc == 0, f"project_ffn_tp8_local rc={rc}"
            torch.npu.synchronize()
            res_l.append(v6["res"].view(6, 4, D)[:r].clone())
            out_l.append(v6["out"].view(6, D)[:r].clone())
            pre_l.append(v6["next_pre"].view(6, 4)[:r].clone())
            post_l.append(v6["next_post"].view(6, 4)[:r].clone())
            comb_l.append(v6["next_comb"].view(6, 4, 4)[:r].clone())
        return (
            torch.cat(res_l, 0),
            torch.cat(out_l, 0),
            torch.cat(pre_l, 0),
            torch.cat(post_l, 0),
            torch.cat(comb_l, 0),
        )

    # Setup libmoe_mb.so workspace
    ws_misc = _alloc_aligned((int(mb_ws_fn()),), torch.uint8, dev, 64)
    ws_a = _alloc_aligned((384, 20, 4096), torch.uint8, dev, 64)
    ws_sa = _alloc_aligned((384, 20, 128), torch.uint8, dev, 64)
    w_ptrs = (
        gate.data_ptr(), bias.data_ptr(), shup.data_ptr(), shdown.data_ptr(),
        b.data_ptr(), sb.data_ptr(), db.data_ptr(), dsb.data_ptr(),
        table.data_ptr(), fn.data_ptr(), base.data_ptr(), hc_scale.data_ptr(), norm.data_ptr(),
    )

    def _run_case(name: str, rows: int, attn_bf16: bool, fuse_post: bool, forced_same_experts: bool = False):
        if forced_same_experts:
            bias.fill_(-5.0)
            bias[:6].fill_(10.0)
        else:
            torch.manual_seed(777 + rows)
            bias.copy_(torch.randn((E_TARGET,), dtype=torch.float32, device=dev) * 0.05)

        h = _alloc_aligned((rows, 4, D), torch.bfloat16, dev, 64)
        h.copy_((torch.randn((rows, 4, D), device=dev) * 0.3).to(torch.bfloat16))
        attn_bf = _alloc_aligned((rows, D), torch.bfloat16, dev, 64)
        attn_bf.copy_((torch.randn((rows, D), device=dev) * 0.3).to(torch.bfloat16))
        attn_f32 = _alloc_aligned((rows, D), torch.float32, dev, 64)
        attn_f32.copy_(attn_bf.float())
        post = _alloc_aligned((rows, 4), torch.float32, dev, 64)
        post.copy_(torch.rand((rows, 4), device=dev) * 0.5 + 0.25)
        comb = _alloc_aligned((rows, 4, 4), torch.float32, dev, 64)
        c_raw = torch.eye(4, device=dev)[None].expand(rows, 4, 4) * 0.7 + 0.075
        comb.copy_(c_raw)
        pre = _alloc_aligned((rows, 4), torch.float32, dev, 64)
        pre.copy_(torch.full((rows, 4), 0.25, device=dev))

        ref_res, ref_out, ref_pre, ref_post, ref_comb = _run_ref6(h, attn_f32, post, comb, pre)

        out_res = _alloc_aligned((rows, 4, D), torch.bfloat16, dev, 64)
        out_bf16 = _alloc_aligned((rows, D), torch.bfloat16, dev, 64)
        nxt_pre = _alloc_aligned((rows, 4), torch.float32, dev, 64)
        nxt_post = _alloc_aligned((rows, 4), torch.float32, dev, 64)
        nxt_comb = _alloc_aligned((rows, 4, 4), torch.float32, dev, 64)
        flags = (1 if attn_bf16 else 0) | (2 if fuse_post else 0)
        attn_ptr = attn_bf.data_ptr() if attn_bf16 else attn_f32.data_ptr()
        p26 = (_PTR * 26)(
            *w_ptrs,
            h.data_ptr(), attn_ptr, post.data_ptr(), comb.data_ptr(), pre.data_ptr(),
            out_res.data_ptr(), out_bf16.data_ptr(),
            nxt_pre.data_ptr(), nxt_post.data_ptr(), nxt_comb.data_ptr(),
            ws_misc.data_ptr(), ws_a.data_ptr(), ws_sa.data_ptr(),
        )
        rc = mb_fn(p26, rows, 0, flags, *scalars, None, _PTR(stream))
        assert rc == 0, f"{name}: project_ffn_tp8_mb rc={rc}"
        torch.npu.synchronize()

        pre_diff = float((nxt_pre.cpu() - ref_pre.cpu()).abs().max().item())
        post_diff = float((nxt_post.cpu() - ref_post.cpu()).abs().max().item())
        comb_diff = float((nxt_comb.cpu() - ref_comb.cpu()).abs().max().item())
        out_cos = float(
            torch.nn.functional.cosine_similarity(
                out_bf16.float().cpu().flatten(), ref_out.to(torch.bfloat16).float().cpu().flatten(), dim=0
            ).item()
        )
        out_max = float((out_bf16.float().cpu() - ref_out.to(torch.bfloat16).float().cpu()).abs().max().item())
        if fuse_post:
            exp_res = _ref_mhc_post(ref_res, ref_out, ref_post, ref_comb).float().cpu()
        else:
            exp_res = ref_res.float().cpu()
        res_cos = float(torch.nn.functional.cosine_similarity(out_res.float().cpu().flatten(), exp_res.flatten(), dim=0).item())
        res_max = float((out_res.float().cpu() - exp_res).abs().max().item())

        assert pre_diff <= 1e-4 and post_diff <= 1e-4 and comb_diff <= 1e-4, (
            f"{name}: mHC diff pre={pre_diff} post={post_diff} comb={comb_diff}"
        )
        assert out_cos >= 0.9995, f"{name}: out_bf16 cos={out_cos}, max={out_max}"
        assert res_cos >= 0.9995, f"{name}: out_res cos={res_cos}, max={res_max}"
        print(
            f"  [OK] {name:28s}: out_cos={out_cos:.6f} (max={out_max:.3e}), "
            f"res_cos={res_cos:.6f} (max={res_max:.3e}), mhc_max={max(pre_diff, post_diff, comb_diff):.2e}"
        )

    _run_case("rows=6_f32_nofuse", 6, attn_bf16=False, fuse_post=False)
    _run_case("rows=6_bf16_fused", 6, attn_bf16=True, fuse_post=True)
    _run_case("rows=1_bf16_fused", 1, attn_bf16=True, fuse_post=True)
    _run_case("rows=12_bf16_fused", 12, attn_bf16=True, fuse_post=True)
    _run_case("rows=19_same_exp_split", 19, attn_bf16=True, fuse_post=True, forced_same_experts=True)
    _run_case("rows=24_bf16_fused", 24, attn_bf16=True, fuse_post=True)
    _run_case("rows=48_bf16_fused", 48, attn_bf16=True, fuse_post=True)
    _run_case("rows=48_same_exp_3tasks", 48, attn_bf16=True, fuse_post=True, forced_same_experts=True)
    _run_case("rows=64_bf16_fused", 64, attn_bf16=True, fuse_post=True)
    print("[PASS] NPU project_ffn_tp8_mb (libmoe_mb.so) full parity vs libmoe.so!")


def test_npu_multibs_kernels(build_dir_arg: str | None = None) -> None:
    import torch_npu  # noqa: F401
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import resolve_tpot41_build_dir

    os.environ["TASK_QUEUE_ENABLE"] = "0"
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    build_dir = Path(build_dir_arg) if build_dir_arg else resolve_tpot41_build_dir()

    bridge = ct.CDLL(str((build_dir / "libpa_kv_bridge.so").resolve(strict=True)))
    opcmd_lib = ct.CDLL(str((build_dir / "libtpot41_opcmd.so").resolve(strict=True)))
    vocab_lib = ct.CDLL(str((build_dir / "libvocab.so").resolve(strict=True)))
    moe_lib = ct.CDLL(str((build_dir / "libmoe.so").resolve(strict=True)))
    moe_mb_lib = ct.CDLL(str((build_dir / "libmoe_mb.so").resolve(strict=True)))
    stream = int(torch.npu.current_stream(dev).npu_stream)

    _test_npu_opt41_meta_batch(bridge, opcmd_lib, dev, stream)
    _test_npu_vocab_mb(vocab_lib, dev, stream)
    _test_npu_moe_mb(moe_lib, moe_mb_lib, opcmd_lib, dev, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npu", action="store_true")
    parser.add_argument("--build-dir", type=str, default=None)
    args = parser.parse_args()
    test_python_multibs_guards()
    if args.npu:
        test_npu_multibs_kernels(args.build_dir)
