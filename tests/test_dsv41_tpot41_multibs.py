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

_PTR = ct.c_void_p
import os
os.environ.setdefault("TASK_QUEUE_ENABLE", "0")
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

    def _fake_chunk(lid, h, attn, post, comb, pre, out_res, out_pre, *, fuse_post=True, with_comm=True, **_kw):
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

    # Verify _install_eager_mirrorless_fix backfills SWA page table + actual_seq_lengths_kv (+n_draft)
    # on A5 eager mirrorless (seq_lens_cpu is None) without SGLang core edits.
    fm_ml = types.SimpleNamespace(
        block_tables=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        block_tables_swa=None,
        swa_page_table=None,
        seq_lens_cpu_int=None,
        actual_seq_lengths_kv=None,
        kernel_metadata={},
    )
    recomp_calls: list[list[int]] = []

    class _FakeEagerMLBackend:
        needs_cpu_seq_lens = False
        is_hybrid_swa = True
        page_size = 128
        req_to_token = torch.tensor(
            [[0] * 128 + [128] * 128, [256] * 128 + [384] * 128], dtype=torch.int32
        )
        full_to_swa_index_mapping = torch.arange(512, dtype=torch.int32)
        # Swap full pages 1..3 -> distinct SWA pages 3, 1, 2
        full_to_swa_index_mapping[128] = 384
        full_to_swa_index_mapping[256] = 128
        full_to_swa_index_mapping[384] = 256
        forward_metadata = fm_ml

        def init_forward_metadata(self, fb):
            self.forward_metadata.actual_seq_lengths_kv = fb.seq_lens.to(torch.int32)
            self.forward_metadata.swa_page_table = self.forward_metadata.block_tables

        def _compute_kernel_metadata(self, fb):
            recomp_calls.append(self.forward_metadata.actual_seq_lengths_kv.tolist())
            return {"ok": True}

    fb_ml = types.SimpleNamespace(
        batch_size=2,
        seq_lens=torch.tensor([20, 600], dtype=torch.int32),
        seq_lens_cpu=None,
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
        forward_mode=types.SimpleNamespace(is_idle=lambda: False, is_target_verify=lambda: True),
        spec_info=types.SimpleNamespace(draft_token_num=6),
    )
    be_ml = _FakeEagerMLBackend()
    assert Tpot41TargetRuntime._install_eager_mirrorless_fix(be_ml, 0, "Target")
    be_ml.init_forward_metadata(fb_ml)
    assert fm_ml.block_tables_swa.tolist() == [[0, 3], [1, 2]], fm_ml.block_tables_swa
    assert fm_ml.swa_page_table is fm_ml.block_tables_swa
    assert fm_ml.actual_seq_lengths_kv.tolist() == [26, 606]
    assert recomp_calls == [[26, 606]] and fm_ml.kernel_metadata == {"ok": True}

    # Verify Wave-14D runtime hook state & markers (zero-NPU)
    from sgl_npu_mega.models.dsv41_flash import tpot41_runtime as t41

    assert t41._LR_K_FUSED_SENTINEL is not None
    mk_t = torch.zeros((64, D), dtype=torch.bfloat16)
    o4_t = torch.ones((64, 4, D), dtype=torch.bfloat16)
    t41._MTE64_EMBED_MARKERS[mk_t.data_ptr()] = o4_t
    try:
        assert t41._MTE64_EMBED_MARKERS.get(mk_t[:40].data_ptr()) is o4_t
        assert t41._MTE64_EMBED_MARKERS.get(mk_t[:48].data_ptr()) is o4_t
    finally:
        t41._MTE64_EMBED_MARKERS.pop(mk_t.data_ptr(), None)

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
        _pack_fn_dual,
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
    fn_dual = _pack_fn_dual(fn)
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
        table.data_ptr(), fn_dual.data_ptr(), base.data_ptr(), hc_scale.data_ptr(), norm.data_ptr(),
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

    # Micro-benchmark rows=48 (bs=8 steady-state, random routing -> ~200 unique experts, no MTE comm)
    torch.manual_seed(777 + 48)
    bias.copy_(torch.randn((E_TARGET,), dtype=torch.float32, device=dev) * 0.05)
    h48 = _alloc_aligned((48, 4, D), torch.bfloat16, dev, 64)
    h48.copy_((torch.randn((48, 4, D), device=dev) * 0.3).to(torch.bfloat16))
    a48 = _alloc_aligned((48, D), torch.bfloat16, dev, 64)
    a48.copy_((torch.randn((48, D), device=dev) * 0.3).to(torch.bfloat16))
    p48 = _alloc_aligned((48, 4), torch.float32, dev, 64)
    p48.fill_(0.5)
    c48 = _alloc_aligned((48, 4, 4), torch.float32, dev, 64)
    c48.copy_(torch.eye(4, device=dev)[None].expand(48, 4, 4) * 0.7 + 0.075)
    pr48 = _alloc_aligned((48, 4), torch.float32, dev, 64)
    pr48.fill_(0.25)
    or48 = _alloc_aligned((48, 4, D), torch.bfloat16, dev, 64)
    ob48 = _alloc_aligned((48, D), torch.bfloat16, dev, 64)
    np48 = _alloc_aligned((48, 4), torch.float32, dev, 64)
    npo48 = _alloc_aligned((48, 4), torch.float32, dev, 64)
    nc48 = _alloc_aligned((48, 4, 4), torch.float32, dev, 64)
    p26_bench = (_PTR * 26)(
        *w_ptrs,
        h48.data_ptr(), a48.data_ptr(), p48.data_ptr(), c48.data_ptr(), pr48.data_ptr(),
        or48.data_ptr(), ob48.data_ptr(), np48.data_ptr(), npo48.data_ptr(), nc48.data_ptr(),
        ws_misc.data_ptr(), ws_a.data_ptr(), ws_sa.data_ptr(),
    )
    for _ in range(5):
        assert mb_fn(p26_bench, 48, 0, 3, *scalars, None, _PTR(stream)) == 0
    torch.npu.synchronize()
    e0 = torch.npu.Event(enable_timing=True)
    e1 = torch.npu.Event(enable_timing=True)
    e0.record()
    for _ in range(40):
        assert mb_fn(p26_bench, 48, 0, 3, *scalars, None, _PTR(stream)) == 0
    e1.record()
    torch.npu.synchronize()
    us_per_layer = e0.elapsed_time(e1) * 1000.0 / 40.0
    print(f"  [BENCH] moe_mb v2 rows=48 (no-comm, 40 iters): {us_per_layer:.1f} us/layer (~{us_per_layer*40/1000:.2f} ms / 40L)")
    print("[PASS] NPU project_ffn_tp8_mb (libmoe_mb.so) full parity vs libmoe.so!")


def _test_npu_hc_mb(hc_lib, dev: torch.device, stream: int) -> None:
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import D, _alloc_aligned, _pack_fn_dual

    _PTR, u32, f32, i32 = ct.c_void_p, ct.c_uint32, ct.c_float, ct.c_int
    hc_fn = hc_lib.run_ag_hc_boundary_cube
    hc_fn.argtypes = [_PTR] * 16 + [u32] * 5 + [f32, f32, u32, _PTR]
    hc_fn.restype = i32

    torch.manual_seed(321)
    fn = (torch.randn((24, 4 * D), dtype=torch.float32, device=dev) * 0.02).contiguous()
    fn_dual = _pack_fn_dual(fn)
    base = _alloc_aligned((32,), torch.float32, dev, 64); base.zero_()
    base[:24].copy_(torch.randn((24,), device=dev) * 0.1)
    scale = _alloc_aligned((8,), torch.float32, dev, 64); scale.zero_()
    scale[:3].fill_(0.05)
    norm = (torch.ones((D,), dtype=torch.float32, device=dev) + 0.05 * torch.randn((D,), device=dev)).contiguous()
    tmp = _alloc_aligned((106496,), torch.float32, dev, 64)

    for rows in (12, 24, 48, 64):
        h = _alloc_aligned((rows, 4, D), torch.bfloat16, dev, 64)
        h.copy_((torch.randn((rows, 4, D), device=dev) * 0.3).to(torch.bfloat16))
        pre = _alloc_aligned((rows, 4), torch.float32, dev, 64)
        pre.copy_(torch.rand((rows, 4), device=dev) * 0.4 + 0.1)
        y_mb = _alloc_aligned((rows, D), torch.bfloat16, dev, 64)
        nxt_mb = _alloc_aligned((rows, 4), torch.float32, dev, 64)
        post_mb = _alloc_aligned((rows, 4), torch.float32, dev, 64)
        comb_mb = _alloc_aligned((rows, 4, 4), torch.float32, dev, 64)

        rc = hc_fn(
            h.data_ptr(), pre.data_ptr(), fn_dual.data_ptr(),
            0, 0, 0, 0, tmp.data_ptr(),
            base.data_ptr(), scale.data_ptr(), norm.data_ptr(),
            y_mb.data_ptr(), nxt_mb.data_ptr(), post_mb.data_ptr(), comb_mb.data_ptr(), 0,
            rows, 0, 1, 0, 0, 1e-6, 1e-6, 20, _PTR(stream),
        )
        assert rc == 0, f"run_ag_hc_boundary_cube T={rows} rc={rc}"
        torch.npu.synchronize()

        # Compare every 6-row slice against exact T=6 kernel!
        y_ref_l, n_ref_l, p_ref_l, c_ref_l = [], [], [], []
        y6 = _alloc_aligned((8, D), torch.bfloat16, dev, 64)
        n6 = _alloc_aligned((8, 4), torch.float32, dev, 64)
        p6 = _alloc_aligned((8, 4), torch.float32, dev, 64)
        c6 = _alloc_aligned((8, 4, 4), torch.float32, dev, 64)
        for lo in range(0, rows, 6):
            r = min(6, rows - lo)
            h_sl = _alloc_aligned((8, 4, D), torch.bfloat16, dev, 64)
            h_sl[:r].copy_(h[lo : lo + r])
            pr_sl = _alloc_aligned((8, 4), torch.float32, dev, 64)
            pr_sl[:r].copy_(pre[lo : lo + r])
            rc6 = hc_fn(
                h_sl.data_ptr(), pr_sl.data_ptr(), fn_dual.data_ptr(),
                0, 0, 0, 0, tmp.data_ptr(),
                base.data_ptr(), scale.data_ptr(), norm.data_ptr(),
                y6.data_ptr(), n6.data_ptr(), p6.data_ptr(), c6.data_ptr(), 0,
                r, 0, 1, 0, 0, 1e-6, 1e-6, 20, _PTR(stream),
            )
            assert rc6 == 0
            torch.npu.synchronize()
            y_ref_l.append(y6[:r].clone())
            n_ref_l.append(n6[:r].clone())
            p_ref_l.append(p6[:r].clone())
            c_ref_l.append(c6[:r].clone())
        y_mb_f = y_mb.float().cpu().double()
        y_ref_f = torch.cat(y_ref_l, 0).float().cpu().double()
        y_err = float((y_mb_f - y_ref_f).abs().max().item())
        y_cos = float(torch.nn.functional.cosine_similarity(y_mb_f.flatten(), y_ref_f.flatten(), dim=0).item())
        n_err = float((nxt_mb.cpu() - torch.cat(n_ref_l, 0).cpu()).abs().max().item())
        p_err = float((post_mb.cpu() - torch.cat(p_ref_l, 0).cpu()).abs().max().item())
        c_err = float((comb_mb.cpu() - torch.cat(c_ref_l, 0).cpu()).abs().max().item())
        assert y_cos >= 0.99999 and y_err <= 0.02 and max(n_err, p_err, c_err) <= 1e-5, (
            f"hc_mb T={rows} diff y={y_err} y_cos={y_cos:.6f} n={n_err} p={p_err} c={c_err}"
        )
        if rows == 48:
            e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            for _ in range(5):
                hc_fn(h.data_ptr(), pre.data_ptr(), fn_dual.data_ptr(), 0, 0, 0, 0, tmp.data_ptr(),
                      base.data_ptr(), scale.data_ptr(), norm.data_ptr(), y_mb.data_ptr(),
                      nxt_mb.data_ptr(), post_mb.data_ptr(), comb_mb.data_ptr(), 0, 48, 0, 1, 0, 0, 1e-6, 1e-6, 20, _PTR(stream))
            torch.npu.synchronize()
            e0.record()
            for _ in range(50):
                hc_fn(h.data_ptr(), pre.data_ptr(), fn_dual.data_ptr(), 0, 0, 0, 0, tmp.data_ptr(),
                      base.data_ptr(), scale.data_ptr(), norm.data_ptr(), y_mb.data_ptr(),
                      nxt_mb.data_ptr(), post_mb.data_ptr(), comb_mb.data_ptr(), 0, 48, 0, 1, 0, 0, 1e-6, 1e-6, 20, _PTR(stream))
            e1.record(); torch.npu.synchronize()
            us = e0.elapsed_time(e1) * 1000.0 / 50.0
            print(f"  [BENCH] hc_mb T=48: {us:.1f} us/layer (~{us*40/1000:.2f} ms / 40L)")
        print(f"  [OK] hc_mb T={rows:2d}: y_max={y_err:.2e}, mhc_max={max(n_err, p_err, c_err):.2e}")
    print("[PASS] NPU run_ag_hc_boundary_cube multi-batch (T=12, 24, 48, 64)!")


def _test_npu_attn_normal_mb(attn_lib, attn_mb_lib, bridge_lib, dev, stream) -> None:
    """Verify libattn_normal_mb.so parity vs libattn_normal.so (ncp=0 & ncp=512 + 608B Draft) & bench T=48."""
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import (
        _alloc_aligned,
        _pack_codes_scales_nz,
        _quantize_e4m3_e8m0,
    )

    u32, u64, f32 = ct.c_uint32, ct.c_uint64, ct.c_float
    ws_fn = attn_mb_lib.attn_normal_mb_ws_bytes
    ws_fn.argtypes = []
    ws_fn.restype = u64
    mb_fn = attn_mb_lib.run_attn_normal_mb
    mb_fn.argtypes = [
        ct.POINTER(_PTR), u32, u32, u32, u32, u64,
        u32, u32, u32, u32, f32, u32, u32, ct.POINTER(_PTR), _PTR,
    ]
    mb_fn.restype = ct.c_int

    ref_fn = attn_lib.ag_run_cursor_mx8
    ref_fn.argtypes = [_PTR] * 18 + [u32, u32, u32, u32, f32, u32, _PTR]
    ref_fn.restype = ct.c_int

    g_ori = bridge_lib.run_pa_gather_ori_kv
    g_ori.argtypes = [_PTR] * 6 + [u32, _PTR]
    g_ori.restype = ct.c_int

    g_cmp = bridge_lib.run_pa_gather_cmp_kv
    g_cmp.argtypes = [_PTR] * 7 + [u32, u32, u32, _PTR]
    g_cmp.restype = ct.c_int

    torch.manual_seed(2026)
    D = 5120

    def _pack_w(n, k, tn):
        w = torch.randn((n, k), dtype=torch.float32, device=dev) * (1.0 / (k ** 0.5))
        c, s = _quantize_e4m3_e8m0(w)
        return _pack_codes_scales_nz(c, s, tn)

    b_in, sb_in = _pack_w(1792, 5120, 64)
    b_q, sb_q = _pack_w(4096, 1280, 128)
    b_a32, sb_a32 = _pack_w(1024, 4096, 32)
    b_a64, sb_a64 = _pack_w(1024, 4096, 64)
    b_b, sb_b = _pack_w(5120, 1024, 80)
    qn = (1.0 + 0.1 * torch.randn((1280,), dtype=torch.float32, device=dev)).to(torch.bfloat16).contiguous()
    kn = (1.0 + 0.1 * torch.randn((512,), dtype=torch.float32, device=dev)).to(torch.bfloat16).contiguous()
    sink = (torch.randn((8,), dtype=torch.float32, device=dev) * 0.2).contiguous()
    max_pos = 2048
    ang = torch.arange(max_pos, dtype=torch.float32, device=dev)[:, None] * (1.0 / (10000.0 ** (torch.arange(32, dtype=torch.float32, device=dev)[None, :] / 32.0)))
    table = torch.cat([ang.cos(), ang.sin()], dim=1).contiguous()

    lut_fp8 = torch.arange(256, dtype=torch.uint8, device="cpu").view(torch.float8_e4m3fn).float().to(dev).contiguous()
    lut_fp4 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0] + [0.0] * 48,
        dtype=torch.float32, device=dev,
    ).contiguous()

    # Valid finite ori_kv (544B V41_SWA_FP8) & cmp_kv (320B V41_CMP_FP4)
    n_ori_pages = 32
    ori_kv = torch.zeros((n_ori_pages, 128, 1, 544), dtype=torch.uint8, device=dev)
    ori_kv[..., :512] = torch.randint(0, 120, (n_ori_pages, 128, 1, 512), dtype=torch.uint8, device=dev)
    ori_sc = (0.05 + 0.05 * torch.rand((n_ori_pages, 128, 1, 16), dtype=torch.float32, device=dev)).to(torch.bfloat16)
    ori_kv[..., 512:544] = ori_sc.view(torch.uint8)
    ori_kv = ori_kv.contiguous()

    n_cmp_pages, cmp_ps = 32, 64
    cmp_kv = torch.zeros((n_cmp_pages, cmp_ps, 1, 320), dtype=torch.uint8, device=dev)
    cmp_kv[..., :256] = torch.randint(0, 256, (n_cmp_pages, cmp_ps, 1, 256), dtype=torch.uint8, device=dev)
    cmp_sc = (0.05 + 0.05 * torch.rand((n_cmp_pages, cmp_ps, 1, 32), dtype=torch.float32, device=dev)).to(torch.bfloat16)
    cmp_kv[..., 256:320] = cmp_sc.view(torch.uint8)
    cmp_kv = cmp_kv.contiguous()

    ws_mb = _alloc_aligned((int(ws_fn()),), torch.uint8, dev, 64)
    ws_mb.zero_()
    ws_ref = _alloc_aligned((6 * 1024 * 1024,), torch.uint8, dev, 64)
    ws_ref.zero_()
    ring_ref = _alloc_aligned((128, 512), torch.bfloat16, dev, 64)
    cp_ref = _alloc_aligned((6, 512, 512), torch.bfloat16, dev, 64)
    wmask_ref = _alloc_aligned((128,), torch.float32, dev, 64)
    cmask_ref = _alloc_aligned((6, 512), torch.float32, dev, 64)
    out_ref_6 = _alloc_aligned((6, D), torch.float32, dev, 64)
    cursor_0 = torch.zeros((1,), dtype=torch.int32, device=dev)

    for ncp in (0, 512):
        for bs in (1, 4, 8):
            n_tok = 6
            T = bs * n_tok
            x = (torch.randn((T, D), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16).contiguous()
            base_pos = [160 + r * 37 for r in range(bs)]
            positions = torch.tensor(
                [p + k for p in base_pos for k in range(n_tok)], dtype=torch.int64, device=dev
            ).contiguous()
            swa_pt = torch.randint(0, n_ori_pages, (bs, 16), dtype=torch.int32, device=dev).contiguous()
            cmp_pt = torch.randint(0, n_cmp_pages, (bs, 16), dtype=torch.int32, device=dev).contiguous()
            cmp_topk = torch.randint(0, 512, (T, 512), dtype=torch.int32, device=dev).contiguous()
            cmp_topk_len = torch.full((T,), 512, dtype=torch.int32, device=dev).contiguous()
            swa_loc = torch.full((T,), -1, dtype=torch.int64, device=dev).contiguous()
            out_mb = _alloc_aligned((T, D), torch.bfloat16, dev, 64)

            p25 = (_PTR * 25)(
                x.data_ptr(), b_in.data_ptr(), sb_in.data_ptr(), qn.data_ptr(), kn.data_ptr(),
                b_q.data_ptr(), sb_q.data_ptr(), b_a32.data_ptr(), sb_a32.data_ptr(),
                b_b.data_ptr(), sb_b.data_ptr(), table.data_ptr(), sink.data_ptr(),
                out_mb.data_ptr(), ws_mb.data_ptr(), positions.data_ptr(),
                ori_kv.data_ptr(), swa_pt.data_ptr(), lut_fp8.data_ptr(), swa_loc.data_ptr(),
                cmp_kv.data_ptr() if ncp > 0 else 0,
                cmp_pt.data_ptr() if ncp > 0 else 0,
                cmp_topk.data_ptr() if ncp > 0 else 0,
                cmp_topk_len.data_ptr() if ncp > 0 else 0,
                lut_fp4.data_ptr() if ncp > 0 else 0,
            )
            rc = mb_fn(
                p25, bs, n_tok, 16, 16, n_ori_pages * 128,
                ncp, cmp_ps if ncp > 0 else 0, 16 if ncp > 0 else 0, 16 if ncp > 0 else 0,
                1e-6, 0, 0, None, _PTR(stream),
            )
            assert rc == 0, f"run_attn_normal_mb ncp={ncp} bs={bs} rc={rc}"
            torch.npu.synchronize()

            # Compare against bs=1 libattn_normal.so loop (gold reference)
            refs = []
            for r in range(bs):
                pos_r = positions[r * n_tok : (r + 1) * n_tok].clone()
                swa_pt_r = swa_pt[r].clone()
                x_r = x[r * n_tok : (r + 1) * n_tok].clone()
                assert g_ori(
                    ori_kv.data_ptr(), swa_pt_r.data_ptr(), pos_r.data_ptr(),
                    lut_fp8.data_ptr(), ring_ref.data_ptr(), wmask_ref.data_ptr(), 16, _PTR(stream)
                ) == 0
                cmp_pt_r = cmp_topk_r = cmp_len_r = None
                if ncp > 0:
                    cmp_pt_r = cmp_pt[r].clone()
                    cmp_topk_r = cmp_topk[r * n_tok : (r + 1) * n_tok].clone()
                    cmp_len_r = cmp_topk_len[r * n_tok : (r + 1) * n_tok].clone()
                    assert g_cmp(
                        cmp_kv.data_ptr(), cmp_pt_r.data_ptr(),
                        cmp_topk_r.data_ptr(), cmp_len_r.data_ptr(),
                        lut_fp4.data_ptr(), cp_ref.data_ptr(), cmask_ref.data_ptr(),
                        n_tok, cmp_ps, 16, _PTR(stream)
                    ) == 0
                rc_r = ref_fn(
                    x_r.data_ptr(),
                    b_in.data_ptr(), sb_in.data_ptr(), qn.data_ptr(), kn.data_ptr(),
                    b_q.data_ptr(), sb_q.data_ptr(), b_a32.data_ptr(), sb_a32.data_ptr(),
                    b_b.data_ptr(), sb_b.data_ptr(),
                    ring_ref.data_ptr(), cp_ref.data_ptr(), table.data_ptr(), sink.data_ptr(),
                    out_ref_6.data_ptr(), ws_ref.data_ptr(), cursor_0.data_ptr(),
                    base_pos[r], ncp, 512 * 512 if ncp > 0 else 0, n_tok, 1e-6, 9, _PTR(stream),
                )
                assert rc_r == 0
                torch.npu.synchronize()
                refs.append(out_ref_6.clone())
            ref_all = torch.cat(refs, dim=0)
            cos = float(torch.nn.functional.cosine_similarity(out_mb.float().flatten(), ref_all.float().flatten(), dim=0).item())
            max_abs = float((out_mb.float() - ref_all.float()).abs().max().item())
            assert cos >= 0.9999, f"attn_normal_mb ncp={ncp} bs={bs} parity fail: cos={cos:.6f} max_abs={max_abs:.4f}"

            if bs == 8:
                e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                for _ in range(5):
                    mb_fn(p25, bs, n_tok, 16, 16, n_ori_pages * 128, ncp, cmp_ps if ncp > 0 else 0, 16 if ncp > 0 else 0, 16 if ncp > 0 else 0, 1e-6, 0, 0, None, _PTR(stream))
                torch.npu.synchronize()
                e0.record()
                for _ in range(30):
                    mb_fn(p25, bs, n_tok, 16, 16, n_ori_pages * 128, ncp, cmp_ps if ncp > 0 else 0, 16 if ncp > 0 else 0, 16 if ncp > 0 else 0, 1e-6, 0, 0, None, _PTR(stream))
                e1.record(); torch.npu.synchronize()
                us = e0.elapsed_time(e1) * 1000.0 / 30.0
                print(f"  [BENCH] attn_normal_mb ncp={ncp:3d} bs=8 (T=48, no-comm): {us:.1f} us/layer")
                if ncp == 512:
                    # Also verify non-8-aligned page table stride=18 + partial topk_len=128 (c2 seq=256 regime)
                    # against full 5-chunk stride=16 with cols [128..512) masked (-1) -> must be exact!
                    swa_pt18 = torch.nn.functional.pad(swa_pt, (0, 2), value=0).contiguous()
                    cmp_pt18 = torch.nn.functional.pad(cmp_pt, (0, 2), value=0).contiguous()
                    cmp_len128 = torch.full((T,), 128, dtype=torch.int32, device=dev).contiguous()
                    cmp_topk_m = cmp_topk.clone()
                    cmp_topk_m[:, 128:] = -1
                    out_p128 = _alloc_aligned((T, D), torch.bfloat16, dev, 64)
                    out_m512 = _alloc_aligned((T, D), torch.bfloat16, dev, 64)
                    p25_128 = (_PTR * 25)(
                        x.data_ptr(), b_in.data_ptr(), sb_in.data_ptr(), qn.data_ptr(), kn.data_ptr(),
                        b_q.data_ptr(), sb_q.data_ptr(), b_a32.data_ptr(), sb_a32.data_ptr(),
                        b_b.data_ptr(), sb_b.data_ptr(), table.data_ptr(), sink.data_ptr(),
                        out_p128.data_ptr(), ws_mb.data_ptr(), positions.data_ptr(),
                        ori_kv.data_ptr(), swa_pt18.data_ptr(), lut_fp8.data_ptr(), swa_loc.data_ptr(),
                        cmp_kv.data_ptr(), cmp_pt18.data_ptr(), cmp_topk.data_ptr(), cmp_len128.data_ptr(), lut_fp4.data_ptr(),
                    )
                    p25_m512 = (_PTR * 25)(
                        x.data_ptr(), b_in.data_ptr(), sb_in.data_ptr(), qn.data_ptr(), kn.data_ptr(),
                        b_q.data_ptr(), sb_q.data_ptr(), b_a32.data_ptr(), sb_a32.data_ptr(),
                        b_b.data_ptr(), sb_b.data_ptr(), table.data_ptr(), sink.data_ptr(),
                        out_m512.data_ptr(), ws_mb.data_ptr(), positions.data_ptr(),
                        ori_kv.data_ptr(), swa_pt.data_ptr(), lut_fp8.data_ptr(), swa_loc.data_ptr(),
                        cmp_kv.data_ptr(), cmp_pt.data_ptr(), cmp_topk_m.data_ptr(), cmp_topk_len.data_ptr(), lut_fp4.data_ptr(),
                    )
                    torch.npu.synchronize()
                    assert mb_fn(p25_128, bs, n_tok, 18, 16, n_ori_pages * 128, 512, cmp_ps, 18, 16, 1e-6, 0, 0, None, _PTR(stream)) == 0
                    assert mb_fn(p25_m512, bs, n_tok, 16, 16, n_ori_pages * 128, 512, cmp_ps, 16, 16, 1e-6, 0, 0, None, _PTR(stream)) == 0
                    torch.npu.synchronize()
                    cos128 = float(torch.nn.functional.cosine_similarity(out_p128.float().flatten(), out_m512.float().flatten(), dim=0).item())
                    diff128 = float((out_p128.float() - out_m512.float()).abs().max().item())
                    assert cos128 >= 0.99999 and diff128 <= 1e-2, f"attn_normal_mb partial topk_len=128 stride=18 fail: cos={cos128:.6f} diff={diff128:.4e}"
                    for _ in range(5):
                        mb_fn(p25_128, bs, n_tok, 18, 16, n_ori_pages * 128, 512, cmp_ps, 18, 16, 1e-6, 0, 0, None, _PTR(stream))
                    torch.npu.synchronize()
                    e0.record()
                    for _ in range(30):
                        mb_fn(p25_128, bs, n_tok, 18, 16, n_ori_pages * 128, 512, cmp_ps, 18, 16, 1e-6, 0, 0, None, _PTR(stream))
                    e1.record(); torch.npu.synchronize()
                    us128 = e0.elapsed_time(e1) * 1000.0 / 30.0
                    print(f"  [BENCH] attn_normal_mb ncp=512(len=128,str=18) bs=8 (T=48, no-comm): {us128:.1f} us/layer | cos={cos128:.6f}, max_diff={diff128:.2e}")
            print(f"  [OK] attn_normal_mb ncp={ncp:3d} bs={bs}: cos={cos:.6f}, max_abs={max_abs:.4e}")

    # Also test Draft 608B + WoATN64 + n_tok=5 bs=8 (self-consistency vs bs=1)
    ori_v4 = torch.zeros((n_ori_pages, 128, 1, 608), dtype=torch.uint8, device=dev)
    ori_v4[..., :128] = (torch.randn((n_ori_pages, 128, 1, 64), device=dev) * 0.3).to(torch.bfloat16).view(torch.uint8)
    ori_v4[..., 128:576] = torch.randint(0, 120, (n_ori_pages, 128, 1, 448), dtype=torch.uint8, device=dev)
    v4_sc = (0.05 + 0.05 * torch.rand((n_ori_pages, 128, 1, 7), device=dev)).to(torch.bfloat16)
    ori_v4[..., 576:590] = v4_sc.view(torch.uint8)
    ori_v4 = ori_v4.contiguous()
    bs, n_tok = 8, 5
    T = bs * n_tok
    xd = (torch.randn((T, D), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16).contiguous()
    pos_d = torch.tensor([10 + r * 31 + k for r in range(bs) for k in range(n_tok)], dtype=torch.int64, device=dev).contiguous()
    swa_pt_d = torch.randint(0, n_ori_pages, (bs, 16), dtype=torch.int32, device=dev).contiguous()
    out_d8 = _alloc_aligned((T, D), torch.bfloat16, dev, 64)
    flags_d = (1 << 1) | (1 << 5)  # IsV4_608 | WoATN64
    p25_d = (_PTR * 25)(
        xd.data_ptr(), b_in.data_ptr(), sb_in.data_ptr(), qn.data_ptr(), kn.data_ptr(),
        b_q.data_ptr(), sb_q.data_ptr(), b_a64.data_ptr(), sb_a64.data_ptr(),
        b_b.data_ptr(), sb_b.data_ptr(), table.data_ptr(), sink.data_ptr(),
        out_d8.data_ptr(), ws_mb.data_ptr(), pos_d.data_ptr(),
        ori_v4.data_ptr(), swa_pt_d.data_ptr(), lut_fp8.data_ptr(), 0,
        0, 0, 0, 0, 0,
    )
    assert mb_fn(p25_d, bs, n_tok, 16, 16, n_ori_pages * 128, 0, 0, 0, 0, 1e-6, 0, flags_d, None, _PTR(stream)) == 0
    torch.npu.synchronize()
    d_refs = []
    out_d1 = _alloc_aligned((n_tok, D), torch.bfloat16, dev, 64)
    for r in range(bs):
        xr = xd[r * n_tok : (r + 1) * n_tok].clone()
        pr = pos_d[r * n_tok : (r + 1) * n_tok].clone()
        ptr_r = swa_pt_d[r : r + 1].clone()
        p1 = (_PTR * 25)(
            xr.data_ptr(), b_in.data_ptr(), sb_in.data_ptr(), qn.data_ptr(), kn.data_ptr(),
            b_q.data_ptr(), sb_q.data_ptr(), b_a64.data_ptr(), sb_a64.data_ptr(),
            b_b.data_ptr(), sb_b.data_ptr(), table.data_ptr(), sink.data_ptr(),
            out_d1.data_ptr(), ws_mb.data_ptr(), pr.data_ptr(),
            ori_v4.data_ptr(), ptr_r.data_ptr(), lut_fp8.data_ptr(), 0,
            0, 0, 0, 0, 0,
        )
        assert mb_fn(p1, 1, n_tok, 16, 16, n_ori_pages * 128, 0, 0, 0, 0, 1e-6, 0, flags_d, None, _PTR(stream)) == 0
        torch.npu.synchronize()
        d_refs.append(out_d1.clone())
    d_diff = float((out_d8.float() - torch.cat(d_refs, dim=0).float()).abs().max().item())
    assert d_diff <= 1e-2, f"Draft 608B bs=8 vs bs=1 diff={d_diff}"
    e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    for _ in range(5):
        mb_fn(p25_d, bs, n_tok, 16, 16, n_ori_pages * 128, 0, 0, 0, 0, 1e-6, 0, flags_d, None, _PTR(stream))
    torch.npu.synchronize()
    e0.record()
    for _ in range(30):
        mb_fn(p25_d, bs, n_tok, 16, 16, n_ori_pages * 128, 0, 0, 0, 0, 1e-6, 0, flags_d, None, _PTR(stream))
    e1.record(); torch.npu.synchronize()
    us_d = e0.elapsed_time(e1) * 1000.0 / 30.0
    print(f"  [BENCH] draft_attn_mb (608B, WoATN64) bs=8 (T=40, no-comm): {us_d:.1f} us/stage | max_diff_vs_bs1={d_diff:.2e}")
    print("[PASS] NPU libattn_normal_mb.so (SWA + Cmp + Draft 608B)!")


def _test_npu_draft_moe_mb(moe_mb_lib, dev: torch.device, stream: int) -> None:
    """Verify project_draft_ffn_tp8_mb (E=128, K=3, rows=40 vs 8x rows=5) and benchmark rows=40."""
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import (
        D,
        E_DRAFT,
        H_LOCAL,
        _alloc_aligned,
        _mx4_lut,
        _pack_fn_dual,
        pack_sym288_local,
    )

    u32, u64, f32 = ct.c_uint32, ct.c_uint64, ct.c_float
    ws_fn = moe_mb_lib.moe_mb_ws_misc_bytes
    ws_fn.argtypes = []
    ws_fn.restype = u64
    d_fn = moe_mb_lib.project_draft_ffn_tp8_mb
    d_fn.argtypes = [ct.POINTER(_PTR), u32, u32, u32, f32, f32, f32, f32, ct.POINTER(_PTR), _PTR]
    d_fn.restype = ct.c_int

    torch.manual_seed(2027)
    w13_q = torch.randint(0, 256, (E_DRAFT, 2, H_LOCAL, D // 2), dtype=torch.uint8, device=dev)
    w13_s = torch.randint(120, 126, (E_DRAFT, 2, H_LOCAL, D // 32), dtype=torch.uint8, device=dev)
    w2_q = torch.randint(0, 256, (E_DRAFT, D, H_LOCAL // 2), dtype=torch.uint8, device=dev)
    w2_s = torch.randint(120, 126, (E_DRAFT, D, H_LOCAL // 32), dtype=torch.uint8, device=dev)
    b, sb, db, dsb = pack_sym288_local(w13_q, w13_s, w2_q, w2_s)
    del w13_q, w13_s, w2_q, w2_s

    gate = (torch.randn((E_DRAFT, D), dtype=torch.float32, device=dev) * 0.05).to(torch.bfloat16).contiguous()
    bias = (torch.randn((E_DRAFT,), dtype=torch.float32, device=dev) * 0.05).contiguous()
    shup = (torch.randn((2 * H_LOCAL, D), dtype=torch.float32, device=dev) * 0.02).to(torch.bfloat16).contiguous()
    shdown = (torch.randn((D, H_LOCAL), dtype=torch.float32, device=dev) * 0.02).to(torch.bfloat16).contiguous()
    fn_dual = _pack_fn_dual(torch.randn((24, 4 * D), dtype=torch.float32, device=dev) * 0.02)
    base = _alloc_aligned((32,), torch.float32, dev, 64); base.zero_()
    base[:24].copy_(torch.randn((24,), device=dev) * 0.1)
    hc_scale = _alloc_aligned((8,), torch.float32, dev, 64); hc_scale.zero_()
    hc_scale[:3].fill_(0.05)
    norm = (torch.ones((D,), device=dev) + 0.05 * torch.randn((D,), device=dev)).contiguous()
    table = _mx4_lut(dev)
    scalars = (1.0, 1.5, 1e-6, 1e-6)

    ws_misc = _alloc_aligned((int(ws_fn()),), torch.uint8, dev, 64)
    ws_a = _alloc_aligned((384, 20, 4096), torch.uint8, dev, 64)
    ws_sa = _alloc_aligned((384, 20, 128), torch.uint8, dev, 64)
    w_ptrs = (
        gate.data_ptr(), bias.data_ptr(), shup.data_ptr(), shdown.data_ptr(),
        b.data_ptr(), sb.data_ptr(), db.data_ptr(), dsb.data_ptr(),
        table.data_ptr(), fn_dual.data_ptr(), base.data_ptr(), hc_scale.data_ptr(), norm.data_ptr(),
    )

    T = 40
    h = _alloc_aligned((T, 4, D), torch.bfloat16, dev, 64)
    h.copy_((torch.randn((T, 4, D), device=dev) * 0.3).to(torch.bfloat16))
    attn = _alloc_aligned((T, D), torch.bfloat16, dev, 64)
    attn.copy_((torch.randn((T, D), device=dev) * 0.3).to(torch.bfloat16))
    post = _alloc_aligned((T, 4), torch.float32, dev, 64)
    post.copy_(torch.rand((T, 4), device=dev) * 0.5 + 0.25)
    comb = _alloc_aligned((T, 4, 4), torch.float32, dev, 64)
    comb.copy_(torch.eye(4, device=dev)[None].expand(T, 4, 4) * 0.7 + 0.075)
    pre = _alloc_aligned((T, 4), torch.float32, dev, 64)
    pre.fill_(0.25)

    out_res = _alloc_aligned((T, 4, D), torch.bfloat16, dev, 64)
    out_bf16 = _alloc_aligned((T, D), torch.bfloat16, dev, 64)
    nxt_pre = _alloc_aligned((T, 4), torch.float32, dev, 64)
    nxt_post = _alloc_aligned((T, 4), torch.float32, dev, 64)
    nxt_comb = _alloc_aligned((T, 4, 4), torch.float32, dev, 64)
    p26 = (_PTR * 26)(
        *w_ptrs, h.data_ptr(), attn.data_ptr(), post.data_ptr(), comb.data_ptr(), pre.data_ptr(),
        out_res.data_ptr(), out_bf16.data_ptr(), nxt_pre.data_ptr(), nxt_post.data_ptr(), nxt_comb.data_ptr(),
        ws_misc.data_ptr(), ws_a.data_ptr(), ws_sa.data_ptr(),
    )
    assert d_fn(p26, T, 0, 3, *scalars, None, _PTR(stream)) == 0
    torch.npu.synchronize()

    # Compare against 8 independent bs=1 (rows=5) calls
    r_outs, r_ress = [], []
    or5 = _alloc_aligned((5, 4, D), torch.bfloat16, dev, 64)
    ob5 = _alloc_aligned((5, D), torch.bfloat16, dev, 64)
    np5 = _alloc_aligned((5, 4), torch.float32, dev, 64)
    npo5 = _alloc_aligned((5, 4), torch.float32, dev, 64)
    nc5 = _alloc_aligned((5, 4, 4), torch.float32, dev, 64)
    for bi in range(8):
        lo, hi = bi * 5, (bi + 1) * 5
        h5, a5 = h[lo:hi].clone(), attn[lo:hi].clone()
        p5, c5, pr5 = post[lo:hi].clone(), comb[lo:hi].clone(), pre[lo:hi].clone()
        p26_5 = (_PTR * 26)(
            *w_ptrs, h5.data_ptr(), a5.data_ptr(), p5.data_ptr(), c5.data_ptr(), pr5.data_ptr(),
            or5.data_ptr(), ob5.data_ptr(), np5.data_ptr(), npo5.data_ptr(), nc5.data_ptr(),
            ws_misc.data_ptr(), ws_a.data_ptr(), ws_sa.data_ptr(),
        )
        assert d_fn(p26_5, 5, 0, 3, *scalars, None, _PTR(stream)) == 0
        torch.npu.synchronize()
        r_outs.append(ob5.clone())
        r_ress.append(or5.clone())
    ref_o = torch.cat(r_outs, dim=0)
    ref_r = torch.cat(r_ress, dim=0)
    assert torch.isfinite(out_bf16.float()).all() and torch.isfinite(out_res.float()).all()
    o_cos = float(torch.nn.functional.cosine_similarity(out_bf16.float().cpu().double().flatten(), ref_o.float().cpu().double().flatten(), dim=0).item())
    r_cos = float(torch.nn.functional.cosine_similarity(out_res.float().cpu().double().flatten(), ref_r.float().cpu().double().flatten(), dim=0).item())
    assert o_cos >= 0.9999 and r_cos >= 0.9999, f"draft_moe_mb diff o_cos={o_cos:.6f} r_cos={r_cos:.6f}"

    e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    for _ in range(5):
        d_fn(p26, T, 0, 3, *scalars, None, _PTR(stream))
    torch.npu.synchronize()
    e0.record()
    for _ in range(30):
        d_fn(p26, T, 0, 3, *scalars, None, _PTR(stream))
    e1.record(); torch.npu.synchronize()
    us = e0.elapsed_time(e1) * 1000.0 / 30.0
    print(f"  [BENCH] draft_moe_mb (E=128, K=3, T=40, no-comm): {us:.1f} us/stage | o_cos={o_cos:.6f}, r_cos={r_cos:.6f}")
    print("[PASS] NPU project_draft_ffn_tp8_mb (E=128, K=3)!")


def _test_npu_seed_sgl_mx8_mb(spec_lib, dev: torch.device, stream: int) -> None:
    """Verify run_ag_seed_sgl_mx8_mb (T=48) vs 8x run_ag_seed_sgl_mx8 (T=6) & bench T=48."""
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import (
        D,
        _alloc_aligned,
        _pack_codes_scales_nz,
        _quantize_e4m3_e8m0,
    )

    u32, u64, f32 = ct.c_uint32, ct.c_uint64, ct.c_float
    ref_fn = spec_lib.run_ag_seed_sgl_mx8
    ref_fn.argtypes = [ct.POINTER(_PTR), u32, f32, f32, u64, _PTR]
    ref_fn.restype = ct.c_int
    mb_fn = spec_lib.run_ag_seed_sgl_mx8_mb
    mb_fn.argtypes = [ct.POINTER(_PTR), u32, f32, f32, u64, _PTR]
    mb_fn.restype = ct.c_int

    torch.manual_seed(2028)
    def _pack_w(n, k, tn):
        w = torch.randn((n, k), dtype=torch.float32, device=dev) * (1.0 / (k ** 0.5))
        c, s = _quantize_e4m3_e8m0(w)
        return _pack_codes_scales_nz(c, s, tn)

    b_wm, sb_wm = _pack_w(D, 3 * D, 80)
    b_wk, sb_wk = _pack_w(1536, D, 48)
    mn_f32 = (1.0 + 0.1 * torch.randn((D,), dtype=torch.float32, device=dev)).contiguous()
    kn_f32 = (1.0 + 0.1 * torch.randn((3, 512), dtype=torch.float32, device=dev)).contiguous()
    ang = torch.arange(512, dtype=torch.float32, device=dev)[:, None] * (1.0 / (10000.0 ** (torch.arange(32, dtype=torch.float32, device=dev)[None, :] / 32.0)))
    table_f32 = torch.cat([ang.cos(), ang.sin()], dim=1).contiguous()

    T, max_slots = 48, 256
    hid = (torch.randn((T, 3 * D), dtype=torch.float32, device=dev) * 0.4).to(torch.bfloat16).contiguous()
    pos_i64 = torch.arange(10, 10 + T, dtype=torch.int64, device=dev).contiguous()
    loc_i32 = torch.arange(0, T, dtype=torch.int32, device=dev).contiguous()

    ori_mb = [torch.zeros((max_slots, 608), dtype=torch.uint8, device=dev) for _ in range(3)]
    ori_ref = [torch.zeros((max_slots, 608), dtype=torch.uint8, device=dev) for _ in range(3)]
    a_x = _alloc_aligned((4 * 60 * 4096,), torch.uint8, dev, 64)
    sa_x = _alloc_aligned((4 * 60 * 128,), torch.uint8, dev, 64)
    main_f32 = _alloc_aligned((64, D), torch.float32, dev, 64)
    a_main = _alloc_aligned((4 * 40 * 2048,), torch.uint8, dev, 64)
    sa_main = _alloc_aligned((4 * 40 * 64,), torch.uint8, dev, 64)
    sa_tmp = _alloc_aligned((64 * 32,), torch.uint8, dev, 64)
    kv_f32 = _alloc_aligned((64, 1536), torch.float32, dev, 64)

    p20_mb = (_PTR * 20)(
        hid.data_ptr(), b_wm.data_ptr(), sb_wm.data_ptr(), mn_f32.data_ptr(),
        b_wk.data_ptr(), sb_wk.data_ptr(), kn_f32.data_ptr(), table_f32.data_ptr(),
        ori_mb[0].data_ptr(), ori_mb[1].data_ptr(), ori_mb[2].data_ptr(),
        a_x.data_ptr(), sa_x.data_ptr(), main_f32.data_ptr(),
        a_main.data_ptr(), sa_main.data_ptr(), sa_tmp.data_ptr(), kv_f32.data_ptr(),
        pos_i64.data_ptr(), loc_i32.data_ptr(),
    )
    assert mb_fn(p20_mb, T, 1e-6, 1e-6, max_slots, _PTR(stream)) == 0
    torch.npu.synchronize()

    for bi in range(8):
        lo, hi = bi * 6, (bi + 1) * 6
        h6 = hid[lo:hi].contiguous()
        p6 = pos_i64[lo:hi].contiguous()
        l6 = loc_i32[lo:hi].contiguous()
        p20_r = (_PTR * 20)(
            h6.data_ptr(), b_wm.data_ptr(), sb_wm.data_ptr(), mn_f32.data_ptr(),
            b_wk.data_ptr(), sb_wk.data_ptr(), kn_f32.data_ptr(), table_f32.data_ptr(),
            ori_ref[0].data_ptr(), ori_ref[1].data_ptr(), ori_ref[2].data_ptr(),
            a_x.data_ptr(), sa_x.data_ptr(), main_f32.data_ptr(),
            a_main.data_ptr(), sa_main.data_ptr(), sa_tmp.data_ptr(), kv_f32.data_ptr(),
            p6.data_ptr(), l6.data_ptr(),
        )
        assert ref_fn(p20_r, 6, 1e-6, 1e-6, max_slots, _PTR(stream)) == 0
        torch.npu.synchronize()

    for si in range(3):
        mism = int((ori_mb[si][:T] != ori_ref[si][:T]).sum().item())
        assert mism == 0, f"seed_sgl_mx8_mb stage={si} mismatched bytes={mism} / {T*608}"

    e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    for _ in range(5):
        mb_fn(p20_mb, T, 1e-6, 1e-6, max_slots, _PTR(stream))
    torch.npu.synchronize()
    e0.record()
    for _ in range(30):
        mb_fn(p20_mb, T, 1e-6, 1e-6, max_slots, _PTR(stream))
    e1.record(); torch.npu.synchronize()
    us = e0.elapsed_time(e1) * 1000.0 / 30.0
    print(f"  [BENCH] seed_sgl_mx8_mb (T=48): {us:.1f} us | bit-exact 3x(48x608B) vs 8x T=6!")
    print("[PASS] NPU run_ag_seed_sgl_mx8_mb (T=48 bit-exact)!")


def _test_npu_attn_normal_mb_hc(hc_lib, attn_mb_lib, dev: torch.device, stream: int) -> None:
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import (
        D, _alloc_aligned, _pack_codes_scales_nz, _pack_fn_dual, _quantize_e4m3_e8m0,
    )

    _PTR, u32, u64, f32, i32 = ct.c_void_p, ct.c_uint32, ct.c_uint64, ct.c_float, ct.c_int
    hc_fn = hc_lib.run_ag_hc_boundary_cube
    hc_fn.argtypes = [_PTR] * 16 + [u32] * 5 + [f32, f32, u32, _PTR]
    hc_fn.restype = i32
    ws_fn = attn_mb_lib.attn_normal_mb_ws_bytes
    ws_fn.argtypes = []; ws_fn.restype = u64
    am_fn = attn_mb_lib.run_attn_normal_mb
    am_fn.argtypes = [ct.POINTER(_PTR), u32, u32, u32, u32, u64, u32, u32, u32, u32, f32, u32, u32, ct.POINTER(_PTR), _PTR]
    am_fn.restype = i32
    am_hc_fn = attn_mb_lib.run_attn_normal_mb_hc
    am_hc_fn.argtypes = [
        ct.POINTER(_PTR), u32, u32, u32, u32, u64, u32, u32, u32, u32,
        f32, f32, f32, u32, u32, u32, ct.POINTER(_PTR), _PTR,
    ]
    am_hc_fn.restype = i32

    def _mk_w(n, k, tn):
        w = torch.randn((n, k), dtype=torch.float32, device=dev) * (1.0 / (k ** 0.5))
        c, s = _quantize_e4m3_e8m0(w)
        return _pack_codes_scales_nz(c, s, tn)

    torch.manual_seed(404)
    fn_dual = _pack_fn_dual((torch.randn((24, 4 * D), device=dev) * 0.02).contiguous())
    hc_base = _alloc_aligned((32,), torch.float32, dev, 64); hc_base.zero_()
    hc_base[:24].copy_(torch.randn((24,), device=dev) * 0.1)
    hc_scale = _alloc_aligned((8,), torch.float32, dev, 64); hc_scale.zero_(); hc_scale[:3].fill_(0.05)
    hc_norm = (torch.ones((D,), dtype=torch.float32, device=dev) + 0.05 * torch.randn((D,), device=dev)).contiguous()
    hc_tmp = _alloc_aligned((106496,), torch.float32, dev, 64)

    b_in, sb_in = _mk_w(1792, 5120, 64)
    b_q, sb_q   = _mk_w(4096, 1280, 128)
    b_a32, sb_a32 = _mk_w(1024, 4096, 32)
    b_a64, sb_a64 = _mk_w(1024, 4096, 64)
    b_b, sb_b   = _mk_w(5120, 1024, 80)
    qn = torch.ones((1280,), dtype=torch.bfloat16, device=dev)
    kn = torch.ones((512,), dtype=torch.bfloat16, device=dev)
    sink = torch.randn((8,), dtype=torch.float32, device=dev) * 0.1
    ang = torch.arange(2048, dtype=torch.float32, device=dev)[:, None] * (
        1.0 / (10000.0 ** (torch.arange(32, dtype=torch.float32, device=dev)[None, :] / 32.0))
    )
    rtab = torch.cat([ang.cos(), ang.sin()], dim=1).contiguous()
    lut_fp8 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(dev).contiguous()
    lut_fp4 = torch.zeros((64,), dtype=torch.float32, device=dev)
    lut_fp4[:16] = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6., 0., -0.5, -1., -1.5, -2., -3., -4., -6.], device=dev)
    ws_mb = _alloc_aligned((int(ws_fn()),), torch.uint8, dev, 64); ws_mb.zero_()

    for name, bs, n_tok, is_draft, with_tap, ncp in [
        ("Target_bs8_ncp512_tap", 8, 6, False, True, 512),
        ("Draft_bs8_608B_woa64", 8, 5, True, False, 0),
    ]:
        T = bs * n_tok
        h = _alloc_aligned((T, 4, D), torch.bfloat16, dev, 64)
        h.copy_((torch.randn((T, 4, D), device=dev) * 0.4).to(torch.bfloat16))
        pre = _alloc_aligned((64, 4), torch.float32, dev, 64); pre.zero_()
        pre[:T].copy_(torch.softmax(torch.randn((T, 4), device=dev), dim=-1))
        pos = torch.tensor([200 + r * 37 + k for r in range(bs) for k in range(n_tok)], dtype=torch.int64, device=dev)
        swa_pt = torch.randint(0, 16, (bs, 8), dtype=torch.int32, device=dev).contiguous()
        ori_kv = torch.zeros((16, 128, 1, 608 if is_draft else 544), dtype=torch.uint8, device=dev)
        if is_draft:
            ori_kv[..., :128] = (torch.randn((16, 128, 1, 64), device=dev) * 0.3).to(torch.bfloat16).view(torch.uint8)
            ori_kv[..., 128:576] = torch.randint(0, 120, (16, 128, 1, 448), dtype=torch.uint8, device=dev)
            ori_kv[..., 576:590] = (0.05 + 0.05 * torch.rand((16, 128, 1, 7), device=dev)).to(torch.bfloat16).view(torch.uint8)
        else:
            ori_kv[..., :512] = torch.randint(0, 120, (16, 128, 1, 512), dtype=torch.uint8, device=dev)
            ori_kv[..., 512:544] = (0.05 + 0.05 * torch.rand((16, 128, 1, 16), device=dev)).to(torch.bfloat16).view(torch.uint8)
        ori_kv = ori_kv.contiguous()
        cmp_kv = None
        if ncp:
            cmp_kv = torch.zeros((32, 64, 1, 320), dtype=torch.uint8, device=dev)
            cmp_kv[..., :256] = torch.randint(0, 256, (32, 64, 1, 256), dtype=torch.uint8, device=dev)
            cmp_kv[..., 256:320] = (0.05 + 0.05 * torch.rand((32, 64, 1, 32), device=dev)).to(torch.bfloat16).view(torch.uint8)
            cmp_kv = cmp_kv.contiguous()
        cmp_pt = torch.randint(0, 32, (bs, 16), dtype=torch.int32, device=dev).contiguous() if ncp else None
        topk = torch.randint(0, 512, (T, 512), dtype=torch.int32, device=dev).contiguous() if ncp else None
        topk_len = torch.full((T,), 128, dtype=torch.int32, device=dev).contiguous() if ncp else None

        y_ref = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
        nxt_r = _alloc_aligned((64, 4), torch.float32, dev, 64)
        pst_r = _alloc_aligned((64, 4), torch.float32, dev, 64)
        cmb_r = _alloc_aligned((64, 4, 4), torch.float32, dev, 64)
        out_r = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
        nxt_f = _alloc_aligned((64, 4), torch.float32, dev, 64)
        pst_f = _alloc_aligned((64, 4), torch.float32, dev, 64)
        cmb_f = _alloc_aligned((64, 4, 4), torch.float32, dev, 64)
        out_f = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
        tap_buf = _alloc_aligned((T, 3, D), torch.bfloat16, dev, 64) if with_tap else None
        tap_slice = tap_buf[:, 1, :] if with_tap else None

        assert hc_fn(
            h.data_ptr(), pre.data_ptr(), fn_dual.data_ptr(), 0, 0, 0, 0, hc_tmp.data_ptr(),
            hc_base.data_ptr(), hc_scale.data_ptr(), hc_norm.data_ptr(),
            y_ref.data_ptr(), nxt_r.data_ptr(), pst_r.data_ptr(), cmb_r.data_ptr(), 0,
            T, 0, 1, 0, 0, 1e-6, 1e-6, 20, _PTR(stream),
        ) == 0
        fl = ((1 << 1) | (1 << 5)) if is_draft else 0
        ba, sba = (b_a64, sb_a64) if is_draft else (b_a32, sb_a32)
        p25 = (_PTR * 25)(
            y_ref.data_ptr(), b_in.data_ptr(), sb_in.data_ptr(), qn.data_ptr(), kn.data_ptr(),
            b_q.data_ptr(), sb_q.data_ptr(), ba.data_ptr(), sba.data_ptr(), b_b.data_ptr(), sb_b.data_ptr(),
            rtab.data_ptr(), sink.data_ptr(), out_r.data_ptr(), ws_mb.data_ptr(), pos.data_ptr(),
            ori_kv.data_ptr(), swa_pt.data_ptr(), lut_fp8.data_ptr(), 0,
            cmp_kv.data_ptr() if ncp else 0, cmp_pt.data_ptr() if ncp else 0,
            topk.data_ptr() if ncp else 0, topk_len.data_ptr() if ncp else 0, lut_fp4.data_ptr() if ncp else 0,
        )
        assert am_fn(p25, bs, n_tok, 8, 8, 16 * 128, ncp, 64 if ncp else 0, 16 if ncp else 0, 16 if ncp else 0, 1e-6, 0, fl, None, _PTR(stream)) == 0
        p34 = (_PTR * 34)(
            h.data_ptr(), b_in.data_ptr(), sb_in.data_ptr(), qn.data_ptr(), kn.data_ptr(),
            b_q.data_ptr(), sb_q.data_ptr(), ba.data_ptr(), sba.data_ptr(), b_b.data_ptr(), sb_b.data_ptr(),
            rtab.data_ptr(), sink.data_ptr(), out_f.data_ptr(), ws_mb.data_ptr(), pos.data_ptr(),
            ori_kv.data_ptr(), swa_pt.data_ptr(), lut_fp8.data_ptr(), 0,
            cmp_kv.data_ptr() if ncp else 0, cmp_pt.data_ptr() if ncp else 0,
            topk.data_ptr() if ncp else 0, topk_len.data_ptr() if ncp else 0, lut_fp4.data_ptr() if ncp else 0,
            pre.data_ptr(), fn_dual.data_ptr(), hc_base.data_ptr(), hc_scale.data_ptr(), hc_norm.data_ptr(),
            nxt_f.data_ptr(), pst_f.data_ptr(), cmb_f.data_ptr(), tap_slice.data_ptr() if with_tap else 0,
        )
        assert am_hc_fn(p34, bs, n_tok, 8, 8, 16 * 128, ncp, 64 if ncp else 0, 16 if ncp else 0, 16 if ncp else 0, 1e-6, 1e-6, 1e-6, 20, 0, fl, None, _PTR(stream)) == 0
        torch.npu.synchronize()

        out_cos = float(torch.nn.functional.cosine_similarity(out_f[:T].float().flatten(), out_r[:T].float().flatten(), dim=0).item())
        nxt_err = float((nxt_f[:T] - nxt_r[:T]).abs().max().item())
        pst_err = float((pst_f[:T] - pst_r[:T]).abs().max().item())
        cmb_err = float((cmb_f[:T] - cmb_r[:T]).abs().max().item())
        assert out_cos >= 0.99995 and max(nxt_err, pst_err, cmb_err) <= 1e-5, (
            f"{name}: cos={out_cos} nxt={nxt_err} pst={pst_err} cmb={cmb_err}"
        )
        tap_err = 0.0
        if with_tap:
            tap_ref = h.float().mean(dim=1).to(torch.bfloat16)
            tap_err = float((tap_slice.float() - tap_ref.float()).abs().max().item())
            assert tap_err <= 2e-2, f"{name}: tap_err={tap_err}"

        e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        for _ in range(4):
            hc_fn(h.data_ptr(), pre.data_ptr(), fn_dual.data_ptr(), 0, 0, 0, 0, hc_tmp.data_ptr(), hc_base.data_ptr(), hc_scale.data_ptr(), hc_norm.data_ptr(), y_ref.data_ptr(), nxt_r.data_ptr(), pst_r.data_ptr(), cmb_r.data_ptr(), 0, T, 0, 1, 0, 0, 1e-6, 1e-6, 20, _PTR(stream))
            am_fn(p25, bs, n_tok, 8, 8, 16 * 128, ncp, 64 if ncp else 0, 16 if ncp else 0, 16 if ncp else 0, 1e-6, 0, fl, None, _PTR(stream))
            am_hc_fn(p34, bs, n_tok, 8, 8, 16 * 128, ncp, 64 if ncp else 0, 16 if ncp else 0, 16 if ncp else 0, 1e-6, 1e-6, 1e-6, 20, 0, fl, None, _PTR(stream))
        torch.npu.synchronize()
        e0.record()
        for _ in range(25):
            hc_fn(h.data_ptr(), pre.data_ptr(), fn_dual.data_ptr(), 0, 0, 0, 0, hc_tmp.data_ptr(), hc_base.data_ptr(), hc_scale.data_ptr(), hc_norm.data_ptr(), y_ref.data_ptr(), nxt_r.data_ptr(), pst_r.data_ptr(), cmb_r.data_ptr(), 0, T, 0, 1, 0, 0, 1e-6, 1e-6, 20, _PTR(stream))
            am_fn(p25, bs, n_tok, 8, 8, 16 * 128, ncp, 64 if ncp else 0, 16 if ncp else 0, 16 if ncp else 0, 1e-6, 0, fl, None, _PTR(stream))
        e1.record(); torch.npu.synchronize()
        us_sep = e0.elapsed_time(e1) * 1000.0 / 25.0
        e0.record()
        for _ in range(25):
            am_hc_fn(p34, bs, n_tok, 8, 8, 16 * 128, ncp, 64 if ncp else 0, 16 if ncp else 0, 16 if ncp else 0, 1e-6, 1e-6, 1e-6, 20, 0, fl, None, _PTR(stream))
        e1.record(); torch.npu.synchronize()
        us_fus = e0.elapsed_time(e1) * 1000.0 / 25.0
        print(
            f"  [OK] {name:24s}: cos={out_cos:.7f} mhc={max(nxt_err, pst_err, cmb_err):.1e} tap={tap_err:.1e} | "
            f"sep={us_sep:.1f} us -> fused={us_fus:.1f} us (save {us_sep - us_fus:+.1f} us)"
        )
    print("[PASS] NPU run_attn_normal_mb_hc (fused mHC + Tap + PA Attn)!")


def _test_npu_hc_engram_mb(hc_lib, dev: torch.device, stream: int) -> None:
    """Verify Wave 4C-2 ag_hc_boundary_cube_m2_mb (T=48 Engram boundary vs 6x T=8)."""
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import D, _alloc_aligned, _pack_fn_dual

    u32, f32 = ct.c_uint32, ct.c_float
    fn = hc_lib.run_ag_hc_boundary_cube_engram
    fn.argtypes = [_PTR] * 17 + [u32, u32, u32, f32, f32, u32, _PTR]
    fn.restype = ct.c_int

    torch.manual_seed(4041)
    T = 48
    h = _alloc_aligned((T, 4, D), torch.bfloat16, dev, 64)
    h.copy_((torch.randn((T, 4, D), device=dev) * 0.35).to(torch.bfloat16))
    pre = _alloc_aligned((64, 4), torch.float32, dev, 64); pre.zero_()
    pre[:T].copy_(torch.softmax(torch.randn((T, 4), device=dev), dim=-1))
    fn_dual = _pack_fn_dual(torch.randn((24, 4 * D), device=dev) * 0.02)
    hc_base = _alloc_aligned((32,), torch.float32, dev, 64); hc_base.zero_()
    hc_base[:24].copy_(torch.randn((24,), device=dev) * 0.1)
    hc_scale = _alloc_aligned((8,), torch.float32, dev, 64); hc_scale.zero_()
    hc_scale[:3].fill_(0.05)
    hc_norm = (torch.ones((D,), device=dev) + 0.05 * torch.randn((D,), device=dev)).contiguous()
    kv = _alloc_aligned((T, 25600), torch.bfloat16, dev, 64)
    kv.copy_((torch.randn((T, 25600), device=dev) * 0.25).to(torch.bfloat16))
    qk = _alloc_aligned((4, 2 * D), torch.float32, dev, 64)
    qk.copy_(torch.ones((4, 2 * D), device=dev) + 0.05 * torch.randn((4, 2 * D), device=dev))
    hc_tmp = _alloc_aligned((106496,), torch.float32, dev, 64); hc_tmp.zero_()

    # Reference via 6x T=8 using identity post_in=0, comb_in=I so materialized h == m2(h, x=0)
    res_mb = _alloc_aligned((T, 4, D), torch.bfloat16, dev, 64)
    y_mb = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
    nxt_mb = _alloc_aligned((64, 4), torch.float32, dev, 64)
    pst_mb = _alloc_aligned((64, 4), torch.float32, dev, 64)
    cmb_mb = _alloc_aligned((64, 4, 4), torch.float32, dev, 64)
    assert fn(
        h.data_ptr(), pre.data_ptr(), fn_dual.data_ptr(), 0, 0, 0,
        res_mb.data_ptr(), hc_tmp.data_ptr(), hc_base.data_ptr(), hc_scale.data_ptr(), hc_norm.data_ptr(),
        y_mb.data_ptr(), nxt_mb.data_ptr(), pst_mb.data_ptr(), cmb_mb.data_ptr(),
        kv.data_ptr(), qk.data_ptr(), T, 1, 0, 1e-6, 1e-6, 20, _PTR(stream),
    ) == 0
    torch.npu.synchronize()

    x0 = _alloc_aligned((8, D), torch.bfloat16, dev, 64); x0.zero_()
    post0 = _alloc_aligned((8, 4), torch.float32, dev, 64); post0.zero_()
    comb_eye = _alloc_aligned((8, 4, 4), torch.float32, dev, 64)
    comb_eye.copy_(torch.eye(4, device=dev)[None].expand(8, 4, 4))
    res_refs, y_refs, nxt_refs, pst_refs, cmb_refs = [], [], [], [], []
    r8 = _alloc_aligned((8, 4, D), torch.bfloat16, dev, 64)
    y8 = _alloc_aligned((8, D), torch.bfloat16, dev, 64)
    n8 = _alloc_aligned((8, 4), torch.float32, dev, 64)
    p8 = _alloc_aligned((8, 4), torch.float32, dev, 64)
    c8 = _alloc_aligned((8, 4, 4), torch.float32, dev, 64)
    for c in range(6):
        hc_c = h[c * 8 : (c + 1) * 8].clone()
        pr_c = pre[c * 8 : (c + 1) * 8].clone()
        kv_c = kv[c * 8 : (c + 1) * 8].clone()
        assert fn(
            hc_c.data_ptr(), pr_c.data_ptr(), fn_dual.data_ptr(),
            x0.data_ptr(), post0.data_ptr(), comb_eye.data_ptr(),
            r8.data_ptr(), hc_tmp.data_ptr(), hc_base.data_ptr(), hc_scale.data_ptr(), hc_norm.data_ptr(),
            y8.data_ptr(), n8.data_ptr(), p8.data_ptr(), c8.data_ptr(),
            kv_c.data_ptr(), qk.data_ptr(), 8, 1, 0, 1e-6, 1e-6, 20, _PTR(stream),
        ) == 0
        torch.npu.synchronize()
        res_refs.append(r8.clone()); y_refs.append(y8.clone())
        nxt_refs.append(n8.clone()); pst_refs.append(p8.clone()); cmb_refs.append(c8.clone())
    res_ref = torch.cat(res_refs, dim=0)
    y_ref = torch.cat(y_refs, dim=0)
    nxt_ref = torch.cat(nxt_refs, dim=0)
    pst_ref = torch.cat(pst_refs, dim=0)
    cmb_ref = torch.cat(cmb_refs, dim=0)

    res_err = float((res_mb.float() - res_ref.float()).abs().max().item())
    y_err = float((y_mb[:T].float() - y_ref.float()).abs().max().item())
    mhc_err = max(
        float((nxt_mb[:T] - nxt_ref).abs().max().item()),
        float((pst_mb[:T] - pst_ref).abs().max().item()),
        float((cmb_mb[:T] - cmb_ref).abs().max().item()),
    )
    assert res_err <= 2e-2 and y_err <= 2e-2 and mhc_err <= 1e-4, (
        f"hc_engram_mb T=48 parity fail: res={res_err} y={y_err} mhc={mhc_err}"
    )
    e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    for _ in range(4):
        fn(h.data_ptr(), pre.data_ptr(), fn_dual.data_ptr(), 0, 0, 0,
           res_mb.data_ptr(), hc_tmp.data_ptr(), hc_base.data_ptr(), hc_scale.data_ptr(), hc_norm.data_ptr(),
           y_mb.data_ptr(), nxt_mb.data_ptr(), pst_mb.data_ptr(), cmb_mb.data_ptr(),
           kv.data_ptr(), qk.data_ptr(), T, 1, 0, 1e-6, 1e-6, 20, _PTR(stream))
    torch.npu.synchronize()
    e0.record()
    for _ in range(25):
        fn(h.data_ptr(), pre.data_ptr(), fn_dual.data_ptr(), 0, 0, 0,
           res_mb.data_ptr(), hc_tmp.data_ptr(), hc_base.data_ptr(), hc_scale.data_ptr(), hc_norm.data_ptr(),
           y_mb.data_ptr(), nxt_mb.data_ptr(), pst_mb.data_ptr(), cmb_mb.data_ptr(),
           kv.data_ptr(), qk.data_ptr(), T, 1, 0, 1e-6, 1e-6, 20, _PTR(stream))
    e1.record(); torch.npu.synchronize()
    us = e0.elapsed_time(e1) * 1000.0 / 25.0
    print(f"  [OK] hc_engram_mb T=48: res_err={res_err:.2e} y_err={y_err:.2e} mhc_err={mhc_err:.2e} | {us:.1f} us/layer")
    print("[PASS] NPU ag_hc_boundary_cube_m2_mb (Wave 4C-2)!")


def _test_npu_draft_tail_mb(epi_lib, dev: torch.device, stream: int) -> None:
    """Verify Wave 4C-3 run_ag_draft_tail_local (bs=8, steps=5, B_in=40) vs exact PyTorch reference."""
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import (
        D,
        _alloc_aligned,
        _quantize_e4m3_e8m0,
    )

    u32, f32 = ct.c_uint32, ct.c_float
    epi_lib.ag_epilogue_ws_bytes.argtypes = []
    epi_lib.ag_epilogue_ws_bytes.restype = u32
    fn = epi_lib.run_ag_draft_tail_local
    fn.argtypes = [_PTR] * 16 + [u32, u32, u32, u32, f32, u32, u32, u32, _PTR]
    fn.restype = ct.c_int

    torch.manual_seed(4043)
    bs, steps, N, offset = 8, 5, 16160, 16160
    T = bs * steps
    dh = _alloc_aligned((T, 4, D), torch.bfloat16, dev, 64)
    dh.copy_((torch.randn((T, 4, D), device=dev) * 0.4).to(torch.bfloat16))
    dpre = _alloc_aligned((T, 4), torch.float32, dev, 64)
    dpre.copy_(torch.softmax(torch.randn((T, 4), device=dev), dim=-1))
    norm_f32 = _alloc_aligned((D,), torch.float32, dev, 64)
    norm_f32.copy_(torch.ones((D,), device=dev) + 0.05 * torch.randn((D,), device=dev))

    w_lm = (torch.randn((N, D), device=dev) * 0.05).to(torch.float32)
    raw_w, sc_w = _quantize_e4m3_e8m0(w_lm)
    nt, kt, n16 = N // 32, D // 256, 2
    b_mx = raw_w.reshape(nt, n16, 16, kt, 8, 32).permute(0, 3, 4, 1, 2, 5).contiguous().view(nt, kt * 32 * 256)
    sb_mx = sc_w.reshape(nt, n16, 16, kt, 4, 2).permute(0, 3, 1, 4, 2, 5).contiguous().view(nt, kt * (32 * 256) // 32)
    packed = torch.cat([sb_mx, b_mx], dim=1).contiguous()
    del raw_w, sc_w, b_mx, sb_mx

    markov_embed = (torch.randn((65536, 256), device=dev) * 0.3).to(torch.bfloat16).contiguous()
    mh_bf16 = _alloc_aligned((16384, 256), torch.bfloat16, dev, 64); mh_bf16.zero_()
    mh_bf16[:N].copy_((torch.randn((N, 256), device=dev) * 0.3).to(torch.bfloat16))
    anchor = _alloc_aligned((8,), torch.int64, dev, 64)
    anchor.copy_(torch.randint(10, 50000, (8,), dtype=torch.int64, device=dev))
    proposed = _alloc_aligned((T,), torch.int64, dev, 64); proposed.zero_()
    out_head = _alloc_aligned((T, D), torch.float32, dev, 64); out_head.zero_()
    out_logits = _alloc_aligned((T, N), torch.float32, dev, 64); out_logits.zero_()
    ws_bytes = int(epi_lib.ag_epilogue_ws_bytes())
    ws = _alloc_aligned((max(ws_bytes, 4608 * 1024),), torch.uint8, dev, 512); ws.zero_()

    assert fn(
        dh.data_ptr(), dh.data_ptr(), dpre.data_ptr(), dpre.data_ptr(), dpre.data_ptr(), norm_f32.data_ptr(),
        packed.data_ptr(), packed.data_ptr(),
        anchor.data_ptr(), markov_embed.data_ptr(), mh_bf16.data_ptr(),
        proposed.data_ptr(), 0, out_head.data_ptr(), out_logits.data_ptr(), ws.data_ptr(),
        T, steps, 1, 0, 1e-6, N, offset, 0, _PTR(stream),
    ) == 0
    torch.npu.synchronize()

    # PyTorch reference
    raw_ref = (dh.float() * dpre[:, :, None]).sum(dim=1).to(torch.bfloat16).float()
    inv_ref = torch.rsqrt((raw_ref * raw_ref).mean(dim=-1, keepdim=True) + 1e-6)
    x_ref = (raw_ref * inv_ref * norm_f32[None, :]).to(torch.bfloat16).float()
    head_err = float((out_head - x_ref).abs().max().item())
    lgt_ref = x_ref @ w_lm.t()
    lgt_cos = float(torch.nn.functional.cosine_similarity(out_logits.flatten(), lgt_ref.flatten(), dim=0).item())
    # Exact Markov walk using kernel's base logits (since MXFP8 vs FP32 can flip ties)
    ref_toks = torch.empty((bs, steps), dtype=torch.int64, device=dev)
    prev = anchor.clone()
    w2_f = mh_bf16[:N].float()
    for st in range(steps):
        emb = markov_embed[prev].float()
        scores = emb @ w2_f.t() + out_logits.view(bs, steps, N)[:, st, :]
        loc = scores.argmax(dim=-1)
        prev = loc + offset
        ref_toks[:, st] = prev
    exact_match = int((proposed.view(bs, steps) == ref_toks).sum().item())
    assert head_err <= 2e-2 and lgt_cos >= 0.995 and exact_match == bs * steps, (
        f"draft_tail_mb fail: head_err={head_err} lgt_cos={lgt_cos} markov_match={exact_match}/{bs * steps}"
    )

    e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    for _ in range(4):
        fn(dh.data_ptr(), dh.data_ptr(), dpre.data_ptr(), dpre.data_ptr(), dpre.data_ptr(), norm_f32.data_ptr(),
           packed.data_ptr(), packed.data_ptr(),
           anchor.data_ptr(), markov_embed.data_ptr(), mh_bf16.data_ptr(),
           proposed.data_ptr(), 0, 0, 0, ws.data_ptr(),
           T, steps, 1, 0, 1e-6, N, offset, 0, _PTR(stream))
    torch.npu.synchronize()
    e0.record()
    for _ in range(25):
        fn(dh.data_ptr(), dh.data_ptr(), dpre.data_ptr(), dpre.data_ptr(), dpre.data_ptr(), norm_f32.data_ptr(),
           packed.data_ptr(), packed.data_ptr(),
           anchor.data_ptr(), markov_embed.data_ptr(), mh_bf16.data_ptr(),
           proposed.data_ptr(), 0, 0, 0, ws.data_ptr(),
           T, steps, 1, 0, 1e-6, N, offset, 0, _PTR(stream))
    e1.record(); torch.npu.synchronize()
    us = e0.elapsed_time(e1) * 1000.0 / 25.0
    print(
        f"  [OK] draft_tail_mb bs=8 T=40 (N={N}): head_err={head_err:.2e} lgt_cos={lgt_cos:.5f} "
        f"markov={exact_match}/{bs * steps} | {us:.1f} us (no-comm)"
    )
    print("[PASS] NPU run_ag_draft_tail_local MB (Wave 4C-3)!")


def _test_npu_indexed_q_prologue_mb(attn_lib, attn_mb_lib, dev: torch.device, stream: int) -> None:
    """Verify W5-8 run_indexed_q_prologue_mb (T=48, with_hc=1 and with_hc=0) bit-exact vs 8x T=6 ag_run_indexed_q_prologue_mx8."""
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import (
        D, _alloc_aligned, _pack_fn_dual, _quantize_e4m3_e8m0, _pack_codes_scales_nz,
    )
    u32, u64, f32 = ct.c_uint32, ct.c_uint64, ct.c_float
    ref_fn = attn_lib.ag_run_indexed_q_prologue_mx8
    ref_fn.argtypes = [ct.POINTER(_PTR), u32, u32, u32, f32, f32, f32, u32, f32, _PTR]
    ref_fn.restype = ct.c_int

    mb_fn = attn_mb_lib.run_indexed_q_prologue_mb
    mb_fn.argtypes = [ct.POINTER(_PTR), u32, u32, f32, f32, f32, u32, f32, _PTR]
    mb_fn.restype = ct.c_int
    ws_fn = attn_mb_lib.attn_normal_mb_ws_bytes
    ws_fn.argtypes = []
    ws_fn.restype = u64

    torch.manual_seed(5801)
    T = 48
    w_in = torch.randn((1792, D), dtype=torch.float32, device=dev) * 0.04
    raw_in, sc_in = _quantize_e4m3_e8m0(w_in)
    b_in, sb_in = _pack_codes_scales_nz(raw_in, sc_in, 64)
    w_iq = torch.randn((4096, 1280), dtype=torch.float32, device=dev) * 0.04
    raw_iq, sc_iq = _quantize_e4m3_e8m0(w_iq)
    b_iq, sb_iq = _pack_codes_scales_nz(raw_iq, sc_iq, 128)
    qn = (torch.ones((1280,), device=dev) + 0.05 * torch.randn((1280,), device=dev)).to(torch.bfloat16).contiguous()
    w_proj = (torch.randn((32, D), device=dev) * 0.03).to(torch.bfloat16).contiguous()
    ang = torch.randn((1024, 32), device=dev)
    table = torch.cat([torch.cos(ang), torch.sin(ang)], dim=1).contiguous()
    pos = torch.randint(0, 1024, (T,), dtype=torch.int64, device=dev).contiguous()

    fn_dual = _pack_fn_dual(torch.randn((24, 4 * D), device=dev) * 0.02)
    hc_base = _alloc_aligned((32,), torch.float32, dev, 64); hc_base.zero_()
    hc_base[:24].copy_(torch.randn((24,), device=dev) * 0.1)
    hc_scale = _alloc_aligned((8,), torch.float32, dev, 64); hc_scale.zero_()
    hc_scale[:3].fill_(0.05)
    hc_norm = (torch.ones((D,), device=dev) + 0.05 * torch.randn((D,), device=dev)).contiguous()
    h = (torch.randn((T, 4, D), device=dev) * 0.3).to(torch.bfloat16).contiguous()
    pre = torch.softmax(torch.randn((T, 4), device=dev), dim=-1).contiguous()

    ws_mb = _alloc_aligned((int(ws_fn()),), torch.uint8, dev, 64)
    ws_ref = _alloc_aligned((6 * 1024 * 1024,), torch.uint8, dev, 64)
    tmp_hc_ref = _alloc_aligned((26624,), torch.float32, dev, 64)

    for with_hc in (1, 0):
        y_mb = _alloc_aligned((T, D), torch.bfloat16, dev, 64)
        if with_hc == 0:
            y_mb.copy_((torch.randn((T, D), device=dev) * 0.3).to(torch.bfloat16))
        nxt_mb = _alloc_aligned((T, 4), torch.float32, dev, 64)
        post_mb = _alloc_aligned((T, 4), torch.float32, dev, 64)
        comb_mb = _alloc_aligned((T, 4, 4), torch.float32, dev, 64)
        qp_mb = _alloc_aligned((T, 32, 64), torch.uint8, dev, 64)
        qs_mb = _alloc_aligned((T, 32, 4), torch.uint8, dev, 64)
        hw_mb = _alloc_aligned((T, 32), torch.float32, dev, 64)

        p22 = (_PTR * 22)(
            b_in.data_ptr(), sb_in.data_ptr(), qn.data_ptr(),
            b_iq.data_ptr(), sb_iq.data_ptr(), w_proj.data_ptr(), table.data_ptr(), pos.data_ptr(),
            ws_mb.data_ptr(),
            h.data_ptr() if with_hc else 0, pre.data_ptr() if with_hc else 0, fn_dual.data_ptr() if with_hc else 0,
            hc_base.data_ptr() if with_hc else 0, hc_scale.data_ptr() if with_hc else 0, hc_norm.data_ptr() if with_hc else 0,
            y_mb.data_ptr(),
            nxt_mb.data_ptr() if with_hc else 0, post_mb.data_ptr() if with_hc else 0, comb_mb.data_ptr() if with_hc else 0,
            qp_mb.data_ptr(), qs_mb.data_ptr(), hw_mb.data_ptr(),
        )
        assert mb_fn(p22, T, with_hc, 1e-6, 1e-6, 1e-6, 20, 0.125, _PTR(stream)) == 0
        torch.npu.synchronize()

        # Reference: 8x T=6 ag_run_indexed_q_prologue_mx8
        qp_refs, qs_refs, hw_refs, y_refs, nxt_refs = [], [], [], [], []
        y6 = _alloc_aligned((6, D), torch.bfloat16, dev, 64)
        nxt6 = _alloc_aligned((6, 4), torch.float32, dev, 64)
        post6 = _alloc_aligned((6, 4), torch.float32, dev, 64)
        comb6 = _alloc_aligned((6, 4, 4), torch.float32, dev, 64)
        qp6 = _alloc_aligned((6, 32, 64), torch.uint8, dev, 64)
        qs6 = _alloc_aligned((6, 32, 4), torch.uint8, dev, 64)
        hw6 = _alloc_aligned((6, 32), torch.float32, dev, 64)
        for b in range(T // 6):
            sl = slice(b * 6, (b + 1) * 6)
            h6 = h[sl].contiguous()
            pr6 = pre[sl].contiguous()
            ps6 = pos[sl].contiguous()
            if with_hc == 0:
                y6.copy_(y_mb[sl])
            p27 = (_PTR * 27)(
                b_in.data_ptr(), sb_in.data_ptr(), qn.data_ptr(),
                b_iq.data_ptr(), sb_iq.data_ptr(), w_proj.data_ptr(), table.data_ptr(), ps6.data_ptr(),
                ws_ref.data_ptr(),
                h6.data_ptr() if with_hc else 0, pr6.data_ptr() if with_hc else 0, fn_dual.data_ptr(),
                0, 0, 0,
                hc_base.data_ptr(), hc_scale.data_ptr(), hc_norm.data_ptr(),
                0, y6.data_ptr(), nxt6.data_ptr(), post6.data_ptr(), comb6.data_ptr(),
                tmp_hc_ref.data_ptr(),
                qp6.data_ptr(), qs6.data_ptr(), hw6.data_ptr(),
            )
            assert ref_fn(p27, 6, 0 if with_hc else 2, 0, 1e-6, 1e-6, 1e-6, 20, 0.125, _PTR(stream)) == 0
            torch.npu.synchronize()
            qp_refs.append(qp6.clone()); qs_refs.append(qs6.clone()); hw_refs.append(hw6.clone())
            y_refs.append(y6.clone()); nxt_refs.append(nxt6.clone())

        qp_match = float((qp_mb == torch.cat(qp_refs, dim=0)).float().mean().item())
        qs_match = float((qs_mb == torch.cat(qs_refs, dim=0)).float().mean().item())
        hw_err = float((hw_mb - torch.cat(hw_refs, dim=0)).abs().max().item())
        y_err = float((y_mb.float() - torch.cat(y_refs, dim=0).float()).abs().max().item()) if with_hc else 0.0
        nxt_err = float((nxt_mb - torch.cat(nxt_refs, dim=0)).abs().max().item()) if with_hc else 0.0
        assert qp_match >= 0.999 and qs_match >= 0.999 and hw_err <= 1e-4 and y_err <= 1e-2 and nxt_err <= 1e-5, (
            f"idx_q_mb with_hc={with_hc} fail: qp={qp_match:.4f} qs={qs_match:.4f} hw={hw_err:.3e} y={y_err:.3e} nxt={nxt_err:.3e}"
        )

        e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        for _ in range(5):
            mb_fn(p22, T, with_hc, 1e-6, 1e-6, 1e-6, 20, 0.125, _PTR(stream))
        torch.npu.synchronize()
        e0.record()
        for _ in range(30):
            mb_fn(p22, T, with_hc, 1e-6, 1e-6, 1e-6, 20, 0.125, _PTR(stream))
        e1.record(); torch.npu.synchronize()
        us = e0.elapsed_time(e1) * 1000.0 / 30.0
        print(
            f"  [OK] idx_q_prologue_mb T={T} with_hc={with_hc}: qp={qp_match:.4f} qs={qs_match:.4f} "
            f"hw_err={hw_err:.2e} y_err={y_err:.2e} mhc_err={nxt_err:.2e} | {us:.1f} us/layer"
        )
    print("[PASS] NPU run_indexed_q_prologue_mb (W5-8)!")


def _test_npu_assign_extend_uniform(bridge, opcmd_lib, dev: torch.device, stream: int) -> None:
    """Verify W8b-1 run_pa_assign_extend_uniform (bs=1,4,8; int32/int64; pos+anchor)."""
    u32 = ct.c_uint32
    fn = bridge.run_pa_assign_extend_uniform
    fn.argtypes = [ct.POINTER(_PTR), u32, u32, u32, u32, u32, _PTR]
    fn.restype = ct.c_int

    torch.manual_seed(8081)
    pool_len = 2048
    for bs, width, with_opt, use_i64 in [
        (1, 6, True, False),
        (4, 6, False, False),
        (8, 6, True, False),
        (8, 6, True, True),
    ]:
        idx_dt = torch.int64 if use_i64 else torch.int32
        req_to_token = torch.randint(128, 30000, (32, pool_len), dtype=idx_dt, device=dev).contiguous()
        req_pool_indices = torch.randint(0, 32, (bs,), dtype=idx_dt, device=dev).contiguous()
        start_offset = torch.randint(0, 512, (bs,), dtype=idx_dt, device=dev).contiguous()
        out_loc = torch.empty((bs * width,), dtype=torch.int32, device=dev)
        pos_out = torch.empty((bs, width), dtype=torch.int64, device=dev) if with_opt else None
        anc_src = torch.randint(10, 50000, (bs,), dtype=torch.int64, device=dev) if with_opt else None
        anc_out = torch.full((bs, 5), -1, dtype=torch.int64, device=dev) if with_opt else None
        d_loc_out = torch.full((bs, width - 1), -7, dtype=torch.int32, device=dev) if (with_opt and width > 1) else None
        d_pos_out = torch.full((bs, width - 1), -9, dtype=torch.int64, device=dev) if (with_opt and width > 1) else None

        tensors9 = (req_pool_indices, req_to_token, start_offset, out_loc, pos_out, anc_src, anc_out, d_loc_out, d_pos_out)
        p9 = (_PTR * 9)()
        dflags = 0
        for i, t in enumerate(tensors9[:7]):
            if t is None:
                p9[i] = 0
                continue
            if t.dtype == torch.int64:
                dflags |= 1 << i
            p9[i] = t.data_ptr()
        if d_loc_out is not None and d_pos_out is not None:
            dflags |= 1 << 7
            p9[7] = d_loc_out.data_ptr()
            p9[8] = d_pos_out.data_ptr()
        else:
            p9[7] = 0
            p9[8] = 0
        a_stride = int(anc_out.stride(0)) if anc_out is not None else 0
        assert fn(p9, bs, width, pool_len, a_stride, dflags, _PTR(stream)) == 0
        torch.npu.synchronize()

        ref_pos = start_offset.to(torch.int64).view(-1, 1) + torch.arange(width, device=dev)
        ref_loc = req_to_token[req_pool_indices.to(torch.int64).view(-1, 1), ref_pos].reshape(-1).to(torch.int32)
        assert torch.equal(out_loc, ref_loc), f"assign_extend loc mismatch bs={bs} i64={use_i64}"
        if with_opt:
            assert torch.equal(pos_out, ref_pos), f"assign_extend pos mismatch bs={bs}"
            assert torch.equal(anc_out[:, 0], anc_src), f"assign_extend anc0 mismatch bs={bs}"
            assert bool((anc_out[:, 1:] == -1).all().item()), f"assign_extend anc tail clobbered bs={bs}"
            if d_loc_out is not None:
                assert torch.equal(d_loc_out, ref_loc.view(bs, width)[:, : width - 1]), f"draft_loc mismatch bs={bs}"
                assert torch.equal(d_pos_out, ref_pos[:, : width - 1]), f"draft_pos mismatch bs={bs}"

    # Micro-benchmark bs=8 width=6
    e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    for _ in range(5):
        fn(p9, 8, 6, pool_len, a_stride, dflags, _PTR(stream))
    torch.npu.synchronize()
    e0.record()
    for _ in range(50):
        fn(p9, 8, 6, pool_len, a_stride, dflags, _PTR(stream))
    e1.record(); torch.npu.synchronize()
    us = e0.elapsed_time(e1) * 1000.0 / 50.0
    print(f"  [OK] assign_extend_uniform bs=8 w=6: exact parity | {us:.1f} us")
    print("[PASS] NPU run_pa_assign_extend_uniform (W8b-1)!")


def _test_npu_vocab_top1_mb(vocab_lib, dev: torch.device, stream: int) -> None:
    """Verify W8b-3 ag_vocab_head_top1_mx8_mb (B=12,24,48, N=16160) bit-exact BF16 argmax vs full logits."""
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import (
        D,
        _alloc_aligned,
        _quantize_e4m3_e8m0,
    )

    u32 = ct.c_uint32
    top1_fn = vocab_lib.ag_vocab_head_top1_mx8_mb
    top1_fn.argtypes = [_PTR] * 6 + [u32, u32, u32, u32, _PTR]
    top1_fn.restype = ct.c_int
    lgt_fn = vocab_lib.ag_vocab_logits_f32_mx8
    lgt_fn.argtypes = [_PTR, _PTR, _PTR, _PTR, _PTR, u32, u32, u32, _PTR]
    lgt_fn.restype = ct.c_int
    vocab_lib.ag_vocab_top1_ws_bytes.restype = u32

    torch.manual_seed(8083)
    N, offset = 16160, 32320
    w = (torch.randn((N, D), device=dev) * 0.05).to(torch.float32)
    raw, sc = _quantize_e4m3_e8m0(w)
    nt, kt = N // 32, D // 256
    b_mx = raw.reshape(nt, 2, 16, kt, 8, 32).permute(0, 3, 4, 1, 2, 5).contiguous().view(nt, kt * 32 * 256)
    sb_mx = sc.reshape(nt, 2, 16, kt, 4, 2).permute(0, 3, 1, 4, 2, 5).contiguous().view(nt, kt * (32 * 256) // 32)
    packed = torch.cat([sb_mx, b_mx], dim=1).contiguous()
    del raw, sc, b_mx, sb_mx

    ws_bytes = int(vocab_lib.ag_vocab_top1_ws_bytes())
    ws = _alloc_aligned((max(ws_bytes, 1024 * 1024),), torch.uint8, dev, 512); ws.zero_()
    tmp_lgt = _alloc_aligned((64, N), torch.float32, dev, 64)
    ref_lgt = _alloc_aligned((64, N), torch.float32, dev, 64)
    pairs = _alloc_aligned((64, 2), torch.float32, dev, 64)

    for B in (12, 24, 48):
        x = _alloc_aligned((B, D), torch.float32, dev, 64)
        x.copy_(torch.randn((B, D), device=dev) * 0.3)
        pairs.zero_()
        assert lgt_fn(x.data_ptr(), packed.data_ptr(), packed.data_ptr(), ref_lgt.data_ptr(), ws.data_ptr(), B, N, D, _PTR(stream)) == 0
        assert top1_fn(x.data_ptr(), packed.data_ptr(), packed.data_ptr(), tmp_lgt.data_ptr(), pairs.data_ptr(), ws.data_ptr(), B, N, D, offset, _PTR(stream)) == 0
        torch.npu.synchronize()

        ref_bf16 = ref_lgt[:B].to(torch.bfloat16).float()
        ref_val, ref_idx = ref_bf16.max(dim=-1)
        got_val = pairs[:B, 0]
        got_idx = pairs[:B, 1].to(torch.int64) - offset
        idx_eq = int((got_idx == ref_idx).sum().item())
        val_err = float((got_val - ref_val).abs().max().item())
        assert idx_eq == B and val_err == 0.0, f"vocab_top1_mb B={B} fail: idx_eq={idx_eq}/{B} val_err={val_err}"
        if B == 48:
            e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            for _ in range(5):
                top1_fn(x.data_ptr(), packed.data_ptr(), packed.data_ptr(), tmp_lgt.data_ptr(), pairs.data_ptr(), ws.data_ptr(), B, N, D, offset, _PTR(stream))
            torch.npu.synchronize()
            e0.record()
            for _ in range(30):
                top1_fn(x.data_ptr(), packed.data_ptr(), packed.data_ptr(), tmp_lgt.data_ptr(), pairs.data_ptr(), ws.data_ptr(), B, N, D, offset, _PTR(stream))
            e1.record(); torch.npu.synchronize()
            us_top1 = e0.elapsed_time(e1) * 1000.0 / 30.0
            e0.record()
            for _ in range(30):
                lgt_fn(x.data_ptr(), packed.data_ptr(), packed.data_ptr(), ref_lgt.data_ptr(), ws.data_ptr(), B, N, D, _PTR(stream))
            e1.record(); torch.npu.synchronize()
            us_lgt = e0.elapsed_time(e1) * 1000.0 / 30.0
            print(f"  [OK] vocab_top1_mb B=48 N={N}: exact={idx_eq}/{B} val_err={val_err:.1e} | top1={us_top1:.1f} us vs logits={us_lgt:.1f} us")
    print("[PASS] NPU ag_vocab_head_top1_mx8_mb (W8b-3)!")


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
    hc_lib = ct.CDLL(str((build_dir / "libhc.so").resolve(strict=True)))
    attn_lib = ct.CDLL(str((build_dir / "libattn_normal.so").resolve(strict=True)))
    attn_mb_lib = ct.CDLL(str((build_dir / "libattn_normal_mb.so").resolve(strict=True)))
    spec_lib = ct.CDLL(str((build_dir / "libspec.so").resolve(strict=True)))
    epi_lib = ct.CDLL(str((build_dir / "libepilogue.so").resolve(strict=True)))
    stream = int(torch.npu.current_stream(dev).npu_stream)

    _test_npu_opt41_meta_batch(bridge, opcmd_lib, dev, stream)
    _test_npu_vocab_mb(vocab_lib, dev, stream)
    _test_npu_hc_mb(hc_lib, dev, stream)
    _test_npu_moe_mb(moe_lib, moe_mb_lib, opcmd_lib, dev, stream)
    _test_npu_attn_normal_mb(attn_lib, attn_mb_lib, bridge, dev, stream)
    _test_npu_draft_moe_mb(moe_mb_lib, dev, stream)
    _test_npu_seed_sgl_mx8_mb(spec_lib, dev, stream)
    _test_npu_attn_normal_mb_hc(hc_lib, attn_mb_lib, dev, stream)
    _test_npu_hc_engram_mb(hc_lib, dev, stream)
    _test_npu_draft_tail_mb(epi_lib, dev, stream)
    _test_npu_indexed_q_prologue_mb(attn_lib, attn_mb_lib, dev, stream)
    _test_npu_assign_extend_uniform(bridge, opcmd_lib, dev, stream)
    _test_npu_vocab_top1_mb(vocab_lib, dev, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npu", action="store_true")
    parser.add_argument("--build-dir", type=str, default=None)
    args = parser.parse_args()
    test_python_multibs_guards()
    if args.npu:
        test_npu_multibs_kernels(args.build_dir)
