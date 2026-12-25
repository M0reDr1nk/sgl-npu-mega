#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for single-batch DeepSeek-V4.1-Flash TPOT41 guards & kernels.

Runs pure-Python guard tests everywhere (CPU), and when `--npu` is passed (or on
an Ascend 950DT host with `torch_npu` + compiled TPOT41 `.so`s) also tests the
live AscendC boundary fixes (win_mask invalid pages, opt41 meta tail-zeroing /
negative sentinels / overflow clamps, vocab exact-byte store, opcmd null guards).
"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import sys
import types
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _Mode:
    def __init__(self, target_verify: bool = True, idle: bool = False):
        self._tv = target_verify
        self._idle = idle

    def is_target_verify(self) -> bool:
        return self._tv

    def is_idle(self) -> bool:
        return self._idle


def test_python_guards() -> None:
    from sgl_npu_mega.models.dsv41_flash.graph_strategy import (
        _tpot41_greedy_verify_allowed,
    )
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import (
        Tpot41DraftRuntime,
        Tpot41TargetRuntime,
        _call_opt41_replay_meta,
    )

    # 1. Fail-closed greedy verify guard
    mk_fb = lambda **kw: types.SimpleNamespace(
        forward_mode=_Mode(kw.get("tv", True), kw.get("idle", False)),
        batch_size=kw.get("bs", 1),
        return_logprob=kw.get("logprob", False),
        sampling_info=kw.get("si", None),
    )
    mk_si = lambda all_greedy=True, edits_logits=False: types.SimpleNamespace(
        facts=types.SimpleNamespace(all_greedy=all_greedy, edits_logits=edits_logits)
    )
    ep_armed = types.SimpleNamespace(_static_step_state=(1, True))
    ep_disarmed = types.SimpleNamespace(_static_step_state=(1, False))

    assert not _tpot41_greedy_verify_allowed(mk_fb(si=None)), "must fail closed on sampling_info=None"
    assert not _tpot41_greedy_verify_allowed(mk_fb(si=types.SimpleNamespace(facts=None))), "must fail closed on facts=None"
    assert not _tpot41_greedy_verify_allowed(mk_fb(si=mk_si(all_greedy=False))), "non-greedy must fall back"
    assert not _tpot41_greedy_verify_allowed(mk_fb(si=mk_si(all_greedy=True, edits_logits=True))), "edits_logits must fall back"
    assert not _tpot41_greedy_verify_allowed(mk_fb(si=mk_si(all_greedy=True), logprob=True)), "return_logprob must fall back"
    assert not _tpot41_greedy_verify_allowed(mk_fb(si=mk_si(all_greedy=True)), ep_disarmed), "disarmed epilogue must fall back"
    assert _tpot41_greedy_verify_allowed(mk_fb(si=mk_si(all_greedy=True)), ep_armed), "clean bs=1 greedy must pass"
    assert _tpot41_greedy_verify_allowed(mk_fb(si=mk_si(all_greedy=False), bs=2)), "bs>1 should not be blocked by bs=1 greedy guard"
    assert _tpot41_greedy_verify_allowed(mk_fb(tv=False, si=None)), "non-target-verify should pass through"

    # 2. _call_opt41_replay_meta unified 14-ptr + packed clear_to_pages + validation
    seen = {}

    def _fake_opcmd_fn(fn_ptr, parr, req_stride, ps, pages_packed, map_len, n_loc, fl, ll, su, mv, cnts, dflags):
        seen["ptrs"] = [parr[i] for i in range(14)]
        seen["pages_packed"] = pages_packed
        seen["dflags"] = dflags
        return 0

    fake_opcmd = types.SimpleNamespace(
        enabled=True,
        has_opt41_meta=True,
        lib=types.SimpleNamespace(opcmd_pa_opt41_replay_meta=_fake_opcmd_fn),
    )
    req_to_tok = torch.zeros((2, 256), dtype=torch.int32)
    req_idx = torch.zeros((1,), dtype=torch.int32)
    f2s = torch.arange(256, dtype=torch.int32)
    seq_dev = torch.tensor([12], dtype=torch.int32)
    bt = torch.zeros((1, 8), dtype=torch.int32)

    ok = _call_opt41_replay_meta(
        fake_opcmd, object(), 123, "cpu",
        req_to_token=req_to_tok, req_pool_indices=req_idx, full_to_swa_mapping=f2s,
        out_cache_loc=None, block_tables=bt, block_tables_swa=None, swa_page_table=None,
        cycle_tbl=None, actual_seq_lengths_kv=None, start_pos=None, seqused=None,
        live_mask_buf=None, swa_loc_out=None,
        page_size=128, max_seq_pages=2, clear_to_pages=8, seq_lens_dev=seq_dev,
    )
    assert ok and seen["pages_packed"] == (2 | (8 << 16))
    assert seen["ptrs"][13] == seq_dev.data_ptr()

    ok_host = _call_opt41_replay_meta(
        fake_opcmd, object(), 123, "cpu",
        req_to_token=req_to_tok, req_pool_indices=req_idx, full_to_swa_mapping=f2s,
        out_cache_loc=None, block_tables=bt, block_tables_swa=None, swa_page_table=None,
        cycle_tbl=None, actual_seq_lengths_kv=None, start_pos=None, seqused=None,
        live_mask_buf=None, swa_loc_out=None,
        page_size=128, max_seq_pages=2, clear_to_pages=8, seq_lens_dev=None,
    )
    assert ok_host and (seen["ptrs"][13] in (0, None))
    assert not _call_opt41_replay_meta(
        fake_opcmd, object(), 123, "cpu",
        req_to_token=req_to_tok, req_pool_indices=req_idx, full_to_swa_mapping=f2s,
        out_cache_loc=None, block_tables=bt, block_tables_swa=None, swa_page_table=None,
        cycle_tbl=None, actual_seq_lengths_kv=None, start_pos=None, seqused=None,
        live_mask_buf=None, swa_loc_out=None,
        page_size=128, max_seq_pages=0x10000, clear_to_pages=8,
    )

    # 3. Target FastMeta hooks: ragged_verify_layout fallback, _tpot41_src_cache reset, tail-zeroing, k_store T!=6 guard
    calls = {"init_orig": 0, "apply_orig": 0, "k_orig": 0, "draft_orig": 0}
    fm = types.SimpleNamespace(
        dsv41_verify_metadata_in_graph=True,
        _tpot41_src_cache={"stale": True},
        block_tables=torch.full((1, 8), 99, dtype=torch.int32),
        block_tables_swa=torch.full((1, 8), 99, dtype=torch.int32),
        swa_page_table=torch.full((1, 8), 99, dtype=torch.int32),
        swa_loc=torch.zeros((6,), dtype=torch.int32),
        actual_seq_lengths_kv=torch.zeros((1,), dtype=torch.int32),
        start_pos=torch.zeros((1,), dtype=torch.int32),
        seqused=torch.zeros((1,), dtype=torch.int32),
        dsv41_live_mask_buf=torch.zeros((6,), dtype=torch.int32),
        dsv4_cycle_state_block_table=None,
        dsv4_explicit_state_block_tables=None,
        c1_index_page_table=torch.zeros((1, 16), dtype=torch.int32),
        c2_index_page_table=torch.zeros((1, 8), dtype=torch.int32),
        positions_cmp_padding_c1=torch.zeros((6,), dtype=torch.int64),
        c1_loc=torch.zeros((6,), dtype=torch.int64),
        positions_cmp_padding_c2=torch.zeros((3,), dtype=torch.int64),
        c2_loc=torch.zeros((3,), dtype=torch.int64),
        actual_seq_lengths_q_pa=torch.tensor([6], dtype=torch.int32),
    )

    class _DummyTargetBackend:
        is_draft_worker = False
        is_hybrid_swa = True
        page_size = 128
        _dsv4_graph_tokens_per_req = 6
        speculative_num_draft_tokens = 6
        req_to_token = torch.arange(1024, dtype=torch.int32).view(1, 1024)
        full_to_swa_index_mapping = torch.arange(1024, dtype=torch.int32)
        forward_metadata = fm
        graph_metadata = {"k": fm}
        token_to_kv_pool = types.SimpleNamespace(
            full_to_swa_index_mapping=full_to_swa_index_mapping,
            translate_loc_from_full_to_swa=lambda loc: loc,
        )
        _seq_lens_cpu_int_view = lambda self, n: torch.zeros((n,), dtype=torch.int32)
        _dsv41_low_ratios = lambda self: (1, 2)
        _dsv41_candidate_ratio = lambda self: 1

        def _dsv41_attention_kernel_metadata(self, *a, **kw):
            return None

        def init_forward_metadata_in_graph(self, fb):
            calls["init_orig"] += 1

        def _dsv41_low_ratio_compress_and_store(self, *a, **kw):
            return None

        def _dsv41_index_k_store(self, layer, latent):
            calls["k_orig"] += 1

        def _dsv41_index_full_topk(self, *a, **kw):
            return None

        def _dsv41_index_qsli_topk(self, *a, **kw):
            return None

        def _apply_dsv4_graph_metadata(self, *, metadata_key, forward_batch, in_capture):
            calls["apply_orig"] += 1

    rt = object.__new__(Tpot41TargetRuntime)
    rt.rank = 1
    rt.device = "cpu"
    rt.opcmd = None
    rt.pa_opt41_meta_fn = None
    rt.pa_opt41_meta_ptr = 0
    rt.enable_opt41_meta = False
    rt.enable_opt41_mirrorless_meta = False
    rt.enable_opt41_verify_in_graph = True
    rt.enable_opt41_fast_sources = True
    rt._pa_step_cache = ("stale",)

    be = _DummyTargetBackend()
    assert rt.attach_attn_backend(be)

    ragged_fb = types.SimpleNamespace(
        batch_size=1,
        forward_mode=_Mode(True, False),
        actual_forward_mode=None,
        ragged_verify_layout=object(),
        positions=torch.arange(6, dtype=torch.int64),
        out_cache_loc=torch.arange(128, 134, dtype=torch.int64),
        req_pool_indices=torch.zeros((1,), dtype=torch.int32),
        seq_lens_cpu=torch.tensor([10], dtype=torch.int32),
        seq_lens=None,
    )
    be.init_forward_metadata_in_graph(ragged_fb)
    assert calls["init_orig"] == 1, "ragged_verify_layout must fall back in init_forward_metadata_in_graph"
    assert fm._tpot41_src_cache is None, "_tpot41_src_cache must be cleared before fallback"

    be._apply_dsv4_graph_metadata(metadata_key="k", forward_batch=ragged_fb, in_capture=False)
    assert calls["apply_orig"] == 1, "ragged_verify_layout must fall back in _fast_target_apply_meta"
    assert rt._pa_step_cache is None, "_pa_step_cache must be reset"

    # Normal bs=1 short request after long request: trailing [1..7] must be zeroed!
    short_fb = types.SimpleNamespace(**{**ragged_fb.__dict__, "ragged_verify_layout": None})
    be._apply_dsv4_graph_metadata(metadata_key="k", forward_batch=short_fb, in_capture=False)
    assert calls["apply_orig"] == 1
    assert int(fm.block_tables[0, 0].item()) == 0
    assert int(fm.block_tables[0, 1:].abs().sum().item()) == 0, "trailing block_tables must be zeroed"
    assert int(fm.block_tables_swa[0, 1:].abs().sum().item()) == 0
    assert int(fm.swa_page_table[0, 1:].abs().sum().item()) == 0

    # _fast_dsv41_index_k_store must fall back when latent.shape[0] != 6
    fm._tpot41_src_cache = {"rope": {}, "loc_i64": {}}
    be._dsv41_index_k_store(object(), torch.zeros((4, 512)))
    assert calls["k_orig"] == 1, "k_store must fall back on T != 6"

    # Draft _fast_draft_apply_meta must also reject ragged_verify_layout and zero trailing pages
    fm_d = types.SimpleNamespace(swa_page_table=torch.full((1, 8), 77, dtype=torch.int32))

    class _DummyDraftBackend:
        is_draft_worker = True
        is_hybrid_swa = True
        page_size = 128
        speculative_num_draft_tokens = 5
        req_to_token = torch.arange(1024, dtype=torch.int32).view(1, 1024)
        full_to_swa_index_mapping = torch.arange(1024, dtype=torch.int32)
        graph_metadata = {"k": fm_d}

        def _apply_dsv4_graph_metadata(self, *, metadata_key, forward_batch, in_capture):
            calls["draft_orig"] += 1

    drt = object.__new__(Tpot41DraftRuntime)
    drt.rank = 1
    drt.device = "cpu"
    drt.opcmd = None
    drt.pa_opt41_meta_fn = None
    drt.pa_opt41_meta_ptr = 0
    drt.enable_opt41_meta = False
    drt.enable_opt41_mirrorless_meta = False

    dbe = _DummyDraftBackend()
    assert drt.attach_attn_backend(dbe)
    dbe._apply_dsv4_graph_metadata(metadata_key="k", forward_batch=ragged_fb, in_capture=False)
    assert calls["draft_orig"] == 1
    dbe._apply_dsv4_graph_metadata(metadata_key="k", forward_batch=short_fb, in_capture=False)
    assert calls["draft_orig"] == 1
    assert int(fm_d.swa_page_table[0, 1:].abs().sum().item()) == 0

    print("[PASS] Python single-batch guards, cache resets, and tail-zeroing checks!")


def test_npu_kernels() -> None:
    import torch_npu  # noqa: F401
    from sgl_npu_mega.models.dsv41_flash.tpot41_runtime import resolve_tpot41_build_dir

    os.environ["TASK_QUEUE_ENABLE"] = "0"
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    build_dir = resolve_tpot41_build_dir()

    bridge = ct.CDLL(str((build_dir / "libpa_kv_bridge.so").resolve(strict=True)))
    opcmd_lib = ct.CDLL(str((build_dir / "libtpot41_opcmd.so").resolve(strict=True)))
    vocab_lib = ct.CDLL(str((build_dir / "libvocab.so").resolve(strict=True)))

    _PTR, u32, i32 = ct.c_void_p, ct.c_uint32, ct.c_int
    bridge.run_pa_gather_ori_kv.argtypes = [_PTR] * 6 + [u32, _PTR]
    bridge.run_pa_gather_ori_kv.restype = i32
    bridge.run_pa_gather_ori_kv_v4.argtypes = [_PTR] * 6 + [u32, _PTR]
    bridge.run_pa_gather_ori_kv_v4.restype = i32
    bridge.run_pa_opt41_replay_meta.argtypes = [ct.POINTER(_PTR), u32, u32, u32, u32, u32, i32, i32, i32, i32, u32, u32, _PTR]
    bridge.run_pa_opt41_replay_meta.restype = i32
    bridge.run_pa_opt41_verify_in_graph_meta.argtypes = [ct.POINTER(_PTR)] + [u32] * 8 + [_PTR]
    bridge.run_pa_opt41_verify_in_graph_meta.restype = i32
    opcmd_lib.opcmd_pa_opt41_replay_meta.argtypes = [_PTR, ct.POINTER(_PTR), u32, u32, u32, u32, u32, i32, i32, i32, i32, u32, u32]
    opcmd_lib.opcmd_pa_opt41_replay_meta.restype = i32
    vocab_lib.ag_vocab_top1_ws_bytes.argtypes = []
    vocab_lib.ag_vocab_top1_ws_bytes.restype = u32
    vocab_lib.ag_vocab_head_top1_mx8.argtypes = [_PTR] * 6 + [u32, u32, u32, u32, _PTR]
    vocab_lib.ag_vocab_head_top1_mx8.restype = i32

    stream = int(torch.npu.current_stream(dev).npu_stream)

    # 1. opcmd null-pointer guard
    assert opcmd_lib.opcmd_pa_opt41_replay_meta(0, None, 128, 128, 1, 1, 0, 1, 0, 0, 0, 0, 0) == -1

    # 2. win_mask masks out invalid (-1) SWA pages in both 544B and 608B gathers
    lut_fp8 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(dev).contiguous()
    ori_544 = torch.zeros((4, 128, 1, 544), dtype=torch.uint8, device=dev)
    ori_608 = torch.zeros((4, 128, 1, 608), dtype=torch.uint8, device=dev)
    swa_pt = torch.tensor([[0, -1, 2, -1]], dtype=torch.int32, device=dev)  # page 1 invalid!
    pos_t = torch.tensor([160, 161, 162, 163, 164, 165], dtype=torch.int64, device=dev)  # slots 0..31 -> page 1 (-1), 32..127 -> page 0 (0)
    ring = torch.zeros((128, 512), dtype=torch.bfloat16, device=dev)
    win_mask = torch.zeros((128,), dtype=torch.float32, device=dev)
    for fn, kv in ((bridge.run_pa_gather_ori_kv, ori_544), (bridge.run_pa_gather_ori_kv_v4, ori_608)):
        assert fn(kv.data_ptr(), swa_pt.data_ptr(), pos_t.data_ptr(), lut_fp8.data_ptr(), ring.data_ptr(), win_mask.data_ptr(), 4, stream) == 0
        torch.npu.synchronize()
        m = win_mask.cpu()
        assert (m[:32] < -1e20).all(), f"invalid page 1 slots not masked: {m[:8]}"
        assert (m[32:] == 0.0).all(), f"valid page 0 slots unexpectedly masked: {m[32:40]}"

    # 3. pa_opt41_replay_meta: tail-zeroing, negative full_loc sentinel, negative/overflow seq_lens_dev
    req_to_tok = torch.full((1, 512), -1, dtype=torch.int32, device=dev)
    req_to_tok[0, 0] = 256  # page 2
    req_to_tok[0, 128] = -5  # negative -> must map to -1 (not wrap to map_len-5!)
    req_idx = torch.tensor([0], dtype=torch.int32, device=dev)
    f2s = torch.full((512,), 1280, dtype=torch.int32, device=dev)  # deliberately non -1 at end!
    f2s[256] = 384  # page 3
    out_loc = torch.tensor([256, -1, -5, 9999, 256, -1], dtype=torch.int32, device=dev)
    bt = torch.full((1, 8), 77, dtype=torch.int32, device=dev)
    bts = torch.full((1, 8), 77, dtype=torch.int32, device=dev)
    spt = torch.full((1, 8), 77, dtype=torch.int32, device=dev)
    act = torch.zeros((1,), dtype=torch.int32, device=dev)
    sp = torch.zeros((1,), dtype=torch.int32, device=dev)
    su = torch.zeros((1,), dtype=torch.int32, device=dev)
    lm = torch.zeros((6,), dtype=torch.int32, device=dev)
    slo = torch.full((6,), 99, dtype=torch.int32, device=dev)
    seq_dev = torch.tensor([130], dtype=torch.int32, device=dev)  # final=136 -> 2 pages active, 2..7 zeroed!
    p14 = (_PTR * 14)(
        req_to_tok.data_ptr(), req_idx.data_ptr(), f2s.data_ptr(), out_loc.data_ptr(),
        bt.data_ptr(), bts.data_ptr(), spt.data_ptr(), 0,
        act.data_ptr(), sp.data_ptr(), su.data_ptr(), lm.data_ptr(), slo.data_ptr(), seq_dev.data_ptr(),
    )
    cnts = 1 | (1 << 8) | (1 << 16) | (6 << 24)
    assert bridge.run_pa_opt41_replay_meta(p14, 512, 128, 8 | (8 << 16), 512, 6, 0, 0, 6, 0, cnts, 0, stream) == 0
    torch.npu.synchronize()
    assert bt.cpu().tolist()[0] == [2, -1, 0, 0, 0, 0, 0, 0], f"bt={bt.cpu().tolist()}"
    assert bts.cpu().tolist()[0] == [3, -1, 0, 0, 0, 0, 0, 0], f"bts={bts.cpu().tolist()}"
    assert spt.cpu().tolist()[0] == [3, -1, 0, 0, 0, 0, 0, 0], f"spt={spt.cpu().tolist()}"
    assert slo.cpu().tolist() == [384, -1, -1, -1, 384, -1], f"slo={slo.cpu().tolist()}"
    assert act.item() == 136 and sp.item() == 130 and su.item() == 6 and (lm.cpu() == 1).all()

    # Negative seq_lens_dev must clamp to 0 and zero-fill all 8 pages
    seq_dev.fill_(-9)
    assert bridge.run_pa_opt41_replay_meta(p14, 512, 128, 8 | (8 << 16), 512, 6, 0, 0, 6, 0, cnts, 0, stream) == 0
    torch.npu.synchronize()
    assert act.item() == 1 and sp.item() == 0 and su.item() == 0 and (lm.cpu() == 0).all()
    assert bt.cpu().abs().sum().item() == 0 and spt.cpu().abs().sum().item() == 0

    # Overflow seq_lens_dev must clamp final_len to cap_pages*128 = 4*128 = 512
    seq_dev.fill_(999999)
    assert bridge.run_pa_opt41_replay_meta(p14, 512, 128, 8 | (8 << 16), 512, 6, 0, 0, 6, 0, cnts, 0, stream) == 0
    torch.npu.synchronize()
    assert act.item() == 512 and bt.cpu()[0, 4:].abs().sum().item() == 0

    # 4. pa_opt41_verify_in_graph_meta clamps negative position topk_len to 0
    v_pos = torch.tensor([-5, -1, 0, 1, 2, 3], dtype=torch.int64, device=dev)
    v_loc = torch.tensor([128, 129, 130, 131, 132, 133], dtype=torch.int64, device=dev)
    tl1 = torch.full((6,), -9, dtype=torch.int32, device=dev)
    tl2 = torch.full((6,), -9, dtype=torch.int32, device=dev)
    p18 = (_PTR * 18)(v_pos.data_ptr(), v_loc.data_ptr(), 0, 0, 0, 0, 0, 0, tl1.data_ptr(), 0, 0, 0, tl2.data_ptr(), 0, 0, 0, 0, 0)
    assert bridge.run_pa_opt41_verify_in_graph_meta(p18, 6, 3, 128, 0, 512, 128, 64, 0b11, stream) == 0
    torch.npu.synchronize()
    assert tl1.cpu().tolist() == [0, 0, 1, 2, 3, 4], f"tl1={tl1.cpu().tolist()}"
    assert tl2.cpu().tolist() == [0, 0, 0, 1, 1, 2], f"tl2={tl2.cpu().tolist()}"

    # 5. ag_vocab_head_top1_mx8 B=6 writes exact 48B without corrupting sentinel tail out[6:]
    ws_sz = int(vocab_lib.ag_vocab_top1_ws_bytes())
    x_v = torch.zeros((6, 5120), dtype=torch.float32, device=dev)
    b_mx = torch.zeros((4, 20, 32 * 256 + (32 * 256) // 32), dtype=torch.uint8, device=dev)
    sb_mx = torch.zeros((64,), dtype=torch.uint8, device=dev)
    w_bf16 = torch.zeros((128, 5120), dtype=torch.bfloat16, device=dev)
    out_v = torch.full((8, 2), 12345.0, dtype=torch.float32, device=dev)
    ws_v = torch.zeros((ws_sz,), dtype=torch.uint8, device=dev)
    assert vocab_lib.ag_vocab_head_top1_mx8(
        x_v.data_ptr(), b_mx.data_ptr(), sb_mx.data_ptr(), w_bf16.data_ptr(),
        out_v.data_ptr(), ws_v.data_ptr(), 6, 128, 5120, 0, stream,
    ) == 0
    torch.npu.synchronize()
    assert (out_v[6:].cpu() == 12345.0).all(), f"vocab top1 B=6 overwrote tail: {out_v[6:].cpu()}"

    print("[PASS] NPU AscendC kernel edge-case checks (win_mask, opt41 meta, vocab B=6, opcmd null)!")


if __name__ == "__main__":
    test_python_guards()
    if "--npu" in sys.argv:
        test_npu_kernels()
