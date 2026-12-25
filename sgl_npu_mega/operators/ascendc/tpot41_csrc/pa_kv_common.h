// SPDX-License-Identifier: Apache-2.0
// Shared Ascend 950DT (dav-3510) PA_BBND KV Gather/Scatter SIMD & Device Helpers.
// Included by pa_kv_bridge.asc, attn_normal.asc, and draft_attn.asc with caller-specific UB bases.
#pragma once

#include "c_api/asc_simd.h"
#include <stdint.h>

namespace pa_kv {

constexpr unsigned kPageSize = 128u;
constexpr unsigned kOriRowBytes = 544u;   // V41_SWA_FP8: 512 B FP8 E4M3 + 16 * 2 B BF16 scales (32B aligned)
constexpr unsigned kOriRowBytesV4 = 608u; // V4_FP8 (Draft): 128 B BF16 RoPE + 448 B FP8 NoPE (7*64) + 14 B BF16 scales + 18 B pad
constexpr unsigned kCmpRowBytes = 320u;   // V41_CMP_FP4: 256 B packed FP4 + 32 * 2 B BF16 scales (32B aligned)
constexpr float kNegInfMask = -1.0e30f;

// Dequantize 1 or 2 544-byte SGLang V41_SWA_FP8 rows sharing LUT & bitmasks in vector registers.
__simd_vf__ inline void vf_decode_ori_batch_544(
        __ubuf__ bfloat16_t* dst0, __ubuf__ uint32_t* raw0, __ubuf__ bfloat16_t* sc0, bool ok0,
        __ubuf__ bfloat16_t* dst1, __ubuf__ uint32_t* raw1, __ubuf__ bfloat16_t* sc1, bool ok1,
        __ubuf__ float* lut_fp8) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float lut0 = asc_loadalign(lut_fp8 + 0u);
    vector_float lut1 = asc_loadalign(lut_fp8 + 64u);
    vector_float lut2 = asc_loadalign(lut_fp8 + 128u);
    vector_float lut3 = asc_loadalign(lut_fp8 + 192u);

    vector_int32_t idx = asc_arange(int32_t(0));
    vector_int32_t zi = asc_duplicate_scalar(int32_t(0), all);
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(idx);
    vector_uint32_t b0 = asc_and(lane, asc_duplicate_scalar(1u, all), all);
    vector_uint32_t b1 = asc_and(lane, asc_duplicate_scalar(2u, all), all);
    vector_bool is_b0_zero = asc_eq(reinterpret_cast<vector_int32_t&>(b0), zi, all);
    vector_bool is_b1_zero = asc_eq(reinterpret_cast<vector_int32_t&>(b1), zi, all);
    vector_uint32_t widx_base = asc_shiftright_scalar(lane, 2, all);
    vector_uint32_t m_ff = asc_duplicate_scalar(0xffu, all);
    vector_uint32_t m_3f = asc_duplicate_scalar(0x3fu, all);
    vector_uint32_t m_40 = asc_duplicate_scalar(0x40u, all);
    vector_uint32_t m_80 = asc_duplicate_scalar(0x80u, all);
    vector_uint32_t repeat32 = asc_shiftright_scalar(lane, 5, all);

    #pragma unroll
    for (unsigned r = 0u; r < 2u; ++r) {
        if (r == 0u ? !ok0 : !ok1) continue;
        __ubuf__ bfloat16_t* dst_bf16 = (r == 0u) ? dst0 : dst1;
        __ubuf__ uint32_t* raw_words = (r == 0u) ? raw0 : raw1;
        __ubuf__ bfloat16_t* sc_bf16 = (r == 0u) ? sc0 : sc1;
        vector_float sc_all = asc_bfloat162float(asc_loadalign_unpack(sc_bf16), all, ASC_POSITION_EVEN);
        vector_uint32_t raw_lo = asc_loadalign(raw_words + 0u);
        vector_uint32_t raw_hi = asc_loadalign(raw_words + 64u);
        #pragma unroll
        for (uint16_t v = 0; v < 8; ++v) {
            vector_uint32_t src_w = (v < 4) ? raw_lo : raw_hi;
            const uint32_t woff = 16u * static_cast<uint32_t>(v & 3u);
            vector_uint32_t w = asc_gather(src_w, asc_add_scalar(widx_base, woff, all));
            vector_uint32_t w16 = asc_select(w, asc_shiftright_scalar(w, 16, all), is_b1_zero);
            vector_uint32_t w8 = asc_select(w16, asc_shiftright_scalar(w16, 8, all), is_b0_zero);
            vector_uint32_t c = asc_and(w8, m_ff, all);
            vector_uint32_t idx64 = asc_and(c, m_3f, all);
            vector_uint32_t c40 = asc_and(c, m_40, all);
            vector_uint32_t c80 = asc_and(c, m_80, all);
            vector_bool is_40_zero = asc_eq(reinterpret_cast<vector_int32_t&>(c40), zi, all);
            vector_bool is_80_zero = asc_eq(reinterpret_cast<vector_int32_t&>(c80), zi, all);
            vector_float g01 = asc_select(asc_gather(lut0, idx64), asc_gather(lut1, idx64), is_40_zero);
            vector_float g23 = asc_select(asc_gather(lut2, idx64), asc_gather(lut3, idx64), is_40_zero);
            vector_float val = asc_select(g01, g23, is_80_zero);
            vector_float sv = asc_gather(sc_all, asc_add_scalar(repeat32, 2u * v, all));
            vector_bfloat16_t bf = asc_float2bfloat16_rn(asc_mul(val, sv, all), all, ASC_POSITION_EVEN);
            asc_storealign_pack((__ubuf__ uint32_t*)(dst_bf16 + 64u * v), reinterpret_cast<vector_uint32_t&>(bf), all);
        }
    }
}

// Dequantize 1 or 2 448B FP8 NoPE + 7xBF16 scales (group=64) from SGLang V4_FP8 608B rows.
__simd_vf__ inline void vf_decode_ori_nope_batch_448(
        __ubuf__ bfloat16_t* dst0, __ubuf__ uint32_t* raw0, __ubuf__ bfloat16_t* sc0, bool ok0,
        __ubuf__ bfloat16_t* dst1, __ubuf__ uint32_t* raw1, __ubuf__ bfloat16_t* sc1, bool ok1,
        __ubuf__ float* lut_fp8) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float lut0 = asc_loadalign(lut_fp8 + 0u);
    vector_float lut1 = asc_loadalign(lut_fp8 + 64u);
    vector_float lut2 = asc_loadalign(lut_fp8 + 128u);
    vector_float lut3 = asc_loadalign(lut_fp8 + 192u);

    vector_int32_t idx = asc_arange(int32_t(0));
    vector_int32_t zi = asc_duplicate_scalar(int32_t(0), all);
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(idx);
    vector_uint32_t b0 = asc_and(lane, asc_duplicate_scalar(1u, all), all);
    vector_uint32_t b1 = asc_and(lane, asc_duplicate_scalar(2u, all), all);
    vector_bool is_b0_zero = asc_eq(reinterpret_cast<vector_int32_t&>(b0), zi, all);
    vector_bool is_b1_zero = asc_eq(reinterpret_cast<vector_int32_t&>(b1), zi, all);
    vector_uint32_t widx_base = asc_shiftright_scalar(lane, 2, all);
    vector_uint32_t m_ff = asc_duplicate_scalar(0xffu, all);
    vector_uint32_t m_3f = asc_duplicate_scalar(0x3fu, all);
    vector_uint32_t m_40 = asc_duplicate_scalar(0x40u, all);
    vector_uint32_t m_80 = asc_duplicate_scalar(0x80u, all);

    #pragma unroll
    for (unsigned r = 0u; r < 2u; ++r) {
        if (r == 0u ? !ok0 : !ok1) continue;
        __ubuf__ bfloat16_t* dst_bf16 = (r == 0u) ? dst0 : dst1;
        __ubuf__ uint32_t* raw_words = (r == 0u) ? raw0 : raw1;
        __ubuf__ bfloat16_t* sc_bf16 = (r == 0u) ? sc0 : sc1;
        vector_float sc_all = asc_bfloat162float(asc_loadalign_unpack(sc_bf16), all, ASC_POSITION_EVEN);
        vector_uint32_t raw_lo = asc_loadalign(raw_words + 0u);
        vector_uint32_t raw_hi = asc_loadalign(raw_words + 64u);
        #pragma unroll
        for (uint16_t v = 0; v < 7; ++v) {
            vector_uint32_t src_w = (v < 4) ? raw_lo : raw_hi;
            const uint32_t woff = 16u * static_cast<uint32_t>(v & 3u);
            vector_uint32_t w = asc_gather(src_w, asc_add_scalar(widx_base, woff, all));
            vector_uint32_t w16 = asc_select(w, asc_shiftright_scalar(w, 16, all), is_b1_zero);
            vector_uint32_t w8 = asc_select(w16, asc_shiftright_scalar(w16, 8, all), is_b0_zero);
            vector_uint32_t c = asc_and(w8, m_ff, all);
            vector_uint32_t idx64 = asc_and(c, m_3f, all);
            vector_uint32_t c40 = asc_and(c, m_40, all);
            vector_uint32_t c80 = asc_and(c, m_80, all);
            vector_bool is_40_zero = asc_eq(reinterpret_cast<vector_int32_t&>(c40), zi, all);
            vector_bool is_80_zero = asc_eq(reinterpret_cast<vector_int32_t&>(c80), zi, all);
            vector_float g01 = asc_select(asc_gather(lut0, idx64), asc_gather(lut1, idx64), is_40_zero);
            vector_float g23 = asc_select(asc_gather(lut2, idx64), asc_gather(lut3, idx64), is_40_zero);
            vector_float val = asc_select(g01, g23, is_80_zero);
            vector_float sv = asc_gather(sc_all, asc_duplicate_scalar(static_cast<uint32_t>(v), all));
            vector_bfloat16_t bf = asc_float2bfloat16_rn(asc_mul(val, sv, all), all, ASC_POSITION_EVEN);
            asc_storealign_pack((__ubuf__ uint32_t*)(dst_bf16 + 64u * v), reinterpret_cast<vector_uint32_t&>(bf), all);
        }
    }
}

// Dequantize cnt (1..4) 320-byte SGLang V41_CMP_FP4 rows sharing LUT & nibble masks in vector registers.
// Row/scale/dst buffers use fixed 256B-aligned strides: row_ub += 512B, sc_pad += 256B, dst_ub += 1024B.
__simd_vf__ inline void vf_decode_cmp_batch_320(
        __ubuf__ bfloat16_t* dst_base,
        __ubuf__ uint8_t* raw_base,
        __ubuf__ bfloat16_t* sc_base,
        __ubuf__ float* lut_fp4,
        unsigned cnt) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float lut = asc_loadalign(lut_fp4); // 16 entries in lanes 0..15

    vector_int32_t idx = asc_arange(int32_t(0));
    vector_int32_t zi = asc_duplicate_scalar(int32_t(0), all);
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(idx);
    vector_uint32_t widx_base = asc_shiftright_scalar(lane, 3, all);
    vector_uint32_t n0 = asc_and(lane, asc_duplicate_scalar(1u, all), all);
    vector_uint32_t n1 = asc_and(lane, asc_duplicate_scalar(2u, all), all);
    vector_uint32_t n2 = asc_and(lane, asc_duplicate_scalar(4u, all), all);
    vector_bool is_n0_zero = asc_eq(reinterpret_cast<vector_int32_t&>(n0), zi, all);
    vector_bool is_n1_zero = asc_eq(reinterpret_cast<vector_int32_t&>(n1), zi, all);
    vector_bool is_n2_zero = asc_eq(reinterpret_cast<vector_int32_t&>(n2), zi, all);
    vector_uint32_t m_0f = asc_duplicate_scalar(0x0fu, all);
    vector_uint32_t repeat16 = asc_shiftright_scalar(lane, 4, all);

    for (unsigned j = 0u; j < cnt; ++j) {
        __ubuf__ bfloat16_t* dst_bf16 = dst_base + j * 512u;
        __ubuf__ uint32_t* raw_words = reinterpret_cast<__ubuf__ uint32_t*>(raw_base + j * 512u);
        __ubuf__ bfloat16_t* sc_bf16 = sc_base + j * 128u;
        vector_float sc_all = asc_bfloat162float(asc_loadalign_unpack(sc_bf16), all, ASC_POSITION_EVEN);
        vector_uint32_t raw_v = asc_loadalign(raw_words);
        #pragma unroll
        for (uint16_t v = 0; v < 8; ++v) {
            vector_uint32_t w = asc_gather(raw_v, asc_add_scalar(widx_base, 8u * v, all));
            vector_uint32_t w16 = asc_select(w, asc_shiftright_scalar(w, 16, all), is_n2_zero);
            vector_uint32_t w8 = asc_select(w16, asc_shiftright_scalar(w16, 8, all), is_n1_zero);
            vector_uint32_t w4 = asc_select(w8, asc_shiftright_scalar(w8, 4, all), is_n0_zero);
            vector_uint32_t nib = asc_and(w4, m_0f, all);
            vector_float val = asc_gather(lut, nib);
            vector_float sv = asc_gather(sc_all, asc_add_scalar(repeat16, 4u * v, all));
            vector_bfloat16_t bf = asc_float2bfloat16_rn(asc_mul(val, sv, all), all, ASC_POSITION_EVEN);
            asc_storealign_pack((__ubuf__ uint32_t*)(dst_bf16 + 64u * v), reinterpret_cast<vector_uint32_t&>(bf), all);
        }
    }
}

// Quantize 512 BF16 values -> 544-byte SGLang V41_SWA_FP8 row [512B FP8 E4M3 | 16xBF16 power-of-two scales].
// Matches kv_compress_epilog_v2(quant_mode="mxfp8_bf16", quant_group_size=32, round_scale=True) bit-for-bit.
__simd_vf__ inline void vf_encode_ori_row_544(
        __ubuf__ uint8_t* out_544,
        __ubuf__ bfloat16_t* src_bf16,
        __ubuf__ uint16_t* sc_tmp_32b) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool bytes = asc_create_mask_b8(PAT_VL64);
    vector_bool pair16 = asc_create_mask_b16(PAT_VL2);
    vector_int32_t index = asc_arange(int32_t(0));
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(index);
    vector_uint32_t repeat2 = asc_shiftright_scalar(lane, 1, all);
    vector_uint32_t repeat32 = asc_shiftright_scalar(lane, 5, all);
    vector_uint32_t one = asc_duplicate_scalar(1u, all);
    vector_uint32_t sign_bit = asc_duplicate_scalar(128u, all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);

    #pragma unroll
    for (uint16_t i = 0; i < 8; ++i) {
        vector_float y = asc_bfloat162float(asc_loadalign_unpack(src_bf16 + 64u * i), all, ASC_POSITION_EVEN);
        vector_float mag = asc_abs(y, all);
        vector_float blocks = asc_reduce_max_datablock(mag, all);
        vector_float peaks = asc_max_scalar(asc_reduce_max_datablock(asc_gather(blocks, repeat2), all), 1.0e-4f, all);
        vector_uint32_t adj = asc_add_scalar(reinterpret_cast<vector_uint32_t&>(peaks), 0x1fffffu, all);
        vector_uint32_t exps = asc_add_scalar(asc_shiftright_scalar(adj, 23, all), -8u, all);
        vector_uint32_t bf_sc32 = asc_shiftleft_scalar(exps, 7, all);
        asc_storealign(sc_tmp_32b + 16u * i, asc_pack_to_low(bf_sc32), pair16);

        vector_uint32_t e = asc_gather(exps, repeat32);
        vector_uint32_t base = asc_add_scalar(e, -6u, all);
        vector_uint32_t bias = asc_shiftleft_scalar(base, 23, all);
        vector_float normal = reinterpret_cast<vector_float&>(bias);
        vector_bool low = asc_lt(mag, normal, all);
        vector_float z = asc_add(mag, asc_select(normal, zero, low), all);
        vector_uint32_t bits = reinterpret_cast<vector_uint32_t&>(z);
        vector_uint32_t odd = asc_and(asc_shiftright_scalar(bits, 20, all), one, all);
        vector_uint32_t rounded = asc_add(asc_add_scalar(bits, 0x7ffffu, all), odd, all);
        vector_uint32_t offset = asc_select(base, asc_add_scalar(base, -1u, all), low);
        vector_uint32_t raw_c = asc_sub(asc_shiftright_scalar(rounded, 20, all),
                                        asc_shiftleft_scalar(offset, 3, all), all);
        vector_uint32_t input = reinterpret_cast<vector_uint32_t&>(y);
        vector_uint32_t sign = asc_and(asc_shiftright_scalar(input, 24, all), sign_bit, all);
        asc_storealign(out_544 + 64u * i, asc_pack_to_low(asc_pack_to_low(asc_or(raw_c, sign, all))), bytes);
    }
}

__aicore__ inline int32_t load_swa_page_cached(
        __gm__ int32_t* swa_page_table, __ubuf__ int32_t* pt_ub,
        uint32_t pg_idx, unsigned max_pages, uint32_t& cached_pt) {
    if (pg_idx >= max_pages) return -1;
    const uint32_t pt_aligned = pg_idx & ~7u;
    if (pt_aligned != cached_pt) {
        if (cached_pt != 0xffffffffu) {
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID1);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID1);
        }
        asc_copy_gm2ub_align(pt_ub, swa_page_table + pt_aligned, 32u);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID1);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID1);
        cached_pt = pt_aligned;
    }
    return pt_ub[pg_idx & 7u];
}

// Write 8 disjoint win_mask entries on pid < 16, masking out invalid/negative pages identically to gather.
__aicore__ inline void write_win_mask_8(
        __gm__ int32_t* swa_page_table, __ubuf__ int32_t* pt_ub, __ubuf__ float* mask_ub,
        __gm__ float* win_mask, int64_t pos, unsigned max_pages, unsigned pid, uint32_t& cached_pt) {
    if (pid >= 16u) return;
    const unsigned base_s = pid * 8u;
    for (unsigned j = 0u; j < 8u; ++j) {
        const unsigned s = base_s + j;
        bool ok = false;
        if (pos > 0) {
            const int64_t last = pos - 1;
            const int64_t diff = (last - static_cast<int64_t>(s)) & 127LL;
            const int64_t logical = last - diff;
            if (logical >= 0) {
                const uint32_t pg_idx = static_cast<uint32_t>(logical >> 7);
                ok = (load_swa_page_cached(swa_page_table, pt_ub, pg_idx, max_pages, cached_pt) >= 0);
            }
        }
        mask_ub[j] = ok ? 0.0f : kNegInfMask;
    }
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID2);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID2);
    asc_copy_ub2gm_align(win_mask + base_s, mask_ub, 32u);
}

// 64-AIV sliding-window PA_BBND V41_SWA_FP8 (544B/row) gather + dequant -> pa_ring + win_mask.
// Uses 5,632 B UB at [UbBase .. UbBase + 5632).
template <uint32_t UbBase, bool ReadPosFromGm>
__aicore__ inline void pa_gather_ori_544_impl(
        __gm__ uint8_t* ori_kv,
        __gm__ int32_t* swa_page_table,
        __gm__ int64_t* positions_gm,
        int64_t pos_val,
        __gm__ float* lut_fp8,
        __gm__ bfloat16_t* pa_ring,
        __gm__ float* win_mask,
        unsigned max_pages,
        unsigned pid) {
    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(UbBase));
    __ubuf__ float* lut_ub = reinterpret_cast<__ubuf__ float*>(ub);                   // 1,024 B (0..1023)
    __ubuf__ int64_t* pos_ub = reinterpret_cast<__ubuf__ int64_t*>(ub + 1024);        // 32 B
    __ubuf__ int32_t* pt_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 1056);         // 32 B
    __ubuf__ float* mask_ub = reinterpret_cast<__ubuf__ float*>(ub + 1088);           // 32 B
    __ubuf__ uint8_t* row_ub0 = ub + 1280;                                            // 768 B (256B aligned)
    __ubuf__ uint8_t* row_ub1 = ub + 2048;                                            // 768 B (256B aligned)
    __ubuf__ bfloat16_t* sc_pad0 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 2816); // 256 B
    __ubuf__ bfloat16_t* sc_pad1 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 3072); // 256 B
    __ubuf__ bfloat16_t* dst_ub0 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 3584); // 1,024 B
    __ubuf__ bfloat16_t* dst_ub1 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 4608); // 1,024 B

    asc_copy_gm2ub_align(lut_ub, lut_fp8, 256u * sizeof(float));
    int64_t pos = pos_val;
    if constexpr (ReadPosFromGm) {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(pos_ub),
                             reinterpret_cast<__gm__ uint8_t*>(positions_gm), 32u);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        pos = pos_ub[0];
    }

    const unsigned s0 = pid * 2u;
    const unsigned s1 = s0 + 1u;
    bool ok0 = false, ok1 = false;
    uint32_t cached_pt = 0xffffffffu;
    for (unsigned k = 0u; k < 2u; ++k) {
        const unsigned s = s0 + k;
        int64_t logical = -1;
        if (pos > 0) {
            const int64_t last = pos - 1;
            const int64_t diff = (last - static_cast<int64_t>(s)) & 127LL;
            logical = last - diff;
        }
        if (logical >= 0) {
            const uint32_t pg_idx = static_cast<uint32_t>(logical >> 7);
            const uint32_t pg_off = static_cast<uint32_t>(logical & 127LL);
            const int32_t page = load_swa_page_cached(swa_page_table, pt_ub, pg_idx, max_pages, cached_pt);
            if (page >= 0) {
                const uint64_t phys = static_cast<uint64_t>(page) * kPageSize + pg_off;
                __ubuf__ uint8_t* rdst = (k == 0u) ? row_ub0 : row_ub1;
                asc_copy_gm2ub_align(rdst, ori_kv + phys * kOriRowBytes, kOriRowBytes);
                if (k == 0u) ok0 = true; else ok1 = true;
            }
        }
    }

    // Drain lut_ub + any row DMAs before decode or returning to caller UB.
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID2);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID2);
    if (ok0 || ok1) {
        if (ok0) {
            __ubuf__ uint16_t* sc_src = reinterpret_cast<__ubuf__ uint16_t*>(row_ub0 + 512u);
            __ubuf__ uint16_t* sc_dst = reinterpret_cast<__ubuf__ uint16_t*>(sc_pad0);
            for (unsigned g = 0u; g < 16u; ++g) sc_dst[g] = sc_src[g];
        }
        if (ok1) {
            __ubuf__ uint16_t* sc_src = reinterpret_cast<__ubuf__ uint16_t*>(row_ub1 + 512u);
            __ubuf__ uint16_t* sc_dst = reinterpret_cast<__ubuf__ uint16_t*>(sc_pad1);
            for (unsigned g = 0u; g < 16u; ++g) sc_dst[g] = sc_src[g];
        }
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        vf_decode_ori_batch_544(
            dst_ub0, reinterpret_cast<__ubuf__ uint32_t*>(row_ub0), sc_pad0, ok0,
            dst_ub1, reinterpret_cast<__ubuf__ uint32_t*>(row_ub1), sc_pad1, ok1,
            lut_ub);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (ok0 && ok1) {
            asc_copy_ub2gm_align(pa_ring + static_cast<uint64_t>(s0) * 512u, dst_ub0, 1024u * sizeof(bfloat16_t));
        } else if (ok0) {
            asc_copy_ub2gm_align(pa_ring + static_cast<uint64_t>(s0) * 512u, dst_ub0, 512u * sizeof(bfloat16_t));
        } else {
            asc_copy_ub2gm_align(pa_ring + static_cast<uint64_t>(s1) * 512u, dst_ub1, 512u * sizeof(bfloat16_t));
        }
    }

    write_win_mask_8(swa_page_table, pt_ub, mask_ub, win_mask, pos, max_pages, pid, cached_pt);
}

// 64-AIV sliding-window PA_BBND V4_FP8 (608B/row, Draft) gather + dequant -> pa_ring + win_mask.
// Uses 5,632 B UB at [UbBase .. UbBase + 5632).
template <uint32_t UbBase, bool ReadPosFromGm>
__aicore__ inline void pa_gather_ori_v4_608_impl(
        __gm__ uint8_t* ori_kv,
        __gm__ int32_t* swa_page_table,
        __gm__ int64_t* positions_gm,
        int64_t pos_val,
        __gm__ float* lut_fp8,
        __gm__ bfloat16_t* pa_ring,
        __gm__ float* win_mask,
        unsigned max_pages,
        unsigned pid) {
    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(UbBase));
    __ubuf__ float* lut_ub = reinterpret_cast<__ubuf__ float*>(ub);                   // 1,024 B (0..1023)
    __ubuf__ int64_t* pos_ub = reinterpret_cast<__ubuf__ int64_t*>(ub + 1024);        // 32 B
    __ubuf__ int32_t* pt_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 1056);         // 32 B
    __ubuf__ float* mask_ub = reinterpret_cast<__ubuf__ float*>(ub + 1088);           // 32 B
    // row_ub{0,1}+128 = {1280,2048} are 256B aligned for vector loads
    __ubuf__ uint8_t* row_ub0 = ub + 1152;                                            // 640 B
    __ubuf__ uint8_t* row_ub1 = ub + 1920;                                            // 640 B
    __ubuf__ bfloat16_t* sc_pad0 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 2816); // 256 B
    __ubuf__ bfloat16_t* sc_pad1 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 3072); // 256 B
    __ubuf__ bfloat16_t* dst_ub0 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 3584); // 1,024 B
    __ubuf__ bfloat16_t* dst_ub1 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 4608); // 1,024 B

    asc_copy_gm2ub_align(lut_ub, lut_fp8, 256u * sizeof(float));
    int64_t pos = pos_val;
    if constexpr (ReadPosFromGm) {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(pos_ub),
                             reinterpret_cast<__gm__ uint8_t*>(positions_gm), 32u);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        pos = pos_ub[0];
    }

    const unsigned s0 = pid * 2u;
    const unsigned s1 = s0 + 1u;
    bool ok0 = false, ok1 = false;
    uint32_t cached_pt = 0xffffffffu;
    for (unsigned k = 0u; k < 2u; ++k) {
        const unsigned s = s0 + k;
        int64_t logical = -1;
        if (pos > 0) {
            const int64_t last = pos - 1;
            const int64_t diff = (last - static_cast<int64_t>(s)) & 127LL;
            logical = last - diff;
        }
        if (logical >= 0) {
            const uint32_t pg_idx = static_cast<uint32_t>(logical >> 7);
            const uint32_t pg_off = static_cast<uint32_t>(logical & 127LL);
            const int32_t page = load_swa_page_cached(swa_page_table, pt_ub, pg_idx, max_pages, cached_pt);
            if (page >= 0) {
                const uint64_t phys = static_cast<uint64_t>(page) * kPageSize + pg_off;
                __ubuf__ uint8_t* rdst = (k == 0u) ? row_ub0 : row_ub1;
                asc_copy_gm2ub_align(rdst, ori_kv + phys * kOriRowBytesV4, kOriRowBytesV4);
                if (k == 0u) ok0 = true; else ok1 = true;
            }
        }
    }

    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID2);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID2);
    if (ok0 || ok1) {
        if (ok0) {
            __ubuf__ uint16_t* sc_src = reinterpret_cast<__ubuf__ uint16_t*>(row_ub0 + 576u);
            __ubuf__ uint16_t* sc_dst = reinterpret_cast<__ubuf__ uint16_t*>(sc_pad0);
            for (unsigned g = 0u; g < 7u; ++g) sc_dst[g] = sc_src[g];
            __ubuf__ uint32_t* rope_src = reinterpret_cast<__ubuf__ uint32_t*>(row_ub0);
            __ubuf__ uint32_t* rope_dst = reinterpret_cast<__ubuf__ uint32_t*>(dst_ub0 + 448u);
            for (unsigned r = 0u; r < 32u; ++r) rope_dst[r] = rope_src[r];
        }
        if (ok1) {
            __ubuf__ uint16_t* sc_src = reinterpret_cast<__ubuf__ uint16_t*>(row_ub1 + 576u);
            __ubuf__ uint16_t* sc_dst = reinterpret_cast<__ubuf__ uint16_t*>(sc_pad1);
            for (unsigned g = 0u; g < 7u; ++g) sc_dst[g] = sc_src[g];
            __ubuf__ uint32_t* rope_src = reinterpret_cast<__ubuf__ uint32_t*>(row_ub1);
            __ubuf__ uint32_t* rope_dst = reinterpret_cast<__ubuf__ uint32_t*>(dst_ub1 + 448u);
            for (unsigned r = 0u; r < 32u; ++r) rope_dst[r] = rope_src[r];
        }
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        vf_decode_ori_nope_batch_448(
            dst_ub0, reinterpret_cast<__ubuf__ uint32_t*>(row_ub0 + 128u), sc_pad0, ok0,
            dst_ub1, reinterpret_cast<__ubuf__ uint32_t*>(row_ub1 + 128u), sc_pad1, ok1,
            lut_ub);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID1);
        if (ok0 && ok1) {
            asc_copy_ub2gm_align(pa_ring + static_cast<uint64_t>(s0) * 512u, dst_ub0, 1024u * sizeof(bfloat16_t));
        } else if (ok0) {
            asc_copy_ub2gm_align(pa_ring + static_cast<uint64_t>(s0) * 512u, dst_ub0, 512u * sizeof(bfloat16_t));
        } else {
            asc_copy_ub2gm_align(pa_ring + static_cast<uint64_t>(s1) * 512u, dst_ub1, 512u * sizeof(bfloat16_t));
        }
    }

    write_win_mask_8(swa_page_table, pt_ub, mask_ub, win_mask, pos, max_pages, pid, cached_pt);
}

// 64-AIV compressed PA_BBND V41_CMP_FP4 (320B/row) gather + dequant -> pa_cp + cmp_mask.
// Uses 10,240 B UB at [UbBase .. UbBase + 10240).
template <uint32_t UbBase>
__aicore__ inline void pa_gather_cmp_320_impl(
        __gm__ uint8_t* cmp_kv,
        __gm__ int32_t* cmp_page_table,
        __gm__ int32_t* cmp_topk_indices,
        __gm__ int32_t* cmp_topk_length,
        __gm__ float* lut_fp4,
        __gm__ bfloat16_t* pa_cp,
        __gm__ float* cmp_mask,
        unsigned cp_stride,
        unsigned T,
        unsigned cmp_page_size,
        unsigned max_pages,
        unsigned pid) {
    if (cmp_page_size == 0u) return;

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(UbBase));
    __ubuf__ float* lut_ub = reinterpret_cast<__ubuf__ float*>(ub);                    // 256 B (0..255)
    __ubuf__ int32_t* len_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 256);          // 32 B
    __ubuf__ int32_t* pt_fb = reinterpret_cast<__ubuf__ int32_t*>(ub + 288);           // 32 B
    __ubuf__ float* mask_ub = reinterpret_cast<__ubuf__ float*>(ub + 320);             // 32 B
    __ubuf__ int32_t* pt_cache = reinterpret_cast<__ubuf__ int32_t*>(ub + 512);        // 256 B (64 pages)
    __ubuf__ int32_t* all_idx = reinterpret_cast<__ubuf__ int32_t*>(ub + 768);         // 2,048 B (512 indices)
    __ubuf__ uint8_t* row_ub = ub + 3072;                                              // 2,048 B (4 * 512B aligned)
    __ubuf__ bfloat16_t* sc_pad = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 5120);   // 1,024 B (4 * 256B aligned)
    __ubuf__ bfloat16_t* dst_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 6144);   // 4,096 B (4 * 1024B aligned)

    const unsigned cache_pages = (max_pages >= 64u) ? 64u : (max_pages & ~7u);
    asc_copy_gm2ub_align(lut_ub, lut_fp4, 256u);
    if (cmp_topk_length != nullptr) {
        asc_copy_gm2ub_align(len_ub, cmp_topk_length, 32u);
    }
    if (cache_pages > 0u) {
        asc_copy_gm2ub_align(pt_cache, cmp_page_table, cache_pages * sizeof(int32_t));
    }
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const unsigned col_base = pid * 8u;
    uint32_t fb_pt_aligned = 0xffffffffu;
    unsigned off = 0u;
    for (unsigned b = 0u; b < T; ++b) {
        int32_t lim = (cmp_topk_length != nullptr) ? len_ub[b] : 512;
        if (lim < 0) lim = 0;
        if (lim > 512) lim = 512;
        const unsigned ulim = static_cast<unsigned>(lim);

        if (ulim > 0u) {
            asc_copy_gm2ub_align(all_idx, cmp_topk_indices + b * 512u, 512u * sizeof(int32_t));
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID1);

            const unsigned rem = (pid + 64u - (off & 63u)) & 63u;
            unsigned col = rem;
            while (col < ulim) {
                unsigned batch_cols[4];
                unsigned cnt = 0u;
                while (col < ulim && cnt < 4u) {
                    const int32_t logical = all_idx[col];
                    if (logical >= 0) {
                        const uint32_t ulog = static_cast<uint32_t>(logical);
                        const uint32_t pg_idx = ulog / cmp_page_size;
                        const uint32_t pg_off = ulog - pg_idx * cmp_page_size;
                        if (pg_idx < max_pages) {
                            int32_t page;
                            if (pg_idx < cache_pages) {
                                page = pt_cache[pg_idx];
                            } else {
                                const uint32_t pt_aligned = pg_idx & ~7u;
                                if (pt_aligned != fb_pt_aligned) {
                                    if (fb_pt_aligned != 0xffffffffu) {
                                        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID2);
                                        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID2);
                                    }
                                    asc_copy_gm2ub_align(pt_fb, cmp_page_table + pt_aligned, 32u);
                                    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID2);
                                    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID2);
                                    fb_pt_aligned = pt_aligned;
                                }
                                page = pt_fb[pg_idx & 7u];
                            }
                            if (page >= 0) {
                                const uint64_t phys = static_cast<uint64_t>(page) * cmp_page_size + pg_off;
                                asc_copy_gm2ub_align(row_ub + cnt * 512u, cmp_kv + phys * kCmpRowBytes, kCmpRowBytes);
                                batch_cols[cnt] = col;
                                ++cnt;
                            }
                        }
                    }
                    col += 64u;
                }
                if (cnt > 0u) {
                    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID3);
                    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID3);
                    for (unsigned j = 0u; j < cnt; ++j) {
                        __ubuf__ uint16_t* sc_src = reinterpret_cast<__ubuf__ uint16_t*>(row_ub + j * 512u + 256u);
                        __ubuf__ uint16_t* sc_dst = reinterpret_cast<__ubuf__ uint16_t*>(sc_pad + j * 128u);
                        for (unsigned g = 0u; g < 32u; ++g) sc_dst[g] = sc_src[g];
                    }
                    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
                    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
                    vf_decode_cmp_batch_320(dst_ub, row_ub, sc_pad, lut_ub, cnt);
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    for (unsigned j = 0u; j < cnt; ++j) {
                        asc_copy_ub2gm_align(
                            pa_cp + static_cast<uint64_t>(b) * cp_stride + static_cast<uint64_t>(batch_cols[j]) * 512u,
                            dst_ub + j * 512u,
                            512u * sizeof(bfloat16_t));
                    }
                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
                }
            }
        }
        off += ulim;

        if (col_base >= ulim) {
            for (unsigned j = 0u; j < 8u; ++j) mask_ub[j] = kNegInfMask;
        } else {
            for (unsigned j = 0u; j < 8u; ++j) {
                const unsigned c = col_base + j;
                const int32_t logical = (c < ulim) ? all_idx[c] : -1;
                bool valid = false;
                if (logical >= 0) {
                    const uint32_t ulog = static_cast<uint32_t>(logical);
                    const uint32_t pg_idx = ulog / cmp_page_size;
                    if (pg_idx < max_pages) {
                        int32_t page;
                        if (pg_idx < cache_pages) {
                            page = pt_cache[pg_idx];
                        } else {
                            const uint32_t pt_aligned = pg_idx & ~7u;
                            if (pt_aligned != fb_pt_aligned) {
                                if (fb_pt_aligned != 0xffffffffu) {
                                    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID2);
                                    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID2);
                                }
                                asc_copy_gm2ub_align(pt_fb, cmp_page_table + pt_aligned, 32u);
                                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID2);
                                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID2);
                                fb_pt_aligned = pt_aligned;
                            }
                            page = pt_fb[pg_idx & 7u];
                        }
                        valid = (page >= 0);
                    }
                }
                mask_ub[j] = valid ? 0.0f : kNegInfMask;
            }
        }
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID2);
        asc_copy_ub2gm_align(cmp_mask + b * 512u + col_base, mask_ub, 32u);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID2);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID2);
    }
}

// Single-row PA_BBND V41_SWA_FP8 quant + scatter -> ori_kv [P,128,1,544].
// Uses 2,816 B UB at [UbBase .. UbBase + 2816).
template <uint32_t UbBase>
__aicore__ inline void pa_scatter_ori_544_impl(
        __gm__ bfloat16_t* new_kv,
        __gm__ void* out_cache_loc,
        __gm__ uint8_t* ori_kv,
        unsigned row,
        unsigned loc_is_i64,
        uint64_t max_slots) {
    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(UbBase));
    __ubuf__ uint8_t* slot_ub = ub;                                                 // 64 B
    __ubuf__ bfloat16_t* src_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 256); // 1,024 B
    __ubuf__ uint8_t* out_ub = ub + 1536;                                           // 768 B (544 B)
    __ubuf__ uint16_t* sc_tmp = reinterpret_cast<__ubuf__ uint16_t*>(ub + 2560);    // 256 B (8 * 32B aligned)

    asc_copy_gm2ub_align(slot_ub, reinterpret_cast<__gm__ uint8_t*>(out_cache_loc), 64u);
    asc_copy_gm2ub_align(src_ub, new_kv + static_cast<uint64_t>(row) * 512u, 512u * sizeof(bfloat16_t));
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const int64_t slot = loc_is_i64
        ? reinterpret_cast<__ubuf__ int64_t*>(slot_ub)[row]
        : static_cast<int64_t>(reinterpret_cast<__ubuf__ int32_t*>(slot_ub)[row]);
    if (slot < 0 || static_cast<uint64_t>(slot) >= max_slots) return;

    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vf_encode_ori_row_544(out_ub, src_ub, sc_tmp);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
    __ubuf__ uint16_t* sc_dst = reinterpret_cast<__ubuf__ uint16_t*>(out_ub + 512u);
    #pragma unroll
    for (unsigned i = 0u; i < 8u; ++i) {
        sc_dst[2u * i] = sc_tmp[16u * i];
        sc_dst[2u * i + 1u] = sc_tmp[16u * i + 1u];
    }
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(ori_kv + static_cast<uint64_t>(slot) * kOriRowBytes, out_ub, kOriRowBytes);
}

} // namespace pa_kv
