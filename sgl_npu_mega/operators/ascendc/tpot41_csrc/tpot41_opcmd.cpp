// Thin torch_npu OpCommand async task-queue bridge for TPOT41 AscendC shared libraries.
// Enables TASK_QUEUE_ENABLE=2 (full async dispatch) + native torch.npu.NPUGraph capture
// with zero changes to SGLang core or .asc kernels.
#include <acl/acl_base.h>
#include <acl/acl_rt.h>
#include <array>
#include <cstdint>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {

inline aclrtStream capture_current_stream() {
    aclrtStream s = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(s)) {
        aclrtUseStreamResInCurrentThread(s);
    }
    return s;
}

template <typename Fn>
inline int enqueue_opcmd(const char* name, aclrtStream s, Fn&& fn) {
    at_npu::native::OpCommand cmd;
    cmd.Name(name);
    cmd.SetCustomHandler([s, f = std::forward<Fn>(fn)]() mutable -> int {
        if (c10_npu::check_dequeue_need_use(s)) {
            aclrtUseStreamResInCurrentThread(s);
        }
        return f(s);
    });
    cmd.Run();
    return 0;
}

}  // namespace

extern "C" {

int opcmd_moe_ffn(
    void* fn_ptr, void** ptrs, int rows, int rank,
    float alpha, float routed_scale, float hc_eps, float hc_rms_eps) {
    if (!fn_ptr || !ptrs) return -1;
    using FnT = int (*)(void**, int, int, float, float, float, float, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 39> p{};
    for (size_t i = 0; i < 39; ++i) p[i] = ptrs[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_moe_ffn", s, [fn, p, rows, rank, alpha, routed_scale, hc_eps, hc_rms_eps](aclrtStream st) mutable -> int {
        return fn(p.data(), rows, rank, alpha, routed_scale, hc_eps, hc_rms_eps, st);
    });
}

int opcmd_draft_ffn(
    void* fn_ptr, void** ptrs, int rows, int rank,
    float alpha, float routed_scale, float hc_eps, float hc_rms_eps, void** wins) {
    if (!fn_ptr || !ptrs || !wins) return -1;
    using FnT = int (*)(void**, int, int, float, float, float, float, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 39> p{};
    for (size_t i = 0; i < 39; ++i) p[i] = ptrs[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_draft_ffn", s, [fn, p, w, rows, rank, alpha, routed_scale, hc_eps, hc_rms_eps](aclrtStream st) mutable -> int {
        return fn(p.data(), rows, rank, alpha, routed_scale, hc_eps, hc_rms_eps, w.data(), st);
    });
}

int opcmd_hc_cube(
    void* fn_ptr, void** args16,
    uint32_t t, uint32_t merge, uint32_t ffn_slots, uint32_t x_is_fp32, uint32_t has_tap,
    float eps, float rms_eps, uint32_t rounds) {
    if (!fn_ptr || !args16) return -1;
    using FnT = int (*)(
        void*, void*, void*, void*, void*, void*, void*, void*,
        void*, void*, void*, void*, void*, void*, void*, void*,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 16> a{};
    for (size_t i = 0; i < 16; ++i) a[i] = args16[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_hc_cube", s, [fn, a, t, merge, ffn_slots, x_is_fp32, has_tap, eps, rms_eps, rounds](aclrtStream st) -> int {
        return fn(
            a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
            a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15],
            t, merge, ffn_slots, x_is_fp32, has_tap, eps, rms_eps, rounds, st);
    });
}

int opcmd_pa_gather_ori(
    void* fn_ptr, void* ori_kv, void* swa_pt, void* pos, void* lut,
    void* ring, void* win_mask, uint32_t max_pages) {
    if (!fn_ptr) return -1;
    using FnT = int (*)(void*, void*, void*, void*, void*, void*, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_pa_gather_ori", s, [=](aclrtStream st) -> int {
        return fn(ori_kv, swa_pt, pos, lut, ring, win_mask, max_pages, st);
    });
}

int opcmd_pa_gather_cmp(
    void* fn_ptr, void* cmp_kv, void* cmp_pt, void* topk, void* topk_len,
    void* lut, void* cp, void* cmp_mask,
    uint32_t rows, uint32_t cmp_page_size, uint32_t max_pages) {
    if (!fn_ptr) return -1;
    using FnT = int (*)(void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_pa_gather_cmp", s, [=](aclrtStream st) -> int {
        return fn(cmp_kv, cmp_pt, topk, topk_len, lut, cp, cmp_mask, rows, cmp_page_size, max_pages, st);
    });
}

int opcmd_pa_scatter_ori(
    void* fn_ptr, void* new_kv, void* swa_loc, void* ori_kv,
    uint32_t rows, uint32_t loc_is_i64, uint64_t total_slots) {
    if (!fn_ptr) return -1;
    using FnT = int (*)(void*, void*, void*, uint32_t, uint32_t, uint64_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_pa_scatter_ori", s, [=](aclrtStream st) -> int {
        return fn(new_kv, swa_loc, ori_kv, rows, loc_is_i64, total_slots, st);
    });
}

int opcmd_attn_hc_pa_comm(
    void* fn_ptr, void** ptrs31, void* pos, void* win_mask, void* cmp_mask,
    uint32_t pos0, uint32_t ncp, uint32_t cp_stride, uint32_t T, uint32_t merge_mode,
    float eps, uint32_t x_is_fp32, float hc_eps, float hc_rms_eps,
    uint32_t hc_rounds, uint32_t stop_stage, uint32_t rank, void** wins8) {
    if (!fn_ptr || !ptrs31 || !wins8) return -1;
    using FnT = int (*)(
        void**, void*, void*, void*,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,
        float, float, uint32_t, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 31> p{};
    for (size_t i = 0; i < 31; ++i) p[i] = ptrs31[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_attn_hc_pa", s, [fn, p, w, pos, win_mask, cmp_mask, pos0, ncp, cp_stride, T, merge_mode, eps, x_is_fp32, hc_eps, hc_rms_eps, hc_rounds, stop_stage, rank](aclrtStream st) mutable -> int {
        return fn(
            p.data(), pos, win_mask, cmp_mask, pos0, ncp, cp_stride, T, merge_mode,
            eps, x_is_fp32, hc_eps, hc_rms_eps, hc_rounds, stop_stage, rank, w.data(), st);
    });
}

int opcmd_attn_pa_comm(
    void* fn_ptr, void** ptrs20,
    uint32_t pos0, uint32_t ncp, uint32_t cp_stride, uint32_t T,
    float eps, uint32_t stop_stage, uint32_t rank, void** wins8) {
    if (!fn_ptr || !ptrs20 || !wins8) return -1;
    using FnT = int (*)(
        void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
        void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
        uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 20> p{};
    for (size_t i = 0; i < 20; ++i) p[i] = ptrs20[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_attn_pa", s, [fn, p, w, pos0, ncp, cp_stride, T, eps, stop_stage, rank](aclrtStream st) mutable -> int {
        return fn(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
            p[10], p[11], p[12], p[13], p[14], p[15], p[16], p[17], p[18], p[19],
            pos0, ncp, cp_stride, T, eps, stop_stage, rank, w.data(), st);
    });
}

int opcmd_draft_attn_pa_comm(
    void* fn_ptr, void** ptrs42, void* pos, void* win_mask,
    uint32_t pos0, uint32_t max_pos, uint32_t rows, uint32_t merge_mode,
    float eps, float hc_eps, float hc_rms_eps, uint32_t hc_rounds,
    uint32_t rank, void** wins8) {
    if (!fn_ptr || !ptrs42 || !wins8) return -1;
    using FnT = int (*)(
        void**, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
        float, float, float, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 42> p{};
    for (size_t i = 0; i < 42; ++i) p[i] = ptrs42[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_draft_attn_pa", s, [fn, p, w, pos, win_mask, pos0, max_pos, rows, merge_mode, eps, hc_eps, hc_rms_eps, hc_rounds, rank](aclrtStream st) mutable -> int {
        return fn(
            p.data(), pos, win_mask, pos0, max_pos, rows, merge_mode,
            eps, hc_eps, hc_rms_eps, hc_rounds, rank, w.data(), st);
    });
}

int opcmd_draft_tail_mte(
    void* fn_ptr, void** ptrs16,
    uint32_t B_in, uint32_t steps, uint32_t ffn_slots, uint32_t x_is_fp32, float eps,
    uint32_t N, uint32_t offset, uint32_t embed_is_fp32,
    uint32_t rank, void** wins8) {
    if (!fn_ptr || !ptrs16 || !wins8) return -1;
    using FnT = int (*)(
        void*, void*, void*, void*, void*, void*,
        void*, void*,
        void*, void*, void*,
        void*, void*,
        void*, void*,
        void*,
        uint32_t, uint32_t, uint32_t, uint32_t, float,
        uint32_t, uint32_t, uint32_t,
        uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 16> p{};
    for (size_t i = 0; i < 16; ++i) p[i] = ptrs16[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_draft_tail", s, [fn, p, w, B_in, steps, ffn_slots, x_is_fp32, eps, N, offset, embed_is_fp32, rank](aclrtStream st) mutable -> int {
        return fn(
            p[0], p[1], p[2], p[3], p[4], p[5],
            p[6], p[7],
            p[8], p[9], p[10],
            p[11], p[12],
            p[13], p[14],
            p[15],
            B_in, steps, ffn_slots, x_is_fp32, eps,
            N, offset, embed_is_fp32,
            rank, w.data(), st);
    });
}

int opcmd_vocab_logits_mx8(
    void* fn_ptr, void* x, void* b_mx, void* sb_mx, void* out, void* ws,
    uint32_t B, uint32_t N, uint32_t D) {
    if (!fn_ptr) return -1;
    using FnT = int (*)(void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_vocab_logits_mx8", s, [=](aclrtStream st) -> int {
        return fn(x, b_mx, sb_mx, out, ws, B, N, D, st);
    });
}

int opcmd_hc_cube_engram(
    void* fn_ptr, void** args17,
    uint32_t t, uint32_t ffn_slots, uint32_t x_is_fp32,
    float eps, float rms_eps, uint32_t rounds) {
    if (!fn_ptr || !args17) return -1;
    using FnT = int (*)(
        void*, void*, void*, void*, void*, void*, void*, void*,
        void*, void*, void*, void*, void*, void*, void*, void*, void*,
        uint32_t, uint32_t, uint32_t, float, float, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 17> a{};
    for (size_t i = 0; i < 17; ++i) a[i] = args17[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_hc_cube_engram", s, [fn, a, t, ffn_slots, x_is_fp32, eps, rms_eps, rounds](aclrtStream st) -> int {
        return fn(
            a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
            a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16],
            t, ffn_slots, x_is_fp32, eps, rms_eps, rounds, st);
    });
}

int opcmd_engram_sgl_mte(
    void* fn_ptr, void** ptrs11, uint32_t rows, uint32_t rank, void** wins8) {
    if (!fn_ptr || !ptrs11 || !wins8) return -1;
    using FnT = int (*)(
        void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
        uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 11> p{};
    for (size_t i = 0; i < 11; ++i) p[i] = ptrs11[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_engram_sgl_mte", s, [fn, p, w, rows, rank](aclrtStream st) mutable -> int {
        return fn(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10],
            rows, rank, w.data(), st);
    });
}

int opcmd_engram_sgl_hash_mte(
    void* fn_ptr, void** ptrs18,
    uint32_t rows, uint32_t rank,
    int64_t pad_id, int64_t image_token_id, int64_t mm_pad_shift,
    uint32_t vocab_size, uint32_t flags, void** wins8) {
    if (!fn_ptr || !ptrs18 || !wins8) return -1;
    using FnT = int (*)(
        void**, uint32_t, uint32_t, int64_t, int64_t, int64_t, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 18> p{};
    for (size_t i = 0; i < 18; ++i) p[i] = ptrs18[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_engram_sgl_hash_mte", s, [fn, p, w, rows, rank, pad_id, image_token_id, mm_pad_shift, vocab_size, flags](aclrtStream st) mutable -> int {
        return fn(
            p.data(), rows, rank, pad_id, image_token_id, mm_pad_shift, vocab_size, flags, w.data(), st);
    });
}

int opcmd_comm_sharded_embed(
    void* fn_ptr, void* out_bf16, void* ids_i64, void* shard_embed_bf16,
    uint32_t num_tokens, uint32_t rows_per_rank, uint32_t dim, uint32_t rank, void** wins8) {
    if (!fn_ptr || !wins8) return -1;
    using FnT = int (*)(void*, const int64_t*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_comm_sharded_embed", s, [fn, out_bf16, ids_i64, shard_embed_bf16, num_tokens, rows_per_rank, dim, rank, w](aclrtStream st) mutable -> int {
        return fn(
            out_bf16, reinterpret_cast<const int64_t*>(ids_i64), shard_embed_bf16,
            num_tokens, rows_per_rank, dim, rank, w.data(), st);
    });
}

int opcmd_head_input(
    void* fn_ptr, void* h, void* x, void* post, void* comb, void* pre, void* norm,
    void* out, void* tmp_ssq, uint32_t B, uint32_t ffn_slots, uint32_t x_is_fp32, float eps) {
    if (!fn_ptr) return -1;
    using FnT = int (*)(void*, void*, void*, void*, void*, void*, void*, void*,
                        uint32_t, uint32_t, uint32_t, float, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_head_input", s, [=](aclrtStream st) -> int {
        return fn(h, x, post, comb, pre, norm, out, tmp_ssq, B, ffn_slots, x_is_fp32, eps, st);
    });
}

int opcmd_indexed_q_prologue(
    void* fn_ptr, void** ptrs27,
    uint32_t T, uint32_t merge_mode, uint32_t x_is_fp32,
    float eps, float hc_eps, float hc_rms_eps, uint32_t hc_rounds, float hw_scale) {
    if (!fn_ptr || !ptrs27) return -1;
    using FnT = int (*)(void**, uint32_t, uint32_t, uint32_t, float, float, float, uint32_t, float, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 27> p{};
    for (size_t i = 0; i < 27; ++i) p[i] = ptrs27[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_idx_q_prolog", s, [fn, p, T, merge_mode, x_is_fp32, eps, hc_eps, hc_rms_eps, hc_rounds, hw_scale](aclrtStream st) mutable -> int {
        return fn(p.data(), T, merge_mode, x_is_fp32, eps, hc_eps, hc_rms_eps, hc_rounds, hw_scale, st);
    });
}

int opcmd_seed_sgl_mx8(
    void* fn_ptr, void** ptrs20,
    uint32_t T, float eps_main, float eps_kv, uint64_t max_slots) {
    if (!fn_ptr || !ptrs20) return -1;
    using FnT = int (*)(void**, uint32_t, float, float, uint64_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 20> p{};
    for (size_t i = 0; i < 20; ++i) p[i] = ptrs20[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_seed_sgl_mx8", s, [fn, p, T, eps_main, eps_kv, max_slots](aclrtStream st) mutable -> int {
        return fn(p.data(), T, eps_main, eps_kv, max_slots, st);
    });
}

int opcmd_vocab_top1_mx8(
    void* fn_ptr, void* x, void* b_mx, void* sb_mx, void* w_bf16, void* out, void* ws,
    uint32_t B, uint32_t N, uint32_t D, uint32_t offset) {
    if (!fn_ptr) return -1;
    using FnT = int (*)(void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_vocab_top1_mx8", s, [=](aclrtStream st) -> int {
        return fn(x, b_mx, sb_mx, w_bf16, out, ws, B, N, D, offset, st);
    });
}

int opcmd_vocab_top1_mx4(
    void* fn_ptr, void* x, void* b_mx4, void* w_bf16, void* out, void* ws,
    uint32_t B, uint32_t N, uint32_t D, uint32_t offset) {
    if (!fn_ptr) return -1;
    using FnT = int (*)(void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_vocab_top1_mx4", s, [=](aclrtStream st) -> int {
        return fn(x, b_mx4, w_bf16, out, ws, B, N, D, offset, st);
    });
}

int opcmd_draft_attn_pa_ori_comm(
    void* fn_ptr, void** ptrs45, void* pos, void* win_mask, uint32_t max_pages,
    uint32_t pos0, uint32_t max_pos, uint32_t rows, uint32_t merge_mode,
    float eps, float hc_eps, float hc_rms_eps, uint32_t hc_rounds,
    uint32_t rank, void** wins8) {
    if (!fn_ptr || !ptrs45 || !wins8) return -1;
    using FnT = int (*)(
        void**, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
        float, float, float, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 45> p{};
    for (size_t i = 0; i < 45; ++i) p[i] = ptrs45[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_draft_attn_pa_ori", s, [fn, p, w, pos, win_mask, max_pages, pos0, max_pos, rows, merge_mode, eps, hc_eps, hc_rms_eps, hc_rounds, rank](aclrtStream st) mutable -> int {
        return fn(
            p.data(), pos, win_mask, max_pages, pos0, max_pos, rows, merge_mode,
            eps, hc_eps, hc_rms_eps, hc_rounds, rank, w.data(), st);
    });
}

int opcmd_comm_allgather_pick(
    void* fn_ptr, void* out_token, void* pair_src, void* opt_dst_pairs,
    uint32_t B, uint32_t rank, void** wins8) {
    if (!fn_ptr || !wins8) return -1;
    using FnT = int (*)(void*, const void*, void*, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_comm_ag_pick", s, [fn, out_token, pair_src, opt_dst_pairs, B, rank, w](aclrtStream st) mutable -> int {
        return fn(out_token, pair_src, opt_dst_pairs, B, rank, w.data(), st);
    });
}

int opcmd_attn_hc_pa_ori_comm(
    void* fn_ptr, void** ptrs35, void* pos, void* win_mask, void* cmp_mask,
    uint32_t pa_max_pages_flags, uint64_t pa_max_slots,
    uint32_t pos0, uint32_t ncp, uint32_t cp_stride, uint32_t T, uint32_t merge_mode,
    float eps, uint32_t x_is_fp32, float hc_eps, float hc_rms_eps,
    uint32_t hc_rounds, uint32_t stop_stage, uint32_t rank, void** wins8) {
    if (!fn_ptr || !ptrs35 || !wins8) return -1;
    using FnT = int (*)(
        void**, void*, void*, void*, uint32_t, uint64_t,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,
        float, float, uint32_t, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 35> p{};
    for (size_t i = 0; i < 35; ++i) p[i] = ptrs35[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_attn_hc_pa_ori", s, [fn, p, w, pos, win_mask, cmp_mask, pa_max_pages_flags, pa_max_slots, pos0, ncp, cp_stride, T, merge_mode, eps, x_is_fp32, hc_eps, hc_rms_eps, hc_rounds, stop_stage, rank](aclrtStream st) mutable -> int {
        return fn(
            p.data(), pos, win_mask, cmp_mask, pa_max_pages_flags, pa_max_slots,
            pos0, ncp, cp_stride, T, merge_mode,
            eps, x_is_fp32, hc_eps, hc_rms_eps, hc_rounds, stop_stage, rank, w.data(), st);
    });
}

int opcmd_attn_pa_ori_comm(
    void* fn_ptr, void** ptrs24, uint32_t pa_max_pages_flags, uint64_t pa_max_slots,
    uint32_t pos0, uint32_t ncp, uint32_t cp_stride, uint32_t T,
    float eps, uint32_t stop_stage, uint32_t rank, void** wins8) {
    if (!fn_ptr || !ptrs24 || !wins8) return -1;
    using FnT = int (*)(
        void**, uint32_t, uint64_t,
        uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 24> p{};
    for (size_t i = 0; i < 24; ++i) p[i] = ptrs24[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_attn_pa_ori", s, [fn, p, w, pa_max_pages_flags, pa_max_slots, pos0, ncp, cp_stride, T, eps, stop_stage, rank](aclrtStream st) mutable -> int {
        return fn(
            p.data(), pa_max_pages_flags, pa_max_slots,
            pos0, ncp, cp_stride, T, eps, stop_stage, rank, w.data(), st);
    });
}

int opcmd_attn_pa_ori_cmp_comm(
    void* fn_ptr, void** ptrs29, uint32_t pa_max_pages_flags, uint64_t pa_max_slots, uint32_t pa_cmp_page_max,
    uint32_t pos0, uint32_t ncp, uint32_t cp_stride, uint32_t T,
    float eps, uint32_t stop_stage, uint32_t rank, void** wins8) {
    if (!fn_ptr || !ptrs29 || !wins8) return -1;
    using FnT = int (*)(
        void**, uint32_t, uint64_t, uint32_t,
        uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 29> p{};
    for (size_t i = 0; i < 29; ++i) p[i] = ptrs29[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_attn_pa_ori_cmp", s, [fn, p, w, pa_max_pages_flags, pa_max_slots, pa_cmp_page_max, pos0, ncp, cp_stride, T, eps, stop_stage, rank](aclrtStream st) mutable -> int {
        return fn(
            p.data(), pa_max_pages_flags, pa_max_slots, pa_cmp_page_max,
            pos0, ncp, cp_stride, T, eps, stop_stage, rank, w.data(), st);
    });
}

int opcmd_pa_opt41_verify_in_graph_meta(
    void* fn_ptr, void** ptrs18,
    uint32_t T, uint32_t cap_c2, uint32_t page_size, uint32_t max_pages,
    uint32_t index_topk, uint32_t cand_step, uint32_t cand_topk_blocks, uint32_t dtype_flags) {
    if (!fn_ptr || !ptrs18) return -1;
    using FnT = int (*)(
        void**, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 18> p{};
    for (size_t i = 0; i < 18; ++i) p[i] = ptrs18[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_opt41_vmeta", s, [fn, p, T, cap_c2, page_size, max_pages, index_topk, cand_step, cand_topk_blocks, dtype_flags](aclrtStream st) mutable -> int {
        return fn(
            p.data(), T, cap_c2, page_size, max_pages, index_topk, cand_step, cand_topk_blocks, dtype_flags, st);
    });
}

int opcmd_pa_opt41_replay_meta(
    void* fn_ptr, void** ptrs14,
    uint32_t req_stride, uint32_t page_size, uint32_t max_seq_pages_packed,
    uint32_t map_len, uint32_t n_loc,
    int32_t final_len_val, int32_t live_len_val, int32_t seqused_val, int32_t mask_val,
    uint32_t counts_packed, uint32_t dtype_flags) {
    if (!fn_ptr || !ptrs14) return -1;
    using FnT = int (*)(
        void**, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
        int32_t, int32_t, int32_t, int32_t, uint32_t, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 14> p{};
    for (size_t i = 0; i < 14; ++i) p[i] = ptrs14[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_opt41_meta", s, [fn, p, req_stride, page_size, max_seq_pages_packed, map_len, n_loc, final_len_val, live_len_val, seqused_val, mask_val, counts_packed, dtype_flags](aclrtStream st) mutable -> int {
        return fn(
            p.data(), req_stride, page_size, max_seq_pages_packed, map_len, n_loc,
            final_len_val, live_len_val, seqused_val, mask_val, counts_packed, dtype_flags, st);
    });
}

int opcmd_pa_opt41_replay_meta_batch(
    void* fn_ptr, void** ptrs14,
    uint32_t bs, uint32_t req_stride, uint32_t bt_stride, uint32_t page_size,
    uint32_t max_seq_pages_packed, uint32_t map_len, uint32_t n_loc_packed,
    uint32_t n_tok, uint32_t dtype_flags) {
    if (!fn_ptr || !ptrs14) return -1;
    using FnT = int (*)(
        void**, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, uint32_t, uint32_t, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 14> p{};
    for (size_t i = 0; i < 14; ++i) p[i] = ptrs14[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_opt41_meta_bs", s, [fn, p, bs, req_stride, bt_stride, page_size, max_seq_pages_packed, map_len, n_loc_packed, n_tok, dtype_flags](aclrtStream st) mutable -> int {
        return fn(
            p.data(), bs, req_stride, bt_stride, page_size, max_seq_pages_packed,
            map_len, n_loc_packed, n_tok, dtype_flags, st);
    });
}

int opcmd_moe_ffn_mb(
    void* fn_ptr, void** ptrs26,
    uint32_t rows, uint32_t rank, uint32_t flags,
    float temp, float scale, float eps, float rms, void** wins8) {
    if (!fn_ptr || !ptrs26 || !wins8) return -1;
    using FnT = int (*)(void**, uint32_t, uint32_t, uint32_t, float, float, float, float, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 27> p{};
    const size_t np = (flags & (1u << 4)) ? 27u : 26u;
    for (size_t i = 0; i < np; ++i) p[i] = ptrs26[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("tpot41_moe_mb", s, [fn, p, w, rows, rank, flags, temp, scale, eps, rms](aclrtStream st) mutable -> int {
        return fn(p.data(), rows, rank, flags, temp, scale, eps, rms, w.data(), st);
    });
}

int opcmd_attn_normal_mb(
    void* fn_ptr, void** ptrs25,
    uint32_t bs, uint32_t n_tok,
    uint32_t swa_pt_stride, uint32_t swa_max_pages, uint64_t max_ori_slots,
    uint32_t ncp, uint32_t cmp_page_size, uint32_t cmp_pt_stride, uint32_t cmp_max_pages,
    float eps, uint32_t rank, uint32_t flags, void** wins8) {
    if (!fn_ptr || !ptrs25) return -1;
    using FnT = int (*)(
        void**, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t,
        uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 31> p{};
    const size_t np = (flags & (1u << 7)) ? 31u : 25u;
    for (size_t i = 0; i < np; ++i) p[i] = ptrs25[i];
    const bool has_w = (wins8 != nullptr);
    std::array<void*, 8> w{};
    if (has_w) {
        for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    }
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd(
        "tpot41_attn_mb", s,
        [fn, p, w, has_w, bs, n_tok, swa_pt_stride, swa_max_pages, max_ori_slots,
         ncp, cmp_page_size, cmp_pt_stride, cmp_max_pages, eps, rank, flags](aclrtStream st) mutable -> int {
            return fn(
                p.data(), bs, n_tok, swa_pt_stride, swa_max_pages, max_ori_slots,
                ncp, cmp_page_size, cmp_pt_stride, cmp_max_pages, eps, rank, flags,
                has_w ? w.data() : nullptr, st);
        });
}

int opcmd_attn_normal_mb_hc(
    void* fn_ptr, void** ptrs34,
    uint32_t bs, uint32_t n_tok,
    uint32_t swa_pt_stride, uint32_t swa_max_pages, uint64_t max_ori_slots,
    uint32_t ncp, uint32_t cmp_page_size, uint32_t cmp_pt_stride, uint32_t cmp_max_pages,
    float eps, float hc_eps, float hc_rms_eps, uint32_t hc_rounds,
    uint32_t rank, uint32_t flags, void** wins8) {
    if (!fn_ptr || !ptrs34) return -1;
    using FnT = int (*)(
        void**, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t,
        uint32_t, uint32_t, uint32_t, uint32_t, float, float, float, uint32_t,
        uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 36> p{};
    const size_t np = (flags & (1u << 7)) ? 36u : 34u;
    for (size_t i = 0; i < np; ++i) p[i] = ptrs34[i];
    const bool has_w = (wins8 != nullptr);
    std::array<void*, 8> w{};
    if (has_w) {
        for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    }
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd(
        "tpot41_attn_mb_hc", s,
        [fn, p, w, has_w, bs, n_tok, swa_pt_stride, swa_max_pages, max_ori_slots,
         ncp, cmp_page_size, cmp_pt_stride, cmp_max_pages,
         eps, hc_eps, hc_rms_eps, hc_rounds, rank, flags](aclrtStream st) mutable -> int {
            return fn(
                p.data(), bs, n_tok, swa_pt_stride, swa_max_pages, max_ori_slots,
                ncp, cmp_page_size, cmp_pt_stride, cmp_max_pages,
                eps, hc_eps, hc_rms_eps, hc_rounds, rank, flags,
                has_w ? w.data() : nullptr, st);
        });
}

int opcmd_indexed_q_prologue_mb(
    void* fn_ptr, void** ptrs22,
    uint32_t T, uint32_t with_hc,
    float eps, float hc_eps, float hc_rms_eps, uint32_t hc_rounds, float hw_scale) {
    if (!fn_ptr || !ptrs22) return -1;
    using FnT = int (*)(void**, uint32_t, uint32_t, float, float, float, uint32_t, float, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 22> p{};
    for (size_t i = 0; i < 22; ++i) p[i] = ptrs22[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd(
        "tpot41_idx_q_mb", s,
        [fn, p, T, with_hc, eps, hc_eps, hc_rms_eps, hc_rounds, hw_scale](aclrtStream st) mutable -> int {
            return fn(p.data(), T, with_hc, eps, hc_eps, hc_rms_eps, hc_rounds, hw_scale, st);
        });
}

int opcmd_pa_assign_extend_uniform(
    void* fn_ptr, void** ptrs7,
    uint32_t bs, uint32_t width, uint32_t pool_len, uint32_t anchor_stride, uint32_t dtype_flags) {
    if (!fn_ptr || !ptrs7) return -1;
    using FnT = int (*)(void**, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 9> p{};
    const size_t np = (dtype_flags & (1u << 7)) ? 9u : 7u;
    for (size_t i = 0; i < np; ++i) p[i] = ptrs7[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd(
        "tpot41_assign_ext", s,
        [fn, p, bs, width, pool_len, anchor_stride, dtype_flags](aclrtStream st) mutable -> int {
            return fn(p.data(), bs, width, pool_len, anchor_stride, dtype_flags, st);
        });
}

int opcmd_comm_sharded_embed_mte64(
    void* fn_ptr, void* out_bf16, void* ids, void* w_local_bf16,
    uint32_t n_tokens, uint32_t rows_per_rank, uint32_t repeat_rows, uint32_t id_is_i32,
    uint32_t rank, void** wins8) {
    if (!fn_ptr || !wins8) return -1;
    using FnT = int (*)(void*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd(
        "tpot41_embed_mte64", s,
        [fn, out_bf16, ids, w_local_bf16, n_tokens, rows_per_rank, repeat_rows, id_is_i32, rank, w](aclrtStream st) mutable -> int {
            return fn(out_bf16, ids, w_local_bf16, n_tokens, rows_per_rank, repeat_rows, id_is_i32, rank, w.data(), st);
        });
}

int opcmd_vocab_top1_mx4_mb_mte(
    void* fn_ptr, void** ptrs9, float eps,
    uint32_t B, uint32_t N, uint32_t D, uint32_t offset, uint32_t rank, void** wins8) {
    if (!fn_ptr || !ptrs9 || !wins8) return -1;
    using FnT = int (*)(
        void*, void*, void*, void*, float,
        void*, void*,
        void*, void*, void*,
        uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 9> p{};
    for (size_t i = 0; i < 9; ++i) p[i] = ptrs9[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd(
        "tpot41_vocab_mx4_mb_mte", s,
        [fn, p, w, eps, B, N, D, offset, rank](aclrtStream st) mutable -> int {
            return fn(
                p[0], p[1], p[2], p[3], eps,
                p[4], p[5],
                p[6], p[7], p[8],
                B, N, D, offset, rank, w.data(), st);
        });
}

int opcmd_pa_batch_small_copy(
    void* fn_ptr, void** dsts, void** srcs, const uint32_t* nbytes_arr, uint32_t count) {
    if (!fn_ptr || !dsts || !srcs || !nbytes_arr || count == 0u || count > 16u) return -1;
    using FnT = int (*)(void**, void**, const uint32_t*, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 16> d{};
    std::array<void*, 16> s_arr{};
    std::array<uint32_t, 16> nb{};
    for (uint32_t i = 0; i < count; ++i) {
        d[i] = dsts[i];
        s_arr[i] = srcs[i];
        nb[i] = nbytes_arr[i];
    }
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd(
        "tpot41_small_copy", s,
        [fn, d, s_arr, nb, count](aclrtStream st) mutable -> int {
            return fn(d.data(), s_arr.data(), nb.data(), count, st);
        });
}

int opcmd_pa_dspark_static_epilogue(
    void* fn_ptr, void** ptrs20,
    uint32_t bs, uint32_t hist_stride, uint32_t hist_width, uint32_t map_len, uint32_t dtype_flags) {
    if (!fn_ptr || !ptrs20) return -1;
    using FnT = int (*)(void**, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 20> p{};
    for (size_t i = 0; i < 20; ++i) p[i] = ptrs20[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd(
        "tpot41_static_epi", s,
        [fn, p, bs, hist_stride, hist_width, map_len, dtype_flags](aclrtStream st) mutable -> int {
            return fn(p.data(), bs, hist_stride, hist_width, map_len, dtype_flags, st);
        });
}

int opcmd_low_ratio_k_epilogue_mb(
    void* fn_ptr, void** ptrs11,
    uint32_t t_cmp, uint32_t max_cmp_slots, uint32_t max_idx_slots,
    float kv_eps, float k_norm_eps, uint32_t flags) {
    if (!fn_ptr || !ptrs11) return -1;
    using FnT = int (*)(void**, uint32_t, uint32_t, uint32_t, float, float, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 11> p{};
    for (size_t i = 0; i < 11; ++i) p[i] = ptrs11[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd(
        "tpot41_lr_k_epi", s,
        [fn, p, t_cmp, max_cmp_slots, max_idx_slots, kv_eps, k_norm_eps, flags](aclrtStream st) mutable -> int {
            return fn(p.data(), t_cmp, max_cmp_slots, max_idx_slots, kv_eps, k_norm_eps, flags, st);
        });
}

int opcmd_draft_tail_mx4_mb(
    void* fn_ptr, void** ptrs14,
    uint32_t B_flags, uint32_t N, uint32_t offset, float eps, uint32_t rank, void** wins8) {
    if (!fn_ptr || !ptrs14) return -1;
    using FnT = int (*)(void**, uint32_t, uint32_t, uint32_t, float, uint32_t, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 14> p{};
    for (size_t i = 0; i < 14; ++i) p[i] = ptrs14[i];
    const bool has_w = (wins8 != nullptr);
    std::array<void*, 8> w{};
    if (has_w) {
        for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    }
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd(
        "tpot41_draft_tail_mx4", s,
        [fn, p, w, has_w, B_flags, N, offset, eps, rank](aclrtStream st) mutable -> int {
            return fn(p.data(), B_flags, N, offset, eps, rank, has_w ? w.data() : nullptr, st);
        });
}

}  // extern "C"
