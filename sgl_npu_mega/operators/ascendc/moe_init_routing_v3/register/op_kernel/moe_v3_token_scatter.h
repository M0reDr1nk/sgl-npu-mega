#ifndef MOE_V3_TOKEN_SCATTER_H
#define MOE_V3_TOKEN_SCATTER_H

namespace MoeInitRoutingV3 {

// Upper bound of the fixed destination array below. It is a *capacity* bound, not
// a shape assumption: the gate rejects k > MOE_V3_MAX_TOPK so a larger topK can
// never walk off the stack array.
constexpr int32_t MOE_V3_MAX_TOPK = 8;

template <typename T, typename U, bool CLAMP_AMAX>
__aicore__ inline void MoeGatherOutMxfp8Quant<T, U, CLAMP_AMAX>::ProcessTokenScatter(
    GM_ADDR inverseMap)
{
    // Scalar GM reads need MTE2->S visibility after the producer (moe_sort) store;
    // match CopyExpandedXandMXQuant's SetWaitFlag before reading indices.
    SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);

    // Structural gate - deliberately free of shape literals.
    //
    // This path is valid for ANY n and ANY cols:
    //   * n only drives the loop trip count (`token += needCoreNum_`) and the
    //     inverse-map length (n*k words);
    //   * cols only drives colLoops_ / the per-block offsets, which are computed
    //     from the tiling and are byte-for-byte the same expressions the generic
    //     CopyOut uses.
    // What it DOES need:
    //   * k inside the destination-array capacity (k == 1 is legal but stays on
    //     Process() ON PURPOSE: with topK 1 there is no replicated-row redundancy
    //     to eliminate - the generic path already reads each row once - so the
    //     scatter indirection would only add cost);
    //   * no drop/pad, i.e. the k destinations tile all n*k output rows exactly
    //     once (expertTotalCount == n*k is the tiling-independent statement of
    //     that, and it is also what makes the "same token => same bytes" shortcut
    //     legal). dropPadMode is belt-and-braces: today's tiling never writes it
    //     (the struct default 0 survives), the check guards the day it does;
    //   * a usable tiling (at least one core and one column block).
    // The previous gate pinned `n==64 && k==8 && cols==6144`: those are the BS8
    // values this path was first validated on, not properties of the algorithm.
    // They silently pushed BS16 (n=128) back onto the generic gather path, which
    // re-reads and re-quantizes every token k times.
    if (k_ < 2 || k_ > MOE_V3_MAX_TOPK || dropPadMode_ != 0 || needCoreNum_ <= 0 ||
        colLoops_ <= 0 || perLoopCols_ <= 0 ||
        expertTotalCountGm_.GetValue(0) != n_ * k_) {
        Process();
        return;
    }
    if (blockIdx_ >= needCoreNum_) {
        return;
    }
    GlobalTensor<int32_t> tokenToDst;
    tokenToDst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(inverseMap), n_ * k_);

    // ---- Validation pass: scan this lane's whole token slice BEFORE writing. ----
    // A dropped/padded routing can carry the INVALID_ROW_INDEX sentinel (-1), and a
    // mis-wired input can carry anything; either turns `dst * cols_` into a negative
    // or wild GM offset. Discovering a bad entry only mid-loop would be worse than
    // useless: the rows already scattered came from the (corrupt) map while the
    // Process() fallback reads a DIFFERENT view of the routing (workspace segment
    // 1), so the two would race to write different bytes into the same dst row.
    // Validate everything first, fall back clean, write only if the whole slice
    // checks out. The extra pass costs k*n/needCoreNum_ scalar reads per lane -
    // noise next to the per-token payload copies.
    for (int64_t token = blockIdx_; token < n_; token += needCoreNum_) {
        for (int64_t expert = 0; expert < k_; ++expert) {
            // K-major inverse map written by moe_sort:
            //   inverse[slot * n + token] = dst_row,  slot in [0, k)
            // `expert` here is the SLOT ordinal, never a global expert id.
            const int32_t dst = tokenToDst.GetValue(expert * n_ + token);
            if (dst < 0 || dst >= n_ * k_) {
                Process();
                return;
            }
        }
    }

    for (int64_t token = blockIdx_; token < n_; token += needCoreNum_) {
        int32_t destinations[MOE_V3_MAX_TOPK];
        for (int64_t expert = 0; expert < k_; ++expert) {
            destinations[expert] = tokenToDst.GetValue(expert * n_ + token);
        }
        for (int64_t col = 0; col < colLoops_; ++col) {
            const int64_t loopCols = col + 1 == colLoops_ ? lastLoopCols_ : perLoopCols_;
            const uint32_t loopScaleCols = col + 1 == colLoops_ ?
                lastLoopScaleCols_ : perLoopScaleCols_;
            const uint32_t validScaleCols = col + 1 == colLoops_ ?
                lastLoopValidScaleCols_ : perLoopScaleCols_;
            CopyIn(token, col, loopCols);
            Compute(loopCols, loopScaleCols, validScaleCols);
            LocalTensor<uint8_t> scales = mxScaleOutQueue_.DeQue<uint8_t>();
            LocalTensor<uint8_t> quant = xQuantOutQueue_.DeQue<uint8_t>();
            DataCopyExtParams dataParams = {
                1, static_cast<uint32_t>(loopCols), 0, 0, 0};
            DataCopyExtParams scaleParams = {1, loopScaleCols, 0, 0, 0};
            for (int64_t expert = 0; expert < k_; ++expert) {
                const int64_t dst = destinations[expert];
                DataCopyPad<uint8_t>(
                    expandedXOutGm_[dst * cols_ + col * perLoopCols_], quant, dataParams);
                DataCopyPad<uint8_t>(
                    expandedScaleOutGm_[dst * scaleCols_ + col * perLoopScaleCols_],
                    scales, scaleParams);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            xQuantOutQueue_.FreeTensor(quant);
            mxScaleOutQueue_.FreeTensor(scales);
        }
    }
}

}

#endif
