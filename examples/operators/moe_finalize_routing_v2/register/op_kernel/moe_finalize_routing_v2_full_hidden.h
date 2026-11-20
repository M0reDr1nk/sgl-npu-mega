#ifndef MOE_FINALIZE_ROUTING_V2_FULL_HIDDEN_H
#define MOE_FINALIZE_ROUTING_V2_FULL_HIDDEN_H

// Full-hidden ("one pass over H") tiling override for the generic BF16 CutH
// kernel.
//
// Why this exists: the host tiling is fed `ubSize = 16 * 1024`
// (register_moe_finalize_routing_v2.cpp), a porting artifact -- the real A5 UB
// is 192 KiB. With a 16 KiB budget CutH() always slices H into
// hSliceNum + 1 == 8 chunks, and every chunk iteration pays its own 8-11
// un-overlapped cold-GM round trips because all queues are depth 1. That made
// the operator latency-bound: at M = bs * mtp = 128 each lane ran 16 serial
// slice iterations of ~1.6 KB DMAs.
//
// This override re-points the already computed tiling at a single full-H pass
// per token. The kernel body already supports hSliceNum == 0, and the UB demand
// (H * 20 B + 64 B) is independent of M: the buffers are sized from
// normalCoreHandleNumPerLoop, which CutH pins to 1.
//
// Acceptance conditions, in the order they matter:
//
//   * shape family -- BF16 activations with fp32 scales, K == 8, no bias, no
//     skip2, skip1 present, dropPadMode 0, dropPad disabled, round-routed
//     before skip, tilingKey 20033. The tilingKey matters twice: 20033 selects
//     the CutH kernel whose ScaleT is the *scales* dtype, whereas the ALL_BIAS
//     kernel types scales as the activation dtype and would silently misread
//     GLM's fp32 scales.
//
//   * row domain -- nHParallelMode == 0, which on A5 means M >= totalCoreNum.
//     Below that crossover the sliced schedule spreads (token, H-slice) tasks
//     over every lane; a full-H pass assigns one lane per token and would use
//     only M of the lanes, i.e. it is strictly worse for small decode batches
//     (BS1: M = 8 of 64 lanes). Also M > 0: CalcTilingData() divides by
//     normalCoreHandleNum, which is 0 when M is 0.
//
//   * UB -- H * 20 B + 64 B must fit the real UB. H == 6144 needs 122 944 B of
//     192 KiB (bounds pinned by tests/unit/test_moe_finalize_full_hidden.cpp).
//
// The M condition is deliberately a lower bound (M >= totalCoreNum), not a
// whitelist of exact row counts: the code paths below are generic in M
// (ceil/div partition plus tail-core remainder), so any M >= totalCoreNum is
// valid, and BOTH the BS8/MTP8 (64) and BS16/MTP8 (128) decode shapes take it.
__aicore__ inline bool ConfigureMoeFinalizeFullHidden(
    TileOps::MoeFinalizeRoutingV2TilingData &tiling)
{
    // 12 B per hidden element for the fixed double-buffered input/cast pair
    // plus 8 B per element per in-flight row; 64 B for the scales/expert queues.
    constexpr int64_t kUbBytesPerHiddenElem = 20;
    constexpr int64_t kUbQueueBytes = 64;
    constexpr int64_t kUbBudgetBytes = 192 * 1024;

    if (tiling.totalRowNum <= 0 ||
        tiling.totalCoreNum <= 0 ||
        tiling.totalRowNum < tiling.totalCoreNum ||
        tiling.nHParallelMode != 0 ||
        tiling.H <= 0 ||
        tiling.H * kUbBytesPerHiddenElem + kUbQueueBytes > kUbBudgetBytes ||
        tiling.H != 6144 || tiling.K != 8 ||
        tiling.tilingKey != TileOps::DTYPE_BF16_CUTH_V2_WITHOUT_BIAS ||
        tiling.roundRoutedBeforeSkip != 1 ||
        tiling.skip1IsNull != 0 || tiling.skip2IsNull != 1 ||
        tiling.biasRowNum != 0 || tiling.dropPadMode != 0 ||
        tiling.scalesIsNull != 0 ||
        tiling.scalesDataType != static_cast<int64_t>(TileOps::DataType::FLOAT)) {
        return false;
    }
    tiling.normalH = tiling.H;
    tiling.unnormalH = tiling.H;
    tiling.hSliceNum = 0;
    tiling.normalCoreLoopNum = tiling.normalCoreHandleNum;
    tiling.tailCoreLoopNum = tiling.tailCoreHandleNum;
    // The kernel sizes every UB buffer from the *PerLoop fields, so pin them to
    // one row. Today CutH always yields 1, but this override must stay UB-safe
    // even if the host ubSize is corrected later and LoadBiasAndCalcTiling takes
    // over with normalCoreHandleNumPerLoop == 2 (which would double the buffers
    // to ~245 KB and overflow the 192 KiB UB).
    tiling.normalCoreHandleNumPerLoop = 1;
    tiling.normalCoreHandleNumTailLoop = 1;
    tiling.tailCoreHandleNumPerLoop = 1;
    tiling.tailCoreHandleNumTailLoop = 1;
    return true;
}

#endif
