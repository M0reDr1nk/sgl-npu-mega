#include "register_matmulA5_fp8_2d.h"
#include "../../common/matmul_dispatch_tiling.h"

#include <algorithm>
#include <iostream>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

using namespace blade;

static blade::SchemaBuilder defineMatmulFP8TransBSchema() {
    using namespace blade;
    auto op = schemaBuilder("Ascend950_fp8_mx_matmul").inputs("A", "B", "scaleA", "scaleB").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 0)}).dtype(DType::BF16);
    op.coarse();
    // todo, due to reshape
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::dim("n"), axismap::all()});
    op.inlineSync();
    return op;
}

namespace {
// Bisection round 4: the network is green again with the old clamp (round 2)
// plus EXP-4/5 restored (round 3). Now re-apply the round-UP full-set clamp
// while keeping the (green) Python tc values. This flips exactly 3 tilings
// vs green: gate_up 128/32t -> 256/16t, N=512 64/8t -> 32/16t, N=3072
// 128/24t -> 96/32t. down/o_proj keep TN=64/96t (tc=96 maps to 64 under
// both clamps), so this round tests whether any of those 3 tilings is broken.
// GREEN -> the only broken tiling was down TN=192/32t (K=256/1536).
// RED   -> culprit is among the 3 flipped; next rounds flip tc per-op.
int64_t clampToSupportedTN(int64_t tn, const int64_t *supported, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        if (tn <= supported[i]) {
            return supported[i];
        }
    }
    return supported[count - 1];
}

// Exact-match TN branches in tiled_matmulA5_fp8_transB_matmul_impl
// (op_kernel/matmulA5_fp8_2d.cpp).
const int64_t kFp82dSupportedTN[] = {16, 24, 32, 48, 64, 96, 128, 192, 256, 384};
} // namespace

static std::vector<blade::TileSize> MatmulFP8TransBTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[0];
    tilingData.K = ctx.inputs[1].shape[1];

    int align_n = 32;
    int num_cores = ctx.attrs.get<int64_t>("tile_count", 32);
    if (tilingData.N <= align_n * num_cores * 2) {
        align_n = 16;
    }

    if (tilingData.M <= 16) {
        int tn = (tilingData.N + num_cores - 1) / num_cores;
        tn = (tn + align_n - 1) / align_n * align_n;
        if (tn < align_n) {
            tn = align_n;
        }
        tilingData.TM = tilingData.M;
        tilingData.TN = tn;
    } else {
        tilingData.TM = 16;
        int mTiles = tilingData.M / tilingData.TM;
        if (mTiles > num_cores) {
            mTiles = num_cores;
            tilingData.TM = (tilingData.M + mTiles - 1) / mTiles;
        }
        int nTiles = num_cores / mTiles;
        int tn = (tilingData.N + nTiles - 1) / nTiles;
        tn = (tn + align_n - 1) / align_n * align_n;
        if (tn < align_n) {
            tn = align_n;
        }
        tilingData.TN = tn;
    }
    tilingData.TN = clampToSupportedTN(
        tilingData.TN, kFp82dSupportedTN, sizeof(kFp82dSupportedTN) / sizeof(kFp82dSupportedTN[0]));
    tilingData.TN = std::min(tilingData.TN, tilingData.N);
    tilingData.TM = std::min(tilingData.TM, tilingData.M);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    uint64_t hostTiles = ((tilingData.M + tilingData.TM - 1) / tilingData.TM) *
                         ((tilingData.N + tilingData.TN - 1) / tilingData.TN);

    // [FIX] Precision fix: declare tiles with the legacy RepeatedTile form
    // (whole-output physical tile + logical repeats), matching what the
    // pre-rework register produced.
    //
    // EXP-6 A/B showed the Regular {{TM, TN}} declaration loses precision on
    // the full network while RepeatedTile recovers, with identical TM/TN,
    // kernel dispatch and tile counts. Root cause (fixed separately in
    // partition.cpp): makeRegularPartition consulted a process-global
    // isTritonFlag() and silently substituted the spans of the last-registered
    // Triton op, so any Regular declaration got a corrupted partition once a
    // Triton tile registration had happened. Single-op unit tests never
    // register Triton tiles, which is why they always passed.
    //
    // RepeatedTile stays the default (it never consulted the global flag and
    // is the battle-tested declaration), but with the partition fix above the
    // Regular form should be equivalent again.
    //
    // Debug escape hatch: set FP8_2D_TILING_REGULAR=1 to re-enable the
    // Regular declaration for A/B experiments.
    bool useRegularTile = std::getenv("FP8_2D_TILING_REGULAR") != nullptr;
    std::clog << "[fp8_2d-tiling] M=" << tilingData.M << " N=" << tilingData.N
              << " K=" << tilingData.K << " tile_count=" << num_cores
              << " -> TM=" << tilingData.TM << " TN=" << tilingData.TN
              << " tiles=" << hostTiles
              << (useRegularTile ? " (regular)" : " (repeated)") << std::endl;
    if (!useRegularTile) {
        return {blade::repeatedTile(
            "C",
            std::vector<int64_t>{static_cast<int64_t>(tilingData.M), static_cast<int64_t>(tilingData.N)},
            static_cast<int64_t>(hostTiles))};
    }
    return {{"C", sizes}};
}

} // namespace mk::operators

MK_DEFINE_OP(matmulA5_fp8_transB,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulFP8TransBSchema,
    mk::operators::MatmulFP8TransBTilingFunc,
    {
        "tiled_matmulA5_fp8_transB_matmul",
        "matmulA5_fp8_2d",
        "./operators/matmulA5_fp8_2d/kernel/matmulA5_fp8_2d.cpp",
        MK_KernelType::CUBE,
    }
);
