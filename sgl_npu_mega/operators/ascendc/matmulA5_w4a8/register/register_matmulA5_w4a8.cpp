#include "register_matmulA5_w4a8.h"

#include <algorithm>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

using namespace blade;

static blade::SchemaBuilder defineMatmulSchema() {
    using namespace blade;
    auto op = schemaBuilder("MatmulA5_w4a8").inputs("A", "B", "scaleA", "scaleB").outputs("C");
    op.output("C").dtype(DType::BF16).shape({dim("A", 0), dim("B", 1) * dim("B", 2)});
    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {axismap::dim("m"), axismap::all()})
        .reads("B", {axismap::dim("n"), axismap::all(), axismap::all(), axismap::all()});
    op.inlineSync();
    return op;
}

void DefaultTilingStrategyA5(int m, int n, int k, int l1m_block, int l1n_block, int l1k_block, int64_t& tm, int64_t& tn) {
    // Cap initial tile sizes to dimension sizes to avoid tile > dim
    tm = std::min(l1m_block, m);
    if ((n / l1n_block) > 28) {
        tn = (n / 28 + 128 - 1) / 128 * 128;
    } else {
        tn = std::min(l1n_block, n);
    }
    tn = std::min((int)(tn), n);
    // Ceiling division ensures tilesN >= 1 (since tn <= n after capping)
    int tilesN = (n + (int)tn - 1) / (int)tn;
    if (tilesN > 0 && tilesN <= 14) {
        int tilesM = 28 / tilesN;
        // Cap tilesM so that TM >= l1m_block, avoiding tiles too small for hardware MMAD
        int maxTilesM = (m + l1m_block - 1) / l1m_block;
        tilesM = std::min(tilesM, maxTilesM);
        if (tilesM > 0) {
            tm = (m + tilesM - 1) / tilesM; // 低时延场景BS很小，优先切N再切M
            tm = std::min((int)tm, m);
        }
    }
    return;
}
static std::vector<blade::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    // M from activation A=[M,K]
    tilingData.M = ctx.inputs[0].shape[0];
    // N, K from logical weight B: 4D NZ [K/32,N/16,16,32]
    // or 2D packed [N,K/2].
    if (ctx.inputs[1].shape.size() == 4) {
        tilingData.N = ctx.inputs[1].shape[1] * ctx.inputs[1].shape[2];
        tilingData.K = ctx.inputs[1].shape[0] * ctx.inputs[1].shape[3];
        //mk_err("ctx.inputs[1] shape[%d %d %d %d]\n", ctx.inputs[1].shape[0],ctx.inputs[1].shape[1],ctx.inputs[1].shape[2],ctx.inputs[1].shape[3]);
        //mk_err("tilingData.N:%d tilingData.K:%d\n",tilingData.N, tilingData.K);
    } else {
        tilingData.N = ctx.inputs[1].shape[0];
        tilingData.K = ctx.inputs[0].shape[1];
    }
    tilingData.batchCount = 1;

    uint64_t totalTiles = 0;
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
        totalTiles = ((tilingData.N + tn - 1) / tn);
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
    tilingData.TN = std::min(tilingData.TN, tilingData.N);
    tilingData.TM = std::min(tilingData.TM, tilingData.M);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}

} // namespace mk::operators

MK_DEFINE_OP(matmulA5_w4a8,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulSchema,
    mk::operators::MatmulTilingFunc,
    {
        "tiled_matmulA5_w4a8",
        "matmulA5_w4a8",
        "./operators/matmulA5_w4a8/kernel/matmulA5_w4a8.cpp",
        MK_KernelType::MIX,
    }
);
