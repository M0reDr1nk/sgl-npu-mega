#include "register_matmulA5_fp8_2d.h"

#include <algorithm>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

static mk::SchemaBuilder defineMatmulFP8TransBSchema() {
    using namespace mk;
    auto op = schemaBuilder("Ascend950_fp8_mx_matmul").inputs("A", "B", "scaleA", "scaleB").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 0)}).dtype(DType::BF16);
    op.coarse();
    // todo, due to reshape
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::dim("n"), axismap::all()});
    return op;
}

static std::vector<mk::TileSize> MatmulFP8TransBTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[0];
    tilingData.K = ctx.inputs[1].shape[1];

    uint64_t totalTiles = 0;

    totalTiles = (tilingData.M + 64 - 1) / 64 * ((tilingData.N + 128 - 1) / 128);

    if (tilingData.M <= 16) {
        if (tilingData.N == 4096 && tilingData.K == 2048) {
            totalTiles = ((tilingData.N + 128 - 1) / 128);
        }  else if (tilingData.N ==6144 && tilingData.K == 2048) {
            totalTiles = ((tilingData.N + 256 - 1) / 256);
        }  
    }
    return {mk::repeatedTile("C", {static_cast<int64_t>(tilingData.M),
                                   static_cast<int64_t>(tilingData.N)},
                             static_cast<int64_t>(totalTiles))};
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
