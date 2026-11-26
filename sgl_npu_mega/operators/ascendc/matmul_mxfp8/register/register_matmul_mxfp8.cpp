#include "register_matmul_mxfp8.h"

#include <iostream>

namespace mk::operators {

using namespace blade;
/**
 * A: format:ND, shape:(m, k)
 * B: format:NZ, shape:(n / 32, k / 16, 16, 32)
 * dequantScaleA: format:ND, shape:(m, k / 32)
 * dequantScaleB: format:ND, shape:(n, k / 32)
**/
static blade::SchemaBuilder defineMatmulSchema() {
    using namespace blade;
    auto op = schemaBuilder("matmul_mxfp8").inputs("A", "B", "dequantScaleA", "dequantScaleB").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 0) * dim("B", 3)}).dtype(DType::F32);
    op.coarse();
    op.inlineSync();
    return op;
}

static std::vector<blade::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulQuantOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[0] * ctx.inputs[1].shape[3];
    tilingData.K = ctx.inputs[1].shape[1] * ctx.inputs[1].shape[2];
    tilingData.TM = tilingData.M;

    // Bisection round 1: restore the original tiling rule (last known-good
    // for the full network). The tc-driven port produced TN values this
    // kernel has never been validated with (16/64/96/192 instead of
    // 128/256/384).
    tilingData.TN = 128;
    if (tilingData.N / tilingData.TN > 24) {
        tilingData.TN = tilingData.N / 16;
    }
    std::clog << "[mxfp8-tiling] M=" << tilingData.M << " N=" << tilingData.N
              << " K=" << tilingData.K << " -> TM=" << tilingData.TM << " TN=" << tilingData.TN
              << " tiles=" << ((tilingData.N + tilingData.TN - 1) / tilingData.TN) << std::endl;
    // The device retains N64 for shapes outside the validated decode path.
    tilingData.baseN = ctx.attrs.get<int64_t>("base_n", 128);
    if (tilingData.baseN != 64 && tilingData.baseN != 128) {
        throw std::invalid_argument("matmul_mxfp8 base_n must be 64 or 128");
    }
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}
} // namespace mk::operators

MK_DEFINE_OP(matmul_mxfp8,
    mk::operators::MatmulQuantOpArgs,
    mk::operators::defineMatmulSchema,
    mk::operators::MatmulTilingFunc,
    {
        "matmul_mxfp8",
        "matmul_mxfp8",
        "./operators/matmul_mxfp8/kernel/matmul_mxfp8.cpp",
        blade::TileOpTypeCube,
    }
);