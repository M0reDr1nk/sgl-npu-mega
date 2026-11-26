#include "register_matmul_rope.h"
#include "op_host/matmul_rope_tiling.h"
#include "op_host/matmul_rope_tile_grid.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

/**
 * workSpace: format:ND, shape:(B * S, numHead, matmulK), dtype:bfloat16
 * W is a shape source only (the kernel does not read it).
 *
 * The cast half of matmul_rope, split into its own operator so that the tile
 * graph orders cast -> matmul through the workSpace tensor. The previous
 * in-tile CrossCoreSet/WaitFlag handshake does not work under the megakernel
 * persistent task-loop model.
 **/
blade::SchemaBuilder defineMatmulRopeCastSchema() {
    using namespace blade;
    auto op = schemaBuilder("matmul_rope_cast").inputs("X", "W").outputs("workSpace");
    // Rank-3 keeps tileDim "n" in head units — same as matmul_rope's Y/W —
    // so cast and matmul share one (b, n) grid. Contiguous storage matches
    // the old flat [B*S, numHead*matmulK] layout the kernels still address.
    op.output("workSpace")
        .like(op.input("W"))
        .shape({dim("X", 0), dim("W", 0), dim("W", 1)})
        .dtype(DType::BF16)
        .poolHint(MemoryPool::Recyclable);
    op.outputTile("workSpace")
        .tileDims("b", "n", "k")
        .reads("X", {axismap::dim("b"), axismap::all()});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> MatmulRopeCastTilingFunc(
    const OpTilingContext &ctx,
    matmulRope::MatmulRopeTilingData &tilingData) {
    tilingData.bs = ctx.inputs[0].shape[0];
    tilingData.numHead = ctx.inputs[1].shape[0];
    tilingData.matmulK = ctx.inputs[1].shape[1];
    tilingData.matmulN = ctx.inputs[1].shape[2];
    // ropeK is only used for the source row stride; X's columns are
    // numHead * (matmulK + ropeK).
    tilingData.ropeK = ctx.inputs[0].shape[1] / tilingData.numHead - tilingData.matmulK;
    FillMatmulRopeTileGrid(tilingData);
    tilingData.tMatmulN = tilingData.matmulN;
    // Same (b, n) grid as the matmul half; k is not split.
    return {
        TileSize{"workSpace",
                 std::vector<int64_t>{tilingData.tBs, tilingData.tNumHead, tilingData.matmulK}},
    };
}

}  // namespace mk::operators

// MK_DECLARE_OP(matmul_rope_cast) lives in register_matmul_rope.h so the
// 4-arg ops::matmul_rope convenience wrapper can see it.

MK_DEFINE_OP(matmul_rope_cast,
    matmulRope::MatmulRopeTilingData,
    mk::operators::defineMatmulRopeCastSchema,
    mk::operators::MatmulRopeCastTilingFunc,
    {
        "matmul_rope_cast",
        "matmul_rope_cast",
        "./operators/matmul_rope/register/op_kernel/matmul_rope_cast.cpp",
        blade::TileOpTypeVector,
    });
