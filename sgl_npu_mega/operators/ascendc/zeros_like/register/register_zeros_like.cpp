#include "register_zeros_like.h"
#include "op_host/zeros_like_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineZerosLikeSchema() {
    using namespace blade;
    // aclnnInplaceZero_ZerosLikeAiCore_ZerosLike
    // 输入: x(INT32, [M, N])   输出: y(INT32, [M, N])  全零 (不读取 x 的数据)
    auto op = schemaBuilder("zeros_like")
        .inputs("x")
        .outputs("y");

    op.output("y")
        .like(op.input("x"))
        .shape({ dim("x", 0), dim("x", 1) })
        .dtype(DType::I32)
        .poolHint(MemoryPool::Recyclable);

    // x 的数据不被读取，仅声明调度依赖 (x 作为图输入始终就绪)
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x", { axismap::all(), axismap::all() });

    // op.coarse();

    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> ZerosLikeTilingFunc(
    const OpTilingContext &ctx,
    ZerosLikeTilingData &tilingData) {

    // 二维: 行数 M = x 第 0 维, inner = x 第 1 维; 总元素数 = M * inner
    const auto &xShape = ctx.inputs[0].shape;
    uint32_t M = static_cast<uint32_t>(xShape.empty() ? 1 : xShape[0]);
    uint32_t inner = static_cast<uint32_t>(xShape.size() < 2 ? 1 : xShape[1]);
    if (inner == 0) inner = 1;
    uint32_t N = M * inner;

    // 按行切分到多核 (每核一整块行)
    uint32_t maxCore = 24;
    uint32_t numCore = (M < maxCore) ? M : maxCore;
    if (numCore == 0) numCore = 1;
    uint32_t blockRows = (M + numCore - 1) / numCore;
    if (blockRows == 0) blockRows = 1;

    tilingData.numElement = N;
    tilingData.rows       = M;
    tilingData.inner      = inner;
    tilingData.blockRows  = blockRows;
    tilingData.numCore    = numCore;

    return { TileSize{ "y", std::vector<int64_t>{ static_cast<int64_t>(blockRows),
                                                   static_cast<int64_t>(inner) } } };
}

} // namespace mk::operators

MK_DEFINE_OP(zeros_like,
    mk::operators::ZerosLikeTilingData,
    mk::operators::defineZerosLikeSchema,
    mk::operators::ZerosLikeTilingFunc,
    {
        "zeros_like",
        "zeros_like",
        "./operators/zeros_like/op_kernel/zeros_like.cpp",
        blade::TileOpTypeVector,
    });
