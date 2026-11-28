#include "register_equal.h"
#include "op_host/equal_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineEqualSchema() {
    using namespace blade;
    // aclnnGeScalar (== 分支)
    // 输入: x(INT32, [N]) + scalar_value(attr, INT32)   输出: y(BOOL/U8, [N])
    // scalar 作为 attribute 传入（同 arg_max_v2 的 dim/keepdim），不在 schema 里当作 tensor 输入。
    auto op = schemaBuilder("equal")
        .inputs("x")
        .outputs("y");

    op.output("y")
        .like(op.input("x"))
        .shape({ dim("x", 0) })
        .dtype(DType::U8)            // BOOL 用 U8 表示
        .poolHint(MemoryPool::Recyclable);

    op.outputTile("y")
        .tileDims("n")
        .reads("x", { axismap::dim("n") });

    // op.coarse();
    op.inlineSync();

    return op;
}

std::vector<blade::TileSize> EqualTilingFunc(
    const OpTilingContext &ctx,
    EqualTilingData &tilingData) {

    const auto &xShape = ctx.inputs[0].shape;
    uint32_t N = static_cast<uint32_t>(xShape.empty() ? 1 : xShape[0]);

    // 第二个入参 scalar 从 attribute 读取（int64_t，无符号化窄化，负标量走 2 的补码回绕）。
    // kernel 侧 sVal 为 int32_t，位模式一致，直接按位比较即可。
    tilingData.scalarValue = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("scalar_value", 0));

    uint32_t maxCore = 24;
    uint32_t numCore = (N < maxCore) ? N : maxCore;
    if (numCore == 0) numCore = 1;
    uint32_t blockSize = (N + numCore - 1) / numCore;

    tilingData.numElement = N;
    tilingData.blockSize  = blockSize;
    tilingData.numCore    = numCore;

    return { TileSize{ "y", std::vector<int64_t>{ static_cast<int64_t>(blockSize) } } };
}

} // namespace mk::operators

MK_DEFINE_OP(equal,
    mk::operators::EqualTilingData,
    mk::operators::defineEqualSchema,
    mk::operators::EqualTilingFunc,
    {
        "equal",
        "equal",
        "./operators/equal/op_kernel/equal.cpp",
        blade::TileOpTypeVector,
    });
