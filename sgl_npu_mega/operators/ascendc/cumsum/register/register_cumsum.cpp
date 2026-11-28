#include "register_cumsum.h"
#include "op_host/cumsum_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineCumsumSchema() {
    using namespace blade;
    auto op = schemaBuilder("cumsum")
        .inputs("x")           // 输入数据
        .outputs("y");        // axis 作为属性传入

    // 输出形状与输入一致
    op.output("y")
        .like(op.input("x"))
        .shape({ dim("x", 0) })
        .poolHint(MemoryPool::Recyclable);

    // 设置 tile 维度
    op.outputTile("y")
        .tileDims("n")
        .reads("x", {axismap::all()});

    return op;
}


std::vector<blade::TileSize> CumsumTilingFunc(
    const OpTilingContext &ctx,
    CumsumTilingData &tilingData) {

    const auto &xShape = ctx.inputs[0].shape;
    uint32_t totalElements = 1;
    uint32_t dims = static_cast<uint32_t>(xShape.size());
    
    // 计算总元素数
    for (size_t i = 0; i < xShape.size(); i++) {
        totalElements *= static_cast<uint32_t>(xShape[i]);
    }
    
    uint32_t dtypeSize = (ctx.inputs[0].dtype == DType::I64) ? 8 : 4;

    //  attrs 获取 axis
    uint32_t axis = static_cast<uint32_t>(ctx.attrs.get<int64_t>("axis", 0));

    uint32_t blockRows = totalElements;

    tilingData.totalElements = totalElements;
    tilingData.dtypeSize     = dtypeSize;
    tilingData.blockRows     = blockRows;
    tilingData.isReverse     = 0;        // 默认正向
    tilingData.isExclusive   = 0;        // 默认 inclusive
    tilingData.axis          = axis;
    tilingData.dims          = dims;

    return {TileSize{"y", std::vector<int64_t>(xShape.begin(), xShape.end())}};
}

} // namespace mk::operators

/**
 * @brief 注册 Cumsum 算子
 */
MK_DEFINE_OP(cumsum,
    mk::operators::CumsumTilingData,
    mk::operators::defineCumsumSchema,
    mk::operators::CumsumTilingFunc,
    {
        "cumsum",
        "cumsum",
        "./operators/cumsum/op_kernel/cumsum.cpp",
        blade::TileOpTypeVector,
    });