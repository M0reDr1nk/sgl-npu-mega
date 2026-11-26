#include "register_abs.h"
#include "op_host/abs_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineAbsSchema() {
    using namespace blade;
    auto op = schemaBuilder("abs").inputs("x").outputs("y");

    op.output("y")
        .like(op.input("x"))
        .shape({ dim("x", 0) })
        .poolHint(MemoryPool::Recyclable);

    op.coarse();
    op.inlineSync();

    return op;
}

std::vector<blade::TileSize> AbsTilingFunc(
    const OpTilingContext &ctx,
    AbsTilingData &tilingData) {

    const auto &xShape = ctx.inputs[0].shape;
    uint32_t totalRows = 1;
    uint32_t rowSize   = static_cast<uint32_t>(xShape[0]);

    if (xShape.size() >= 2) {
        totalRows = static_cast<uint32_t>(xShape[0]);
        rowSize   = static_cast<uint32_t>(xShape[1]);
    }

    auto dtype = ctx.inputs[0].dtype;
    uint32_t dtypeKey  = (dtype == DType::I32) ? 1 : 0;
    uint32_t dtypeSize = (dtype == DType::I32) ? 4 : 4;  // 都是 4 字节

    uint32_t maxCore = 24;
    uint32_t numCore = (totalRows < maxCore) ? totalRows : maxCore;
    uint32_t blockRows = (totalRows + numCore - 1) / numCore;

    tilingData.totalRows = totalRows;
    tilingData.rowSize   = rowSize;
    tilingData.blockRows = blockRows;
    tilingData.dtypeSize = dtypeSize;
    tilingData.dtypeKey  = dtypeKey;

    if (totalRows == 1) {
        return {TileSize{"y", std::vector<int64_t>{static_cast<int64_t>(rowSize)}}};
    }
    return {TileSize{"y", std::vector<int64_t>{
        static_cast<int64_t>(blockRows),
        static_cast<int64_t>(rowSize)
    }}};
}

} // namespace mk::operators

MK_DEFINE_OP(abs,
    mk::operators::AbsTilingData,
    mk::operators::defineAbsSchema,
    mk::operators::AbsTilingFunc,
    {
        "abs",
        "abs",
        "./operators/abs/op_kernel/abs.cpp",
        blade::TileOpTypeVector,
    });