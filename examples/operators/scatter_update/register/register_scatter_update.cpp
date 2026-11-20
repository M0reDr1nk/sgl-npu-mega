#include "register_scatter_update.h"
#include <algorithm>
#include "op_host/scatter_update_tiling.h"
#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineScatterUpdateSchema() {
    using namespace mk;
    auto op = schemaBuilder("scatter_update")
        .inputs("data", "indices", "updates")
        .outputs("y");

    op.output("y")
        .like(op.input("data"))
        .poolHint(MemoryPool::Recyclable)
        .shape({
            dim("data", 0),
            dim("data", 1)
        });

    op.outputTile("y")
        .tileDims("m", "n")
        .reads("data",    { axismap::all(), axismap::all() })
        .reads("indices", { axismap::dim("m"), axismap::all() })
        .reads("updates", { axismap::dim("m"), axismap::all() });

    return op;
}

std::vector<mk::TileSize> ScatterUpdateTilingFunc(
    const OpTilingContext &ctx, ScatterUpdateTilingData &t)
{
    // ===== 获取形状信息 =====
    uint32_t totalRows  = static_cast<uint32_t>(ctx.inputs[0].shape[0]);
    uint32_t rowSize    = static_cast<uint32_t>(ctx.inputs[0].shape[1]);
    uint32_t updateRows = static_cast<uint32_t>(ctx.inputs[2].shape[0]);
    uint32_t indicesDim = static_cast<uint32_t>(ctx.inputs[1].shape[1]);
    uint32_t numCores   = std::min(updateRows, 1u);
    uint32_t updateBlockRows = (updateRows + numCores - 1) / numCores;

    t.totalRows       = totalRows;
    t.rowSize         = rowSize;
    t.updateRows      = updateRows;
    t.indicesDim      = indicesDim;
    t.updateBlockRows = updateBlockRows;
    t.numCores        = numCores;

    // ===== 直接从 DType 判断 FP8 =====
    DType dtype = ctx.inputs[0].dtype;
    
    // 判断是否是 FP8 类型 (FP8_E4M3 或 FP8_E8M0)
    bool isFp8Type = (dtype == DType::FP8_E4M3 || dtype == DType::FP8_E8M0);
    t.isFp8 = isFp8Type ? 1 : 0;

    if (isFp8Type) {
        // FP8：用 uint8_t 存储（1 字节）
        t.dtypeKey = 1;
        t.dtypeSize = 1;
    } else if (dtype == DType::F32) {
        t.dtypeKey = 3;
        t.dtypeSize = 4;
    } else if (dtype == DType::BF16 || dtype == DType::FP16) {
        t.dtypeKey = 2;
        t.dtypeSize = 2;
    } else if (dtype == DType::I8 || dtype == DType::U8) {
        t.dtypeKey = 1;
        t.dtypeSize = 1;
    } else {
        // 默认当作 int8
        t.dtypeKey = 1;
        t.dtypeSize = 1;
    }

    std::vector<int64_t> sizes = {
        static_cast<int64_t>(totalRows),
        static_cast<int64_t>(rowSize)
    };
    
    return {mk::repeatedTile("y", sizes, numCores)};
}

} // namespace mk::operators

MK_DEFINE_OP(scatter_update,
    mk::operators::ScatterUpdateTilingData,
    mk::operators::defineScatterUpdateSchema,
    mk::operators::ScatterUpdateTilingFunc,
    {
        "scatter_update",
        "scatter_update",
        "./operators/scatter_update/op_kernel/scatter_update.cpp",
        mk::TileOpTypeVector,
    });