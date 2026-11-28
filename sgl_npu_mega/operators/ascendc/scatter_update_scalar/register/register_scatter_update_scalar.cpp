#include "register_scatter_update_scalar.h"
#include <algorithm>
#include "op_host/scatter_update_scalar_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineScatterUpdateScalarSchema() {
    using namespace blade;
    // 标量索引模式（indices 为一个数，attr 传标量，不传 tensor）：
    // 输入只有 data(M,N) + updates(1,N) 两个 tensor，选中 data 一行整行替换。
    auto op = schemaBuilder("scatter_update_scalar")
        .inputs("data", "updates")
        .outputs("y");

    op.output("y")
        .like(op.input("data"))
        .poolHint(MemoryPool::Recyclable)
        .shape({
            dim("data", 0),
            dim("data", 1)
        });

    // 单行更新 → 单核单 tile；reads 全读 data 与 updates（updates 是实际输入 1，
    // 不越界；两维全读因单行直接整行 DMA）。
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("data", { axismap::all(), axismap::all() })
        .reads("updates", { axismap::all(), axismap::all() });

    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> ScatterUpdateScalarTilingFunc(
    const OpTilingContext &ctx, ScatterUpdateScalarTilingData &t)
{
    uint32_t totalRows = static_cast<uint32_t>(ctx.inputs[0].shape[0]);
    uint32_t rowSize   = static_cast<uint32_t>(ctx.inputs[0].shape[1]);

    t.totalRows   = totalRows;
    t.rowSize     = rowSize;
    t.numCores    = 1;
    // 标量索引经 attr `index` 传给 kernel（与 equal 的 scalar_value 同款机制）
    t.index       = ctx.attrs.get<int64_t>("index", 0);

    // ===== 直接从 DType 判断 dtypeKey / FP8 =====
    DType dtype = ctx.inputs[0].dtype;

    bool isFp8Type = (dtype == DType::FP8_E4M3 || dtype == DType::FP8_E8M0);
    t.isFp8 = isFp8Type ? 1 : 0;

    if (isFp8Type) {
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
    } else if (dtype == DType::I32) {
        t.dtypeKey = 4;
        t.dtypeSize = 4;
    } else if (dtype == DType::I64) {
        t.dtypeKey = 5;
        t.dtypeSize = 8;
    } else {
        t.dtypeKey = 1;
        t.dtypeSize = 1;
    }

    std::vector<int64_t> sizes = {
        static_cast<int64_t>(totalRows),
        static_cast<int64_t>(rowSize)
    };

    return {blade::repeatedTile("y", sizes, 1)};
}

} // namespace mk::operators

MK_DEFINE_OP(scatter_update_scalar,
    mk::operators::ScatterUpdateScalarTilingData,
    mk::operators::defineScatterUpdateScalarSchema,
    mk::operators::ScatterUpdateScalarTilingFunc,
    {
        "scatter_update_scalar",
        "scatter_update_scalar",
        "./operators/scatter_update_scalar/op_kernel/scatter_update_scalar.cpp",
        blade::TileOpTypeVector,
    });
