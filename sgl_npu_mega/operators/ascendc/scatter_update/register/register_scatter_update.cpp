#include "register_scatter_update.h"
#include <algorithm>
#include <stdexcept>
#include "op_host/scatter_update_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineScatterUpdateSchema() {
    using namespace blade;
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

    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> ScatterUpdateTilingFunc(
    const OpTilingContext &ctx, ScatterUpdateTilingData &t)
{
    // ===== 获取形状信息 =====
    if (ctx.inputs[0].shape.size() < 2 || ctx.inputs[1].shape.size() < 2 ||
        ctx.inputs[2].shape.size() < 2) {
        throw std::runtime_error(
            "scatter_update: data/indices/updates must be 2-D [rows, cols]");
    }
    uint32_t totalRows  = static_cast<uint32_t>(ctx.inputs[0].shape[0]);
    uint32_t rowSize    = static_cast<uint32_t>(ctx.inputs[0].shape[1]);
    uint32_t updateRows = static_cast<uint32_t>(ctx.inputs[2].shape[0]);
    uint32_t indicesDim = static_cast<uint32_t>(ctx.inputs[1].shape[1]);
    if (totalRows < 1 || rowSize < 1 || indicesDim < 1) {
        throw std::runtime_error(
            "scatter_update: data rows/cols and indices cols must be positive");
    }

    // ===== tile 数: attr `tile_num` 控制, 默认按更新行数(m 轴)/8 =====
    // - tile_num >= 1: 显式指定 tile 数 (超过 updateRows 时截到 updateRows)
    // - tile_num <= 0 (默认): 自动 = max(1, updateRows / 8)
    // tile 数同时是 kernel 的 tCnt, 上限 65535 (dispatchHeader 16 bit)
    int64_t attrTiles = ctx.attrs.get<int64_t>("tile_num", int64_t{-1});
    uint32_t numCores;
    if (attrTiles >= 1) {
        numCores = static_cast<uint32_t>(attrTiles);
    } else {
        numCores = updateRows / 8;
    }
    // 先截上界再抬下界: updateRows == 0 时保持 1 个空跑 tile, 避免除零
    if (numCores > updateRows) numCores = updateRows;
    if (numCores > 65535) numCores = 65535;             // tileCnt 为 uint16
    if (numCores < 1) numCores = 1;
    uint32_t updateBlockRows = (updateRows + numCores - 1) / numCores;

    t.totalRows       = totalRows;
    t.rowSize         = rowSize;
    t.updateRows      = updateRows;
    t.indicesDim      = indicesDim;
    t.updateBlockRows = updateBlockRows;
    t.numCores        = numCores;

    // ===== 数据类型: 纯搬运算子, 按 dtype 决定搬运容器 =====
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
    } else if (dtype == DType::I32) {
        // 与 scatter_update_scalar 对齐: 之前 I32 落到 int8 默认分支会静默截坏数据
        t.dtypeKey = 4;
        t.dtypeSize = 4;
    } else if (dtype == DType::I64) {
        t.dtypeKey = 5;
        t.dtypeSize = 8;
    } else {
        throw std::runtime_error("scatter_update: unsupported data dtype");
    }

    // ===== indices 类型: 之前固定按 int64 读, I32 输入会拼错行号 + 越界读 =====
    DType idxDtype = ctx.inputs[1].dtype;
    if (idxDtype == DType::I64) {
        t.indicesDtypeSize = 8;
    } else if (idxDtype == DType::I32) {
        t.indicesDtypeSize = 4;
    } else {
        throw std::runtime_error("scatter_update: indices must be int32 or int64");
    }

    // 单行字节数须能放进 DataCopyPad 的 uint16 blockLen
    if (static_cast<uint64_t>(rowSize) * t.dtypeSize > 65535) {
        throw std::runtime_error("scatter_update: row bytes exceed DataCopyPad blockLen limit");
    }

    std::vector<int64_t> sizes = {
        static_cast<int64_t>(totalRows),
        static_cast<int64_t>(rowSize)
    };
    
    return {blade::repeatedTile("y", sizes, numCores)};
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
        blade::TileOpTypeVector,
    });