#include "register_add.h"
#include "op_host/add_tiling.h"
#include "blade.h"
#include <stdexcept>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineAddSchema() {
    using namespace blade;
    auto op = schemaBuilder("add").inputs("x1", "x2").outputs("y");

    // 输出 y 的形状与输入 x1 一致
    op.output("y").like(op.input("x1"))
      .shape({dim("x1", 0), dim("x1", 1)})
      .poolHint(MemoryPool::Recyclable);

    // x2 存在 [1, N] 或 [N] 广播特性
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x1", {axismap::dim("m"), axismap::all()})
        .reads("x2", {axismap::all(), axismap::all()});

    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> AddTilingFunc(
    const OpTilingContext &ctx,
    AddOpTilingData &tilingData) {

    const auto &x1Shape = ctx.inputs[0].shape;
    const auto &x2Shape = ctx.inputs[1].shape;

    uint32_t M = static_cast<uint32_t>(x1Shape[0]);
    uint32_t N = static_cast<uint32_t>(x1Shape[1]);
    uint32_t x2Dims = static_cast<uint32_t>(x2Shape.size());
    uint32_t M2 = (x2Dims >= 2) ? static_cast<uint32_t>(x2Shape[0]) : 1;
    uint32_t N2 = (x2Dims >= 2) ? static_cast<uint32_t>(x2Shape[1]) : static_cast<uint32_t>(x2Shape[0]);

    // 1. 动态类型与元素字节数映射
    uint32_t dtypeKey = 3;    // 默认为 3 = BF16
    uint32_t elementSize = 2; // 默认 2 字节

    if (ctx.inputs[0].dtype == DType::FP16) {
        dtypeKey = 1;
        elementSize = 2;
    } else if (ctx.inputs[0].dtype == DType::F32) {
        dtypeKey = 2;
        elementSize = 4;
    } else if (ctx.inputs[0].dtype == DType::I32) { 
        dtypeKey = 4;
        elementSize = 4;
    } else if (ctx.inputs[0].dtype == DType::I64) { 
        dtypeKey = 5;
        elementSize = 8;
    }

    // 检查单行数据是否会超出硬件单个本地缓冲区的容量上限
    uint32_t singleRowBytes = (N * elementSize + 31) / 32 * 32;
    if (singleRowBytes > 64 * 1024) {
        throw std::runtime_error("AddTilingFunc Error: Single row size exceeds 64KB local buffer safety limit. N is too large for single-row processing!");
    }

    // ===== 判断广播模式 =====
    uint32_t broadcastMode = 0; // 0=普通, 1=广播 [1, N], 2=广播 [N] (一维)
    
    if (x2Dims == 1) {
        // x2 是一维 [N]
        if (N2 == N) {
            broadcastMode = 2;  // 一维广播 [N]
        } else {
            throw std::runtime_error("AddTilingFunc Error: 1D x2 size must match x1's column count N!");
        }
    } else if (x2Dims >= 2) {
        if (M2 == 1 && N2 == N) {
            broadcastMode = 1;  // [1, N] 广播
        } else if (M2 == M && N2 == N) {
            broadcastMode = 0;  // 同形状
        } else {
            throw std::runtime_error("AddTilingFunc Error: x2 shape mismatch! Expected [M, N], [1, N], or [N]");
        }
    }

    uint32_t maxCore = 24;
    uint32_t numCore = (M < maxCore) ? M : maxCore;
    uint32_t blockRows = (M + numCore - 1) / numCore;

    tilingData.numRow = M;
    tilingData.numCol = N;
    tilingData.blockRows = blockRows;
    tilingData.x2Broadcast = broadcastMode;
    tilingData.dtypeKey = dtypeKey;

    return {
        TileSize{"y", std::vector<int64_t>{static_cast<int64_t>(blockRows), static_cast<int64_t>(N)}}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(add,
    AddOpTilingData,
    mk::operators::defineAddSchema,
    mk::operators::AddTilingFunc,
    {
        "add", "add", "./operators/add/kernel/add.cpp", blade::TileOpTypeVector, true,
    }
);
