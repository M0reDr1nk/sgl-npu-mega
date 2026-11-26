#include "register_select_v2.h"
#include "op_host/select_v2_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineSelectV2Schema() {
    using namespace blade;
    // aclnnSWhere_SelectV2
    // 输入: cond(BOOL/U8, [M]) + true_val(T, [M, inner]) + false_val(T, [M, inner])
    // 输出: y(T, [M, inner])，T 支持 INT32 / BF16
    // 语义: y[i][j] = cond[i] ? true_val[i][j] : false_val[i][j]
    auto op = schemaBuilder("select_v2")
        .inputs("cond", "true_val", "false_val")
        .outputs("y");

    op.output("y")
        .like(op.input("true_val"))   // 输出 dtype 跟随 true_val (INT32/BF16)
        .shape({ dim("cond", 0), dim("true_val", 1) })
        .poolHint(MemoryPool::Recyclable);

    // 按输出行(r)切分：cond 按行读(1 维)；true_val/false_val 按行整段读(2 维)
    // 输出 y 是 2 维 [M, inner]，tileDims 必须给满 2 个维度名 (r=行, c=列)
    op.outputTile("y")
        .tileDims("r", "c")
        .reads("cond",       { axismap::dim("r") })
        .reads("true_val",   { axismap::dim("r"), axismap::all() })
        .reads("false_val",  { axismap::dim("r"), axismap::all() });

    // op.coarse();

    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> SelectV2TilingFunc(
    const OpTilingContext &ctx,
    SelectV2TilingData &tilingData) {

    const auto &condShape = ctx.inputs[0].shape;
    uint32_t M = static_cast<uint32_t>(condShape.empty() ? 1 : condShape[0]);
    const auto &tvShape = ctx.inputs[1].shape;
    uint32_t inner = static_cast<uint32_t>(tvShape.size() > 1 ? tvShape[1] : 1);

    // 数据类型映射 (跟随 true_val 的 dtype)
    uint32_t dtypeKey = 2;      // 默认 BF16
    uint32_t elementSize = 2;
    if (ctx.inputs[1].dtype == DType::I32) {
        dtypeKey = 1;
        elementSize = 4;
    }

    // 行内分块大小：受 UB 容量与 DataCopyParams.blockLen(uint16) 上限约束。
    // 优化后 kernel 每 chunk 只占 2 个缓冲（读 1 写 1，double buffer），
    // UB 占用 = 2*(in+out)*chunkBytes，远小于旧实现(4 缓冲)。这里把 chunk
    // 放到一整行或 UB 一半能容纳的最大连续拷贝，减少行内 DMA 次数与屏障。
    uint32_t maxChunk = inner;                    // 目标：整行一次拷完
    uint64_t ubCap = (uint64_t)196608u / (2 * 2 * elementSize);  // 按半 UB 保守估算元素数
    if (uint64_t(maxChunk) > ubCap) maxChunk = (uint32_t)ubCap;
    uint64_t cap = 65535u / elementSize;          // blockLen uint16 上限
    if (uint64_t(maxChunk) > cap) maxChunk = (uint32_t)cap;
    if (maxChunk == 0) maxChunk = 1;              // inner 可能为 1

    // 按行切分到最多 24 核；每核处理连续的 rowBlock 行。
    uint32_t maxCore = 24;
    uint32_t numCore = (M < maxCore) ? M : maxCore;
    if (numCore == 0) numCore = 1;
    uint32_t rowBlock = (M + numCore - 1) / numCore;

    tilingData.m = M;
    tilingData.inner = inner;
    tilingData.rowBlock = rowBlock;
    tilingData.numCore = numCore;
    tilingData.maxChunk = maxChunk;
    tilingData.dtypeKey = dtypeKey;
    tilingData.elementSize = elementSize;

    // 输出 y 为 2 维 [M, inner]，TileSize 需给出行、列两个维度的切分大小
    return { TileSize{ "y", std::vector<int64_t>{ static_cast<int64_t>(rowBlock),
                                                  static_cast<int64_t>(inner) } } };
}

} // namespace mk::operators

MK_DEFINE_OP(select_v2,
    mk::operators::SelectV2TilingData,
    mk::operators::defineSelectV2Schema,
    mk::operators::SelectV2TilingFunc,
    {
        "select_v2",
        "select_v2",
        "./operators/select_v2/op_kernel/select_v2.cpp",
        blade::TileOpTypeVector,
    });
