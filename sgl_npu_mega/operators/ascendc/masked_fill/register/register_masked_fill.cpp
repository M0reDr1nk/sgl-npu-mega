#include "register_masked_fill.h"
#include "op_host/masked_fill_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineMaskedFillSchema() {
    using namespace blade;
    // aclnnInplaceMaskedFillScalar_MaskedFillAiCore_MaskedFill
    // 输入: x(BF16, [M, inner]) + mask(BOOL/U8, [M,1] 广播) + value(BF16, [1])
    // 输出: y(BF16, [M, inner])，y[i][j] = mask[i] ? value : x[i][j]
    auto op = schemaBuilder("masked_fill")
        .inputs("x", "mask", "value")
        .outputs("y");

    op.output("y")
        .like(op.input("x"))
        .shape({ dim("x", 0), dim("x", 1) })
        .dtype(DType::BF16)
        .poolHint(MemoryPool::Recyclable);

    // mask 为 [M,1] 沿最后一维广播: 每个输出行 (m) 读取 x 整行 + mask[m] + value 标量
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x",     { axismap::dim("m"), axismap::all() })
        // reads 的轴数须等于该输入张量的秩(rank): mask=[M,1] 是 2 秩，
        // 需按两维声明；inner 维恒为 0(每行读 mask[m,0])，故用 all() 表示整段。
        .reads("mask",  { axismap::dim("m"), axismap::all() })
        .reads("value", { axismap::all() });

    // 可融合元素级算子，保留 reads 参与细粒度调度 (仿 index/add，不 coarse())

    return op;
}

std::vector<blade::TileSize> MaskedFillTilingFunc(
    const OpTilingContext &ctx,
    MaskedFillTilingData &tilingData) {

    const auto &xShape = ctx.inputs[0].shape;
    uint32_t M = static_cast<uint32_t>(xShape.empty() ? 1 : xShape[0]);
    uint32_t inner = (xShape.size() >= 2) ? static_cast<uint32_t>(xShape[1]) : 1;
    if (M == 0) M = 1;
    if (inner == 0) inner = 1;

    // 输出按行切分: 每核一块连续行
    uint32_t maxCore = 24;
    uint32_t numCore = (M < maxCore) ? M : maxCore;
    if (numCore == 0) numCore = 1;
    uint32_t perCoreRows = (M + numCore - 1) / numCore;

    // 行内分块: BF16(2B), 受 DataCopyParams.blockLen(uint16) ≤65535 字节限制
    uint32_t elemBytes = 2;
    const uint32_t ubBytes = 192 * 1024;
    uint32_t maxChunk = (ubBytes / 2) / elemBytes;   // 每次拷一半 UB
    uint32_t maxChunkByBlockLen = 65535 / elemBytes; // blockLen uint16 上限
    if (maxChunkByBlockLen < maxChunk) maxChunk = maxChunkByBlockLen;
    if (maxChunk == 0) maxChunk = 1;
    if (maxChunk > inner) maxChunk = inner;

    tilingData.numRows = M;
    tilingData.inner = inner;
    tilingData.perCoreRows = perCoreRows;
    tilingData.maxChunk = maxChunk;

    return { TileSize{ "y", std::vector<int64_t>{ static_cast<int64_t>(perCoreRows),
                                                  static_cast<int64_t>(inner) } } };
}

} // namespace mk::operators

MK_DEFINE_OP(masked_fill,
    mk::operators::MaskedFillTilingData,
    mk::operators::defineMaskedFillSchema,
    mk::operators::MaskedFillTilingFunc,
    {
        "masked_fill",
        "masked_fill",
        "./operators/masked_fill/op_kernel/masked_fill.cpp",
        blade::TileOpTypeVector,
    });
