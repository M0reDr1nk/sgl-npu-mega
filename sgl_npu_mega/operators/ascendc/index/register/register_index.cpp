#include "register_index.h"
#include "op_host/index_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineIndexSchema() {
    using namespace blade;
    // aclnnIndex_IndexAiCore_Index (对 x 第 0 维做 index_select)
    // 输入: x(INT32/BF16, [D, inner...]) + indices(INT32/INT64, [M])
    // 输出: y(与 x 同 dtype, [M] + x.shape[1:])，y[m][...] = x[indices[m]][...]；
    //       yBefore(与 x 同 dtype, 同形状) 为 INT32 分支加 1 前的原始结果，
    //       BF16 分支不写入 yBefore（保持单输出纯拷贝）。
    // indexed_sizes/indexed_strides 已去掉：dimSize/inner 均由 x 的 static shape 推导。
    auto op = schemaBuilder("index")
        .inputs("x", "indices")
        .outputs("y", "yBefore");

    // 输出形状 = [M] + x.shape[1:] （第 0 维被索引）
    op.output("y")
        .like(op.input("x"))
        .shape({ dim("indices", 0), dim("x", 1) })
        .poolHint(MemoryPool::Recyclable);
    op.output("yBefore")
        .like(op.input("x"))
        .shape({ dim("indices", 0), dim("x", 1) })
        .poolHint(MemoryPool::Recyclable);

    // 每个输出行（indices 维）读取 x 的被索引行（第 0 维）全部 inner 列；
    // indices 按输出行 m 读取。
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x",       { axismap::all(), axismap::all() })
        .reads("indices", { axismap::dim("m") });
    op.outputTile("yBefore")
        .tileDims("m", "n")
        .reads("x",       { axismap::all(), axismap::all() })
        .reads("indices", { axismap::dim("m") });

    // op.coarse();

    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> IndexTilingFunc(
    const OpTilingContext &ctx,
    IndexTilingData &tilingData) {

    const auto &xShape = ctx.inputs[0].shape;
    const auto &indicesShape = ctx.inputs[1].shape;

    // dim 0 被索引维大小 D（无 dim 时按 1 处理）
    uint64_t dimSize = xShape.empty() ? 1 : static_cast<uint64_t>(xShape[0]);
    // inner = 每个输出行元素数 = x.size / x[0]（x 的第 1..末维之积）
    uint64_t xSize = 1;
    for (int64_t d : ctx.inputs[0].shape) xSize *= static_cast<uint64_t>(d);
    if (xSize == 0) xSize = 1;
    uint64_t inner = dimSize ? (xSize / dimSize) : 1;

    // M = indices 长度 = 输出行数
    uint64_t M = indicesShape.empty() ? 1 : static_cast<uint64_t>(indicesShape[0]);
    if (M == 0) M = 1;

    // 数据类型: x/y 为 INT32 或 BF16
    uint32_t inputDtypeKey = 2;   // 默认 BF16
    if (ctx.inputs[0].dtype == DType::I32) inputDtypeKey = 1;

    // indices dtype
    uint32_t indicesDtypeSize = 8;
    if (ctx.inputs[1].dtype == DType::I32) indicesDtypeSize = 4;

    // 输出按行切分: 每核一块连续行
    const uint64_t maxCore = 24;
    uint64_t numCore = (M < maxCore) ? M : maxCore;
    if (numCore == 0) numCore = 1;
    uint64_t blockSize = (M + numCore - 1) / numCore;

    // UB 行内分块: 单块元素数（受 DataCopyParams.blockLen 为 uint16 限制, ≤65535 字节）
    const uint64_t ubBytes = 192 * 1024;
    uint64_t elemBytes = (inputDtypeKey == 1) ? 4 : 2;
    uint64_t maxChunk = (ubBytes / 2) / elemBytes;   // 每次拷一半 UB
    uint64_t maxChunkByBlockLen = 65535 / elemBytes; // blockLen uint16 上限
    if (maxChunkByBlockLen < maxChunk) maxChunk = maxChunkByBlockLen;
    if (maxChunk == 0) maxChunk = 1;
    if (maxChunk > inner) maxChunk = inner;

    tilingData.xSize = xSize;
    tilingData.dimSize = dimSize;
    tilingData.inner = inner;
    tilingData.mSize = M;
    tilingData.numCore = static_cast<uint32_t>(numCore);
    tilingData.perCoreElements = blockSize;
    tilingData.lastCoreElements = 0;
    tilingData.maxChunk = maxChunk;
    tilingData.indicesDtypeSize = indicesDtypeSize;
    tilingData.inputDtypeKey = inputDtypeKey;
    tilingData.supportNegative = 1;

    return {
        TileSize{ "y", std::vector<int64_t>{ static_cast<int64_t>(blockSize), static_cast<int64_t>(inner) } },
        TileSize{ "yBefore", std::vector<int64_t>{ static_cast<int64_t>(blockSize), static_cast<int64_t>(inner) } },
    };
}

// ── index_3d: 三维模式 x(INT32/BF16, [D, H, W]) + indices(INT32/INT64, [M])
//              → y/yBefore(与 x 同 dtype, [M, H, W])，第一维被 indices 选择 n 个 [H,W] 块
// kernel 完全复用 index（inner 扁平 = H*W），仅 schema/shape 为 3 维、TileSize 3 维。 ──

blade::SchemaBuilder defineIndex3dSchema() {
    using namespace blade;
    auto op = schemaBuilder("index_3d")
        .inputs("x", "indices")
        .outputs("y", "yBefore");

    // 输出形状 = [M] + x.shape[1:] = [M, H, W] （第 0 维被索引，后两维保持）
    op.output("y")
        .like(op.input("x"))
        .shape({ dim("indices", 0), dim("x", 1), dim("x", 2) })
        .poolHint(MemoryPool::Recyclable);
    op.output("yBefore")
        .like(op.input("x"))
        .shape({ dim("indices", 0), dim("x", 1), dim("x", 2) })
        .poolHint(MemoryPool::Recyclable);

    // tileDims 轴数 = 输出秩 3 = ("m","i","j")；x 秩 3 → reads 3 轴；indices 秩 1 → 1 轴
    op.outputTile("y")
        .tileDims("m", "i", "j")
        .reads("x",       { axismap::all(), axismap::all(), axismap::all() })
        .reads("indices", { axismap::dim("m") });
    op.outputTile("yBefore")
        .tileDims("m", "i", "j")
        .reads("x",       { axismap::all(), axismap::all(), axismap::all() })
        .reads("indices", { axismap::dim("m") });

    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> Index3dTilingFunc(
    const OpTilingContext &ctx,
    IndexTilingData &tilingData) {

    const auto &xShape = ctx.inputs[0].shape;
    const auto &indicesShape = ctx.inputs[1].shape;

    // 被索引维 D = x 第 0 维; H = x 第 1 维; W = x 第 2 维
    uint64_t dimSize = xShape.empty() ? 1 : static_cast<uint64_t>(xShape[0]);
    uint64_t H = xShape.size() < 2 ? 1 : static_cast<uint64_t>(xShape[1]);
    uint64_t W = xShape.size() < 3 ? 1 : static_cast<uint64_t>(xShape[2]);
    uint64_t inner = H * W;   // 每块 [H,W] 的扁平元素数

    // M = indices 长度 = 输出块数
    uint64_t M = indicesShape.empty() ? 1 : static_cast<uint64_t>(indicesShape[0]);
    if (M == 0) M = 1;

    uint32_t inputDtypeKey = 2;   // 默认 BF16
    if (ctx.inputs[0].dtype == DType::I32) inputDtypeKey = 1;

    uint32_t indicesDtypeSize = 8;
    if (ctx.inputs[1].dtype == DType::I32) indicesDtypeSize = 4;

    // 按块切分: 每核一块连续 [H,W] 块
    const uint64_t maxCore = 24;
    uint64_t numCore = (M < maxCore) ? M : maxCore;
    if (numCore == 0) numCore = 1;
    uint64_t blockSize = (M + numCore - 1) / numCore;

    // UB 行内分块 (受 blockLen uint16 ≤65535 字节限制)
    const uint64_t ubBytes = 192 * 1024;
    uint64_t elemBytes = (inputDtypeKey == 1) ? 4 : 2;
    uint64_t maxChunk = (ubBytes / 2) / elemBytes;
    uint64_t maxChunkByBlockLen = 65535 / elemBytes;
    if (maxChunkByBlockLen < maxChunk) maxChunk = maxChunkByBlockLen;
    if (maxChunk == 0) maxChunk = 1;
    if (maxChunk > inner) maxChunk = inner;

    tilingData.xSize = dimSize * inner;
    tilingData.dimSize = dimSize;
    tilingData.inner = inner;
    tilingData.mSize = M;
    tilingData.numCore = static_cast<uint32_t>(numCore);
    tilingData.perCoreElements = blockSize;
    tilingData.lastCoreElements = 0;
    tilingData.maxChunk = maxChunk;
    tilingData.indicesDtypeSize = indicesDtypeSize;
    tilingData.inputDtypeKey = inputDtypeKey;
    tilingData.supportNegative = 1;

    return {
        TileSize{ "y", std::vector<int64_t>{ static_cast<int64_t>(blockSize),
                                             static_cast<int64_t>(H),
                                             static_cast<int64_t>(W) } },
        TileSize{ "yBefore", std::vector<int64_t>{ static_cast<int64_t>(blockSize),
                                                   static_cast<int64_t>(H),
                                                   static_cast<int64_t>(W) } },
    };
}

} // namespace mk::operators

MK_DEFINE_OP(index,
    mk::operators::IndexTilingData,
    mk::operators::defineIndexSchema,
    mk::operators::IndexTilingFunc,
    {
        "index",
        "index",
        "./operators/index/op_kernel/index.cpp",
        blade::TileOpTypeVector,
    });

MK_DEFINE_OP(index_3d,
    mk::operators::IndexTilingData,
    mk::operators::defineIndex3dSchema,
    mk::operators::Index3dTilingFunc,
    {
        "index",        // kernelName = 共享 __global__ 入口符号 index()
        "index",        // objectName = 同一个 kernel .o
        "./operators/index/op_kernel/index.cpp",
        blade::TileOpTypeVector,
    });
