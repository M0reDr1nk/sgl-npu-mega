#ifdef ENABLE_PLATFORM_A3
#include "register_all_reduce.h"
#include "op_host/allreduce_tiling.h"
#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineAllReduceSchema() {
    using namespace mk;
    auto op = schemaBuilder("all_reduce").inputs("x").outputs("y").workspaces("shmem_buf");
    // y 放普通 GM，不再强制 shmem
    op.output("y").like(op.input("x")).shape({dim("x", 0), dim("x", 1)}).poolHint(MemoryPool::Recyclable);
    // shmem_buf: 容纳数据拷贝区 + interData 区 (2x 输入大小)，框架在 shmem 上自动分配
    op.workspace("shmem_buf").like(op.input("x")).shape({dim("x", 0), dim("x", 1) * 2}).poolHint(MemoryPool::ShmemRecyclable);
    op.coarse();
    return op;
}

std::vector<mk::TileSize> AllReduceTilingFunc(
    const OpTilingContext &ctx,
    AllReduceOpArgs &opArgs) {

    const auto &inputShape = ctx.inputs[0].shape;
    int64_t dim0 = inputShape[0];
    int64_t dim1 = (inputShape.size() > 1) ? inputShape[1] : 1;
    int64_t totalElements = dim0 * dim1;
    uint32_t len = static_cast<uint32_t>(totalElements);

    uint32_t rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));
    uint32_t rankSize = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank_size", 1));

    opArgs.tilingData.len = len;
    opArgs.tilingData.rank = rank;
    opArgs.tilingData.rankSize = rankSize;

    return {mk::repeatedTile("y", {dim0, dim1}, rankSize)};
}

} // namespace mk::operators

MK_DEFINE_OP(all_reduce,
    mk::operators::AllReduceOpArgs,
    mk::operators::defineAllReduceSchema,
    mk::operators::AllReduceTilingFunc,
    {
        "allreduce_kernel", "all_reduce", "./operators/all_reduce/op_kernel/all_reduce.cpp", mk::TileOpTypeVector, true,
    }
);

#else

#include "register_all_reduce.h"
#include "op_host/allreduce_tiling.h"
#include "blade.h"

namespace mk::operators {

namespace {
constexpr int64_t kFlagStride = ALL_REDUCE_SYNC_FLAG_STRIDE;
constexpr int64_t kMaxRank = 8;
}

mk::SchemaBuilder defineAllReduceSchema() {
    using namespace mk;
    auto op = schemaBuilder("all_reduce")
        .inputs("x")
        .outputs("y")
        .workspaces("stage_shmem", "sync_shmem");

    // y 放普通 GM
    op.output("y")
        .like(op.input("x"))
        .shape({dim("x", 0), dim("x", 1)})
        .poolHint(MemoryPool::Recyclable);

    // stage_shmem: rank0 把完整输入拷贝到本 rank 的 shmem 暂存区，供其余 chunk 跨卡读取
    op.workspace("stage_shmem")
        .like(op.input("x"))
        .shape({dim("x", 0), dim("x", 1)})
        .poolHint(MemoryPool::ShmemRecyclable);

    // sync_shmem: 前半段每 rank 一个 ready flag 槽位；后半段每 chunk 一个 localEpoch
    //   计数器。  generation = *localEpoch + 1，跨轮自增，使 ready flag 残留的旧
    //   generation 不会与新值相等，从而免清零。  layout (I32 words):
    //     [0 .. rankSize*STRIDE)            readyFlags[peer * STRIDE]
    //     [rankSize*STRIDE .. 2*rankSize*STRIDE)   localEpochs[chunkId * STRIDE]
    op.workspace("sync_shmem")
        .shape({cst(2 * kMaxRank * kFlagStride)})
        .dtype(DType::I32)
        .poolHint(MemoryPool::ShmemRecyclable);

    // oneshot: 按 token 行切分到各 rank 做细粒度 tile
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x", {axismap::dim("m"), axismap::dim("n")});
    return op;
}

std::vector<mk::TileSize> AllReduceTilingFunc(
    const OpTilingContext &ctx,
    AllReduceOpArgs &opArgs) {

    const auto &inputShape = ctx.inputs[0].shape;
    int64_t tokenCount = inputShape[0];
    int64_t rowSize = inputShape[1];

    uint32_t rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));
    uint32_t rankSize = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank_size", 1));

    opArgs.tilingData.len = static_cast<uint32_t>(tokenCount * rowSize);
    opArgs.tilingData.rowSize = static_cast<uint32_t>(rowSize);
    opArgs.tilingData.rank = rank;
    opArgs.tilingData.rankSize = rankSize;

    // 按 token 行均分到各 rank (余数从前面的 chunk 补)
    if (tokenCount >= rankSize)
    {   
        // 行数大于 rankSize，按行切分
        // std::vector<int64_t> tokenSplits(rankSize, tokenCount / rankSize);
        // for (uint32_t chunkId = 0; chunkId < static_cast<uint32_t>(tokenCount % rankSize); ++chunkId) {
        //     tokenSplits[chunkId] += 1;
        // }

        // return {mk::TileSize{"y", std::vector<std::vector<int64_t>>{tokenSplits, {rowSize}}}};
        std::vector<int64_t> tokenSplits{tokenCount / rankSize, rowSize};
        return {mk::TileSize{"y", tokenSplits}};
    }else {
        // 行数小于 rankSize, 按长度切分，并且改为均匀切分
        std::vector<int64_t> tokenSplits{1, tokenCount * rowSize / static_cast<int64_t>(rankSize)};
        return {mk::TileSize{"y", tokenSplits}};
    }
}

} // namespace mk::operators

MK_DEFINE_OP(all_reduce,
    mk::operators::AllReduceOpArgs,
    mk::operators::defineAllReduceSchema,
    mk::operators::AllReduceTilingFunc,
    {
        "allreduce_kernel", "all_reduce", "./operators/all_reduce/op_kernel/all_reduce.cpp", mk::TileOpTypeVector, true,
    }
);
#endif
