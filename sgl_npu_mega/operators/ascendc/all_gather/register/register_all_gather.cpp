#include "register_all_gather.h"
#include "op_host/allgather_tiling.h"
#include "blade.h"

#ifdef ENABLE_PLATFORM_A3

namespace mk::operators {

using namespace blade;
blade::SchemaBuilder defineAllGatherSchema() {
    using namespace blade;
    auto op = schemaBuilder("all_gather").inputs("x", "allgather_ranks").outputs("y").workspaces("shmem_buf");
    op.output("y").like(op.input("x")).shape({dim("x", 0), dim("x", 1) * dim("allgather_ranks", 0)}).poolHint(MemoryPool::External);
    // shmem_buf: 容纳一份数据拷贝 (1x 输入大小)，框架在 shmem 上自动分配
    op.workspace("shmem_buf").like(op.input("x")).shape({dim("x", 0), dim("x", 1)}).poolHint(MemoryPool::ShmemRecyclable);
    op.coarse();
    op.skipPreDispatch();
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> AllGatherTilingFunc(
    const OpTilingContext &ctx,
    AllGatherOpArgs &opArgs) {

    const auto &inputDesc = ctx.inputs[0];
    const auto &inputShape = inputDesc.shape;
    int64_t dim0 = inputShape[0];
    int64_t dim1 = (inputShape.size() > 1) ? inputShape[1] : 1;
    int64_t totalElements = dim0 * dim1;
    uint32_t len = static_cast<uint32_t>(totalElements * static_cast<int64_t>(dtype_size(inputDesc.dtype)));

    uint32_t rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));
    uint32_t rankSize = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank_size", 1));

    opArgs.tilingData.len = len;
    opArgs.tilingData.rank = rank;
    opArgs.tilingData.rankSize = rankSize;
    // dim0 is numTokens (batch * seqLen). Needed by the kernel to scatter
    // each rank's contiguous chunk into the token-major output layout
    // [numTokens, vocabSize] = [numTokens, dim1 * rankSize].
    opArgs.tilingData.numTokens = static_cast<uint32_t>(dim0);

    return {blade::repeatedTile("y", {dim0, dim1 * rankSize}, rankSize)};
}

} // namespace mk::operators

MK_DEFINE_OP(all_gather,
    mk::operators::AllGatherOpArgs,
    mk::operators::defineAllGatherSchema,
    mk::operators::AllGatherTilingFunc,
    {
        "all_gather_kernel", "all_gather", "./operators/all_gather/kernel/all_gather.cpp", blade::TileOpTypeVector,
    }
);

#else

#include "common/mk_collective_sync_layout.h"
#include <stdexcept>

namespace mk::operators {

using namespace blade;
namespace {

constexpr int64_t kFlagStride = static_cast<int64_t>(mk_collective::kFlagStride);
constexpr int64_t kMaxRank = static_cast<int64_t>(mk_collective::kMaxRank);

void fillAllGatherTiling(const OpTilingContext &ctx, AllGatherOpArgs &opArgs)
{
    const auto &inputDesc = ctx.inputs[0];
    const auto &inputShape = inputDesc.shape;
    int64_t dim0 = inputShape[0];
    int64_t dim1 = (inputShape.size() > 1) ? inputShape[1] : 1;
    int64_t totalElements = dim0 * dim1;
    uint32_t len = static_cast<uint32_t>(
        totalElements * static_cast<int64_t>(dtype_size(inputDesc.dtype)));

    uint32_t rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));
    uint32_t rankSize = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank_size", 1));
    if (rankSize > mk_collective::kMaxRank) {
        throw std::runtime_error("all_gather rank_size exceeds collective sync layout");
    }

    opArgs.tilingData.len = len;
    opArgs.tilingData.rank = rank;
    opArgs.tilingData.rankSize = rankSize;
    opArgs.tilingData.numTokens = static_cast<uint32_t>(dim0);
}

}  // namespace

blade::SchemaBuilder defineAllGatherOnehotSchema() {
    using namespace blade;
    auto op = schemaBuilder("all_gather_onehot")
        .inputs("x", "allgather_ranks")
        .outputs("y")
        .workspaces("shmem_buf", "sync_shmem");
    op.output("y")
        .like(op.input("x"))
        .shape({dim("x", 0), dim("x", 1) * dim("allgather_ranks", 0)})
        .poolHint(MemoryPool::External);
    op.workspace("shmem_buf")
        .like(op.input("x"))
        .shape({dim("x", 0), dim("x", 1)})
        .poolHint(MemoryPool::ShmemRecyclable);
    op.workspace("sync_shmem")
        .shape({cst(mk_collective::syncSlotCount(static_cast<uint32_t>(kMaxRank)) * kFlagStride)})
        .dtype(DType::I32)
        .poolHint(MemoryPool::ShmemPersistent);
    op.coarse();
    op.skipPreDispatch();
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> AllGatherOnehotTilingFunc(
    const OpTilingContext &ctx,
    AllGatherOpArgs &opArgs)
{
    fillAllGatherTiling(ctx, opArgs);
    const auto &inputShape = ctx.inputs[0].shape;
    const int64_t dim0 = inputShape[0];
    const int64_t dim1 = (inputShape.size() > 1) ? inputShape[1] : 1;
    const int64_t rankSize = ctx.attrs.get<int64_t>("rank_size", 1);
    return {blade::repeatedTile("y", {dim0, dim1 * rankSize}, rankSize)};
}

} // namespace mk::operators

MK_DEFINE_OP(all_gather_onehot,
    mk::operators::AllGatherOpArgs,
    mk::operators::defineAllGatherOnehotSchema,
    mk::operators::AllGatherOnehotTilingFunc,
    {
        "all_gather_kernel", "all_gather", "./operators/all_gather/kernel/all_gather.cpp", blade::TileOpTypeVector,
    }
);

namespace mk::operators {

using namespace blade;
blade::SchemaBuilder defineAllGatherPublishSchema() {
    using namespace blade;
    auto op = schemaBuilder("all_gather_publish")
        .inputs("x", "allgather_ranks")
        .outputs("stage", "sync");
    op.output("stage")
        .like(op.input("x"))
        .shape({dim("x", 0), dim("x", 1)})
        .poolHint(MemoryPool::ShmemRecyclable);
    op.output("sync")
        .shape({cst(mk_collective::syncSlotCount(static_cast<uint32_t>(kMaxRank)) * kFlagStride)})
        .dtype(DType::I32)
        .poolHint(MemoryPool::ShmemPersistent);
    op.coarse();
    op.inlineSync();
    return op;
}

blade::SchemaBuilder defineAllGatherConsumeSchema() {
    using namespace blade;
    auto op = schemaBuilder("all_gather_consume")
        .inputs("stage", "sync", "allgather_ranks")
        .outputs("y");
    // Graph-boundary logits: keep External so the caller-owned buffer is used.
    // Shape comes from the pre-gather local width on stage and the ranks length.
    op.output("y")
        .like(op.input("stage"))
        .shape({dim("stage", 0), dim("stage", 1) * dim("allgather_ranks", 0)})
        .poolHint(MemoryPool::External);
    op.coarse();
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> AllGatherPublishTilingFunc(
    const OpTilingContext &ctx,
    AllGatherOpArgs &opArgs)
{
    fillAllGatherTiling(ctx, opArgs);
    const auto &inputShape = ctx.inputs[0].shape;
    int64_t dim0 = inputShape[0];
    int64_t dim1 = (inputShape.size() > 1) ? inputShape[1] : 1;
    const int64_t rankSize = ctx.attrs.get<int64_t>("rank_size", 1);
    // sync must share stage's tile count (one logical tile per chunk).
    const int64_t syncElems =
        static_cast<int64_t>(mk_collective::syncSlotCount(static_cast<uint32_t>(kMaxRank))) *
        kFlagStride;
    return {
        blade::repeatedTile("stage", {dim0, dim1}, rankSize),
        blade::repeatedTile("sync", {syncElems}, rankSize),
    };
}

std::vector<blade::TileSize> AllGatherConsumeTilingFunc(
    const OpTilingContext &ctx,
    AllGatherOpArgs &opArgs)
{
    // Consume tiling reads stage as input[0]; len/numTokens still describe the
    // per-rank payload that was published into stage.
    fillAllGatherTiling(ctx, opArgs);
    const auto &stageShape = ctx.inputs[0].shape;
    int64_t dim0 = stageShape[0];
    int64_t dim1 = (stageShape.size() > 1) ? stageShape[1] : 1;
    const int64_t rankSize = ctx.attrs.get<int64_t>("rank_size", 1);
    return {blade::repeatedTile("y", {dim0, dim1 * rankSize}, rankSize)};
}

} // namespace mk::operators

MK_DEFINE_OP(all_gather_publish,
    mk::operators::AllGatherOpArgs,
    mk::operators::defineAllGatherPublishSchema,
    mk::operators::AllGatherPublishTilingFunc,
    {
        "all_gather_publish_kernel", "all_gather",
        "./operators/all_gather/kernel/all_gather.cpp", blade::TileOpTypeVector, false,
    }
);

MK_DEFINE_OP(all_gather_consume,
    mk::operators::AllGatherOpArgs,
    mk::operators::defineAllGatherConsumeSchema,
    mk::operators::AllGatherConsumeTilingFunc,
    {
        "all_gather_consume_kernel", "all_gather",
        "./operators/all_gather/kernel/all_gather.cpp", blade::TileOpTypeVector, false,
    }
);

#endif  // ENABLE_PLATFORM_A3
