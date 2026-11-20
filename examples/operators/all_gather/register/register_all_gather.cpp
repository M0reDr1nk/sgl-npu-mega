#include "register_all_gather.h"
#include "op_host/allgather_tiling.h"
#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineAllGatherSchema() {
    using namespace mk;
    auto op = schemaBuilder("all_gather").inputs("x", "allgather_ranks").outputs("y").workspaces("shmem_buf");
    op.output("y").like(op.input("x")).shape({dim("x", 0), dim("x", 1) * dim("allgather_ranks", 0)}).poolHint(MemoryPool::External);
    // shmem_buf: 容纳一份数据拷贝 (1x 输入大小)，框架在 shmem 上自动分配
    op.workspace("shmem_buf").like(op.input("x")).shape({dim("x", 0), dim("x", 1)}).poolHint(MemoryPool::ShmemRecyclable);
    op.coarse();
    op.skipPreDispatch();
    return op;
}

std::vector<mk::TileSize> AllGatherTilingFunc(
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

    return {mk::repeatedTile("y", {dim0, dim1}, rankSize)};
}

} // namespace mk::operators

MK_DEFINE_OP(all_gather,
    mk::operators::AllGatherOpArgs,
    mk::operators::defineAllGatherSchema,
    mk::operators::AllGatherTilingFunc,
    {
        "all_gather_kernel", "all_gather", "./operators/all_gather/kernel/all_gather.cpp", mk::TileOpTypeVector,
    }
);
