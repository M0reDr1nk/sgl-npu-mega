#include "register_moe_combine.h"

#include "blade.h"

#include <stdexcept>
#include <vector>

namespace mk::operators {

using namespace blade;
namespace {
using namespace moe_ep;
} // namespace

blade::SchemaBuilder defineMoeCombineSchema()
{
    using namespace blade;
    auto op = schemaBuilder("moe_combine")
                  .inputs("local_expert_output", "expert_cumsum_matrix")
                  .outputs("returned_output")
                  .workspaces("comm_shmem");

    const auto rankSize = dim("expert_cumsum_matrix", 1);
    op.output("returned_output")
        .like(op.input("local_expert_output"))
        .shape({dim("local_expert_output", 0) / rankSize,
                dim("local_expert_output", 1)})
        .poolHint(MemoryPool::Recyclable);
    op.workspace("comm_shmem")
        .shape({cst(kSyncBytes) + dim("local_expert_output", 0) / rankSize *
                dim("local_expert_output", 1) * cst(sizeof(uint16_t))})
        .dtype(DType::U8)
        .poolHint(MemoryPool::ShmemRecyclable);

    // Peer writes and signals are side effects outside the ordinary tensor
    // dependency model. Keep the graph dependency conservative for now.
    op.coarse();
    op.skipPreDispatch();
    return op;
}

std::vector<blade::TileSize> MoeCombineTilingFunc(
    const OpTilingContext &ctx,
    MoeCombineTilingData &tilingData)
{
    const auto &inputShape = ctx.inputs[0].shape;
    const auto &cumsumShape = ctx.inputs[1].shape;
    if (inputShape.size() != 2 || cumsumShape.size() != 2) {
        throw std::runtime_error(
            "moe_combine expects local_expert_output[capacityRows,H] and cumsum[E,P]");
    }

    tilingData.rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));
    tilingData.rankSize = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("rank_size", cumsumShape[1]));
    tilingData.globalExpertNum = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("global_expert_num", cumsumShape[0]));

    if (ctx.inputs[0].dtype != DType::BF16 ||
        ctx.inputs[1].dtype != DType::I64 ||
        tilingData.rankSize == 0 || tilingData.rankSize > kMaxRankSize ||
        tilingData.rank >= tilingData.rankSize ||
        tilingData.globalExpertNum == 0 ||
        tilingData.globalExpertNum % tilingData.rankSize != 0 ||
        static_cast<int64_t>(tilingData.rankSize) != cumsumShape[1] ||
        static_cast<int64_t>(tilingData.globalExpertNum) != cumsumShape[0] ||
        inputShape[0] <= 0 || inputShape[0] % tilingData.rankSize != 0 ||
        inputShape[1] <= 0) {
        throw std::runtime_error("invalid moe_combine dtype, rank, expert, or payload shapes");
    }

    tilingData.localExpertNum = tilingData.globalExpertNum / tilingData.rankSize;
    tilingData.recvCapacityRows = static_cast<uint32_t>(inputShape[0]);
    tilingData.sendRows = tilingData.recvCapacityRows / tilingData.rankSize;
    tilingData.hiddenSize = static_cast<uint32_t>(inputShape[1]);

    return {repeatedTile("returned_output",
        {static_cast<int64_t>(tilingData.sendRows), inputShape[1]},
        tilingData.rankSize)};
}

} // namespace mk::operators

MK_DEFINE_OP(moe_combine,
    mk::operators::MoeCombineTilingData,
    mk::operators::defineMoeCombineSchema,
    mk::operators::MoeCombineTilingFunc,
    {
        "moe_combine",
        "moe_combine",
        "./operators/moe_combine/kernel/moe_combine.cpp",
        blade::TileOpTypeVector,
    });
