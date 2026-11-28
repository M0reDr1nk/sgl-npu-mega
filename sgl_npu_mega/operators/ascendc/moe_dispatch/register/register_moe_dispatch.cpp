#include "register_moe_dispatch.h"

#include "blade.h"
#include "op_host/moe_dispatch_tiling.h"

#include <stdexcept>
#include <vector>

namespace mk::operators {

using namespace blade;
namespace {
using namespace moe_ep;
} // namespace

blade::SchemaBuilder defineMoeDispatchSchema()
{
    using namespace blade;
    auto op = schemaBuilder("moe_dispatch")
                  .inputs("expanded_x", "expanded_scale", "expert_cumsum_matrix")
                  .outputs("recv_x", "recv_scale", "local_expert_cumsum", "local_active_experts")
                  .workspaces("comm_shmem");

    // expert_cumsum_matrix is [globalExpertNum, rankSize]. A1 reserves the
    // conservative receive capacity rankSize * sendRows on every rank.
    const auto rankSize = dim("expert_cumsum_matrix", 1);
    const auto localExpertNum = dim("expert_cumsum_matrix", 0) / rankSize;

    op.output("recv_x")
        .like(op.input("expanded_x"))
        .shape({dim("expanded_x", 0) * rankSize, dim("expanded_x", 1)})
        .poolHint(MemoryPool::Recyclable);
    op.output("recv_scale")
        .like(op.input("expanded_scale"))
        .shape({dim("expanded_scale", 0) * rankSize,
                dim("expanded_scale", 1),
                dim("expanded_scale", 2)})
        .poolHint(MemoryPool::Recyclable);
    op.output("local_expert_cumsum")
        .shape({localExpertNum})
        .dtype(DType::I64)
        .poolHint(MemoryPool::Recyclable);
    op.output("local_active_experts")
        .shape({localExpertNum + cst(1)})
        .dtype(DType::I32)
        .poolHint(MemoryPool::Recyclable);

    const auto xBytes = dim("expanded_x", 0) * dim("expanded_x", 1);
    const auto alignedXBytes =
        ((xBytes + cst(kPayloadAlignment - 1)) / cst(kPayloadAlignment)) * cst(kPayloadAlignment);
    const auto scaleBytes = dim("expanded_scale", 0) * dim("expanded_scale", 1) * dim("expanded_scale", 2);
    op.workspace("comm_shmem")
        .shape({cst(kSyncBytes) + alignedXBytes + scaleBytes})
        .dtype(DType::U8)
        .poolHint(MemoryPool::ShmemRecyclable);

    // Communication side effects are not expressible through ordinary tensor
    // reads, so keep conservative inter-op dependencies.
    op.coarse();
    op.skipPreDispatch();
    return op;
}

std::vector<blade::TileSize> MoeDispatchTilingFunc(
    const OpTilingContext &ctx,
    MoeDispatchTilingData &tilingData)
{
    const auto &xShape = ctx.inputs[0].shape;
    const auto &scaleShape = ctx.inputs[1].shape;
    const auto &cumsumShape = ctx.inputs[2].shape;

    if (xShape.size() != 2 || scaleShape.size() != 3 || cumsumShape.size() != 2) {
        throw std::runtime_error("moe_dispatch expects expanded_x[rows,H], "
                                 "expanded_scale[rows,H/64,2], and cumsum[E,P]");
    }

    tilingData.rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));
    tilingData.rankSize = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank_size", cumsumShape[1]));
    tilingData.globalExpertNum = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("global_expert_num", cumsumShape[0]));

    if (ctx.inputs[0].dtype != DType::FP8_E4M3 ||
        ctx.inputs[1].dtype != DType::FP8_E8M0 ||
        ctx.inputs[2].dtype != DType::I64 ||
        tilingData.rankSize == 0 || tilingData.rankSize > kMaxRankSize ||
        tilingData.rank >= tilingData.rankSize ||
        tilingData.globalExpertNum == 0 ||
        tilingData.globalExpertNum % tilingData.rankSize != 0 ||
        static_cast<int64_t>(tilingData.rankSize) != cumsumShape[1] ||
        static_cast<int64_t>(tilingData.globalExpertNum) != cumsumShape[0] ||
        xShape[0] != scaleShape[0] || scaleShape[2] != 2 ||
        scaleShape[1] * 64 != xShape[1]) {
        throw std::runtime_error("invalid moe_dispatch dtype, rank, expert, or payload shapes");
    }

    tilingData.localExpertNum = tilingData.globalExpertNum / tilingData.rankSize;
    tilingData.sendRows = static_cast<uint32_t>(xShape[0]);
    tilingData.recvCapacityRows = tilingData.sendRows * tilingData.rankSize;
    tilingData.hiddenSize = static_cast<uint32_t>(xShape[1]);
    tilingData.scaleGroupsPerRow = static_cast<uint32_t>(scaleShape[1]);
    const uint64_t xBytes = static_cast<uint64_t>(tilingData.sendRows) * tilingData.hiddenSize;
    tilingData.stageScaleOffset = kSyncBytes +
        ((xBytes + kPayloadAlignment - 1) / kPayloadAlignment) * kPayloadAlignment;

    // One repeated tile per peer rank. All outputs share the same execution
    // tile range, so every output must expose the same repeated tile count.
    return {
        repeatedTile("recv_x",
            {static_cast<int64_t>(tilingData.recvCapacityRows), xShape[1]},
            tilingData.rankSize),
        repeatedTile("recv_scale",
            {static_cast<int64_t>(tilingData.recvCapacityRows), scaleShape[1], scaleShape[2]},
            tilingData.rankSize),
        repeatedTile("local_expert_cumsum",
            {static_cast<int64_t>(tilingData.localExpertNum)},
            tilingData.rankSize),
        repeatedTile("local_active_experts",
            {static_cast<int64_t>(tilingData.localExpertNum + 1)},
            tilingData.rankSize),
    };
}

} // namespace mk::operators

MK_DEFINE_OP(moe_dispatch,
    mk::operators::MoeDispatchTilingData,
    mk::operators::defineMoeDispatchSchema,
    mk::operators::MoeDispatchTilingFunc,
    {
        "moe_dispatch",
        "moe_dispatch",
        "./operators/moe_dispatch/kernel/moe_dispatch.cpp",
        blade::TileOpTypeVector,
    });
