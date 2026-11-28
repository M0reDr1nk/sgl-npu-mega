#include "register_moe_metadata_exchange.h"

#include "blade.h"

#include <stdexcept>
#include <vector>

namespace mk::operators {

using namespace blade;
namespace {
using namespace moe_ep;
constexpr int64_t kMaxGlobalExperts = 4096;
} // namespace


blade::SchemaBuilder defineMoeMetadataExchangeSchema()
{
    using namespace blade;
    auto op = schemaBuilder("moe_metadata_exchange")
                  .inputs("local_expert_cumsum")
                  .outputs("expert_cumsum_matrix")
                  .workspaces("comm_shmem");

    op.output("expert_cumsum_matrix")
        .like(op.input("local_expert_cumsum"))
        .shape({dim("local_expert_cumsum", 0), attr("rank_size")})
        .dtype(DType::I64)
        .poolHint(MemoryPool::Recyclable);
    op.workspace("comm_shmem")
        .shape({cst(kSyncBytes) + dim("local_expert_cumsum", 0) * cst(sizeof(int64_t))})
        .dtype(DType::U8)
        .poolHint(MemoryPool::ShmemRecyclable);

    op.coarse();
    op.skipPreDispatch();
    return op;
}

std::vector<blade::TileSize> MoeMetadataExchangeTilingFunc(
    const OpTilingContext &ctx,
    MoeMetadataExchangeTilingData &tilingData)
{
    const auto &localCumsum = ctx.inputs[0];
    if (localCumsum.shape.size() != 1) {
        throw std::runtime_error(
            "moe_metadata_exchange expects local_expert_cumsum[E]");
    }
    tilingData.rank = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("rank", 0));
    tilingData.rankSize = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("rank_size", 1));
    tilingData.globalExpertNum = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("global_expert_num", localCumsum.shape[0]));

    if (localCumsum.dtype != DType::I64 || localCumsum.shape[0] <= 0 ||
        localCumsum.shape[0] > kMaxGlobalExperts ||
        tilingData.rankSize == 0 ||
        tilingData.rankSize > kMaxRankSize ||
        tilingData.rank >= tilingData.rankSize ||
        tilingData.globalExpertNum !=
            static_cast<uint32_t>(localCumsum.shape[0])) {
        throw std::runtime_error(
            "invalid moe_metadata_exchange dtype, shape, rank, or expert count");
    }

    // Metadata is tiny (normally 256 int64 values). One tile avoids multiple
    // cores updating different columns in the same output cache line.
    return {blade::TileSize{"expert_cumsum_matrix",
        std::vector<int64_t>{
            localCumsum.shape[0],
            static_cast<int64_t>(tilingData.rankSize)}}};
}

} // namespace mk::operators

MK_DEFINE_OP(moe_metadata_exchange,
    mk::operators::MoeMetadataExchangeTilingData,
    mk::operators::defineMoeMetadataExchangeSchema,
    mk::operators::MoeMetadataExchangeTilingFunc,
    {
        "moe_metadata_exchange",
        "moe_metadata_exchange",
        "./operators/moe_metadata_exchange/kernel/moe_metadata_exchange.cpp",
        blade::TileOpTypeVector,
    });
