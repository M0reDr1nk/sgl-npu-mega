#ifdef ENABLE_PLATFORM_A3
#include "register_all_reduce.h"
#include "op_host/allreduce_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;
blade::SchemaBuilder defineAllReduceSchema() {
    using namespace blade;
    auto op = schemaBuilder("all_reduce").inputs("x").outputs("y").workspaces("shmem_buf");
    // y 放普通 GM，不再强制 shmem
    op.output("y").like(op.input("x")).shape({dim("x", 0), dim("x", 1)}).poolHint(MemoryPool::Recyclable);
    // shmem_buf: 容纳数据拷贝区 + interData 区 (2x 输入大小)，框架在 shmem 上自动分配
    op.workspace("shmem_buf").like(op.input("x")).shape({dim("x", 0), dim("x", 1) * 2}).poolHint(MemoryPool::ShmemRecyclable);
    op.coarse();
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> AllReduceTilingFunc(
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

    return {blade::repeatedTile("y", {dim0, dim1}, rankSize)};
}

} // namespace mk::operators

MK_DEFINE_OP(all_reduce,
    mk::operators::AllReduceOpArgs,
    mk::operators::defineAllReduceSchema,
    mk::operators::AllReduceTilingFunc,
    {
        "allreduce_kernel", "all_reduce", "./operators/all_reduce/op_kernel/all_reduce.cpp", blade::TileOpTypeVector, true,
    }
);

#else

#include "register_all_reduce.h"
#include "op_host/allreduce_tiling.h"
#include "blade.h"
#include "common/mk_collective_sync_layout.h"
#include <stdexcept>

namespace mk::operators {

using namespace blade;
namespace {
constexpr int64_t kFlagStride = static_cast<int64_t>(mk_collective::kFlagStride);
constexpr int64_t kMaxRank = static_cast<int64_t>(mk_collective::kMaxRank);

void fillAllReduceTiling(
    const OpTilingContext &ctx,
    AllReduceOpArgs &opArgs)
{
    const auto &inputShape = ctx.inputs[0].shape;
    int64_t tokenCount = inputShape[0];
    int64_t rowSize = inputShape[1];

    uint32_t rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));
    uint32_t rankSize = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank_size", 1));
    if (rankSize > mk_collective::kMaxRank) {
        throw std::runtime_error("all_reduce rank_size exceeds collective sync layout");
    }

    opArgs.tilingData.len = static_cast<uint32_t>(tokenCount * rowSize);
    opArgs.tilingData.rowSize = static_cast<uint32_t>(rowSize);
    opArgs.tilingData.rank = rank;
    opArgs.tilingData.rankSize = rankSize;
    opArgs.tilingData.useDoubleBank = 0;
    opArgs.tilingData.onehotColumns = 1;
}
} // namespace

blade::SchemaBuilder defineAllReduceOnehotSchema() {
    using namespace blade;
    auto op = schemaBuilder("all_reduce_onehot")
        .inputs("x")
        .outputs("y")
        .workspaces("stage_shmem", "sync_shmem");

    op.output("y")
        .like(op.input("x"))
        .shape({dim("x", 0), dim("x", 1)})
        .poolHint(MemoryPool::Recyclable);
    op.workspace("stage_shmem")
        .like(op.input("x"))
        .shape({dim("x", 0) * 2, dim("x", 1)})
        .poolHint(MemoryPool::ShmemRecyclable);
    // Double-bank onehot uses no done flags. The two-column layout uses
    // that band for extra ready flags and adds eight local epoch slots.
    op.workspace("sync_shmem")
        .shape({cst((mk_collective::syncSlotCount(static_cast<uint32_t>(kMaxRank))
            + kMaxRank) * kFlagStride)})
        .dtype(DType::I32)
        .poolHint(MemoryPool::ShmemPersistent);
    // Aligned chunks own disjoint ranges. RepeatedTile covers the whole
    // tensor when a flat chunk can cross rows.
    op.outputTile("y").tileDims("m", "n")
        .reads("x", {axismap::dim("m"), axismap::dim("n")});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> AllReduceOnehotTilingFunc(
    const OpTilingContext &ctx,
    AllReduceOpArgs &opArgs)
{
    fillAllReduceTiling(ctx, opArgs);
    const auto &inputShape = ctx.inputs[0].shape;
    const int64_t tokenCount = inputShape[0];
    const int64_t rowSize = inputShape[1];
    const int64_t rankSize = ctx.attrs.get<int64_t>("rank_size", 1);
    if (ctx.attrs.get<int64_t>("double_bank", 0) != 0) {
        if (tokenCount != 8 || rowSize != 6144 || rankSize != 8 ||
            ctx.inputs[0].dtype != DType::BF16) {
            throw std::runtime_error("Double-bank onehot requires BF16 [8, 6144] TP8");
        }
        const auto columns = ctx.attrs.get<int64_t>("onehot_columns", 1);
        if (columns != 1 && columns != 2) {
            throw std::runtime_error("Invalid Q8 onehot column partition");
        }
        opArgs.tilingData.useDoubleBank = 1;
        opArgs.tilingData.onehotColumns = static_cast<uint32_t>(columns);
        return {blade::TileSize{"y", std::vector<int64_t>{1, rowSize / columns}}};
    }
    return {blade::repeatedTile("y", {tokenCount, rowSize}, rankSize)};
}

} // namespace mk::operators

MK_DEFINE_OP(all_reduce_onehot,
    mk::operators::AllReduceOpArgs,
    mk::operators::defineAllReduceOnehotSchema,
    mk::operators::AllReduceOnehotTilingFunc,
    {
        "allreduce_kernel", "all_reduce",
        "./operators/all_reduce/op_kernel/all_reduce.cpp", blade::TileOpTypeVector, true,
    }
);

namespace mk::operators {

using namespace blade;
blade::SchemaBuilder defineAllReducePublishSchema() {
    using namespace blade;
    auto op = schemaBuilder("all_reduce_publish")
        .inputs("x")
        .outputs("stage", "sync");

    // stage lives in the symmetric heap so peers can shmem_ptr it.
    op.output("stage")
        .like(op.input("x"))
        .shape({dim("x", 0), dim("x", 1)})
        .poolHint(MemoryPool::ShmemRecyclable);

    op.output("sync")
        .shape({cst(mk_collective::syncSlotCount(static_cast<uint32_t>(kMaxRank)) * kFlagStride)})
        .dtype(DType::I32)
        .poolHint(MemoryPool::ShmemPersistent);

    // Fine-grained: one tile per chunk, and each chunk is a token-row block
    // (M-dimension split) whenever rankSize divides the token count — see
    // AllReducePublishTilingFunc. Publish tile p then stages only rows
    // [p*M/R, (p+1)*M/R) and needs only those rows of x, so the matmul→publish
    // edge is per-chunk instead of the old all-to-all.
    op.outputTile("stage").tileDims("m", "n")
        .reads("x", {axismap::dim("m"), axismap::all()});
    // sync carries this chunk's ready/done/epoch flag slots only; those writes
    // follow the same chunk's stage copy, so the x→publish dependency is
    // already expressed by stage's region map. Declaring no reads() keeps the
    // flag buffer out of the tile graph.
    op.outputTile("sync").tileDims("s");
    op.inlineSync();
    return op;
}

blade::SchemaBuilder defineAllReduceConsumeSchema() {
    using namespace blade;
    auto op = schemaBuilder("all_reduce_consume")
        .inputs("stage", "sync")
        .outputs("y");

    op.output("y")
        .like(op.input("stage"))
        .shape({dim("stage", 0), dim("stage", 1)})
        .poolHint(MemoryPool::Recyclable);

    // Consume tile p reduces exactly the stage rows its y tile writes
    // (M-slice spans from AllReduceConsumeTilingFunc), so consume→downstream
    // is per-chunk. The publish→consume edge deliberately stays all-to-all:
    // the "every local publish tile finished before any local consume tile
    // starts" barrier is a load-bearing FIFO-deadlock guard. Consume tiles
    // spin on peer-ready flags inside the kernel; with per-chunk edges a
    // consume tile queued in an AIV ring ahead of a still-pending publish
    // tile would block that publish forever (the hazard the publish/consume
    // op split removed — see docs/a5_collective_hang_investigation.md).
    // publish→consume is therefore declared as a full read of stage.
    op.outputTile("y").tileDims("m", "n")
        .reads("stage", {axismap::all(), axismap::all()});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> AllReducePublishTilingFunc(
    const OpTilingContext &ctx,
    AllReduceOpArgs &opArgs)
{
    fillAllReduceTiling(ctx, opArgs);
    const auto &inputShape = ctx.inputs[0].shape;
    const int64_t tokenCount = inputShape[0];
    const int64_t rowSize = inputShape[1];
    const int64_t rankSize = ctx.attrs.get<int64_t>("rank_size", 1);
    // Every output of one op must have the same tile count.  sync is not
    // spatially tiled; repeat the full flag buffer once per chunk so it
    // matches stage's rankSize tiles.
    const int64_t syncElems =
        static_cast<int64_t>(mk_collective::syncSlotCount(static_cast<uint32_t>(kMaxRank))) *
        kFlagStride;
    // M-dimension split: when rankSize divides the token count, the kernel's
    // flat chunks (GetOneShotChunkInfo) are whole token-row blocks — tile
    // stage as M-slices so the tile graph sees each tile's real write region
    // and orders upstream tiles per chunk.
    if (tokenCount % rankSize == 0) {
        return {
            blade::TileSize{"stage", std::vector<int64_t>{tokenCount / rankSize, rowSize}},
            blade::repeatedTile("sync", {syncElems}, rankSize),
        };
    }
    return {
        blade::repeatedTile("stage", {tokenCount, rowSize}, rankSize),
        blade::repeatedTile("sync", {syncElems}, rankSize),
    };
}

std::vector<blade::TileSize> AllReduceConsumeTilingFunc(
    const OpTilingContext &ctx,
    AllReduceOpArgs &opArgs)
{
    fillAllReduceTiling(ctx, opArgs);
    const auto &stageShape = ctx.inputs[0].shape;
    const int64_t tokenCount = stageShape[0];
    const int64_t rowSize = stageShape[1];
    const int64_t rankSize = ctx.attrs.get<int64_t>("rank_size", 1);
    // M-dimension split (see AllReducePublishTilingFunc): chunk p is rows
    // [p*M/R, (p+1)*M/R), matching what allreduce_consume_stage writes to y.
    if (tokenCount % rankSize == 0) {
        return {blade::TileSize{"y", std::vector<int64_t>{tokenCount / rankSize, rowSize}}};
    }
    return {blade::repeatedTile("y", {tokenCount, rowSize}, rankSize)};
}

} // namespace mk::operators

MK_DEFINE_OP(all_reduce_publish,
    mk::operators::AllReduceOpArgs,
    mk::operators::defineAllReducePublishSchema,
    mk::operators::AllReducePublishTilingFunc,
    {
        "allreduce_publish_kernel", "all_reduce",
        "./operators/all_reduce/op_kernel/all_reduce.cpp", blade::TileOpTypeVector, false,
    }
);

MK_DEFINE_OP(all_reduce_consume,
    mk::operators::AllReduceOpArgs,
    mk::operators::defineAllReduceConsumeSchema,
    mk::operators::AllReduceConsumeTilingFunc,
    {
        "allreduce_consume_kernel", "all_reduce",
        "./operators/all_reduce/op_kernel/all_reduce.cpp", blade::TileOpTypeVector, false,
    }
);
#endif

#ifdef ENABLE_PLATFORM_A5
namespace mk::operators {
using namespace blade;
blade::SchemaBuilder defineRsagStageSchema() {
    auto op = schemaBuilder("all_reduce_rsag_stage").inputs("x").outputs("stage", "state").workspaces("arena");
    // stage: this PE's full input, first half of the shared arena.
    op.output("stage").like(op.input("x")).shape({dim("x", 0), dim("x", 1)}).poolHint(MemoryPool::ShmemRecyclable);
    op.output("state").shape({cst(4 * 8 * ALL_REDUCE_SYNC_FLAG_STRIDE)})
        .dtype(DType::I32).poolHint(MemoryPool::ShmemPersistent);
    // arena: rows [0, M) hold the staged input; rows [M, M + M/8) hold this
    // PE's reduced shard (scatter writes at io + len, gather reads it back).
    // Shared ShmemRecyclable tensors alias one slot sized by the largest, so
    // this workspace is what reserves the 2*M rows.
    op.workspace("arena").like(op.input("x")).shape({dim("x", 0) * 2, dim("x", 1)}).poolHint(MemoryPool::ShmemRecyclable);
    op.outputTile("stage").tileDims("m", "n").reads("x", {axismap::all(), axismap::all()});
    op.outputTile("state").tileDims("s").reads("x", {axismap::all(), axismap::all()});
    op.inlineSync();
    return op;
}

blade::SchemaBuilder defineRsagScatterSchema() {
    auto op = schemaBuilder("all_reduce_rsag_scatter").inputs("stage", "state").outputs("owned");
    // owned is a handle to the common arena: M/8 shard rows, split over
    // rankSize scatter tiles as evenly as possible (irregular tile sizes).
    // The device accesses the shard at +len BF16 elements, beyond the full
    // input in the first half.
    op.output("owned").like(op.input("stage")).shape({dim("stage", 0) / 8, dim("stage", 1)}).poolHint(MemoryPool::ShmemRecyclable);
    op.outputTile("owned").tileDims("m", "n")
        .reads("stage", {axismap::all(), axismap::all()}).reads("state", {axismap::all()});
    op.inlineSync();
    return op;
}

blade::SchemaBuilder defineRsagPublishSchema() {
    auto op = schemaBuilder("all_reduce_rsag_publish").inputs("owned", "state").outputs("published");
    op.output("published").shape({cst(1)}).dtype(DType::I32).poolHint(MemoryPool::Recyclable);
    op.outputTile("published").tileDims("s")
        .reads("owned", {axismap::all(), axismap::all()}).reads("state", {axismap::all()});
    op.inlineSync();
    return op;
}

blade::SchemaBuilder defineRsagGatherSchema() {
    auto op = schemaBuilder("all_reduce_rsag_gather").inputs("owned", "state", "published").outputs("y");
    // y rebuilds the full [M,6144] result from the rankSize shards.
    op.output("y").like(op.input("owned")).shape({dim("owned", 0) * 8, dim("owned", 1)}).poolHint(MemoryPool::Recyclable);
    op.outputTile("y").tileDims("m", "n").reads("owned", {axismap::all(), axismap::all()})
        .reads("state", {axismap::all()}).reads("published", {axismap::all()});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> RsagTiling(const OpTilingContext &ctx, AllReduceOpArgs &args) {
    // stage/scatter see the full [M,6144] input; publish/gather see the
    // [M/8,6144] shard and must multiply the row count back by rankSize.
    const bool fullInput = ctx.type == "all_reduce_rsag_stage" ||
        ctx.type == "all_reduce_rsag_scatter";
    const auto &shape = ctx.inputs[0].shape;
    const int64_t rankSize = ctx.attrs.get<int64_t>("rank_size", 1);
    const int64_t localRows = shape.size() > 0 ? shape[0] : 0;
    const int64_t rowSize = shape.size() > 1 ? shape[1] : 1;
    const int64_t totalRows = fullInput ? localRows : localRows * rankSize;
    // Every PE owns an equal contiguous shard (M/rankSize rows), so M must be
    // a multiple of rankSize. The shard is spread over rankSize scatter tiles
    // as evenly as possible, which needs at least one row per tile: M >=
    // rankSize**2 = 64 for TP8.
    if (ctx.inputs[0].dtype != DType::BF16 || shape.size() != 2 || rankSize != 8 ||
        rowSize != 6144 || totalRows % rankSize != 0 ||
        totalRows < rankSize * rankSize) {
        throw std::invalid_argument(
            "RSAG requires TP8 BF16 [M,6144] with M a multiple of 8 and M >= 64");
    }
    args.tilingData.len = static_cast<uint32_t>(totalRows * rowSize);
    args.tilingData.rowSize = static_cast<uint32_t>(rowSize);
    args.tilingData.rank = ctx.attrs.get<int64_t>("rank", 0);
    args.tilingData.rankSize = 8;
    // rankSize tiles per collective: stage chunks and gather shards cover
    // M/rankSize rows; scatter splits that shard over rankSize tiles.
    const int64_t shardRows = totalRows / rankSize;
    const int64_t stateElements = 4 * 8 * ALL_REDUCE_SYNC_FLAG_STRIDE;
    if (ctx.type == "all_reduce_rsag_stage")
        return {blade::TileSize{"stage", std::vector<int64_t>{shardRows, rowSize}},
                blade::TileSize{"state", std::vector<int64_t>{stateElements / rankSize}}};
    if (ctx.type == "all_reduce_rsag_scatter") {
        // Irregular split (sizes, not offsets): the first shardRows % rankSize
        // tiles take one extra row. The kernel re-derives the same runs with
        // RsagScatterTileRows/RsagScatterTileRowOffset.
        std::vector<std::vector<int64_t>> splits(2);
        splits[0].reserve(static_cast<size_t>(rankSize));
        for (int64_t tile = 0; tile < rankSize; ++tile) {
            splits[0].push_back(static_cast<int64_t>(RsagScatterTileRows(
                static_cast<uint32_t>(shardRows), static_cast<uint32_t>(rankSize),
                static_cast<uint32_t>(tile))));
        }
        splits[1].push_back(rowSize);
        return {blade::TileSize{"owned", std::move(splits)}};
    }
    if (ctx.type == "all_reduce_rsag_publish")
        return {blade::TileSize{"published", std::vector<int64_t>{1}}};
    return {blade::TileSize{"y", std::vector<int64_t>{shardRows, rowSize}}};
}
}

MK_DEFINE_OP(all_reduce_rsag_stage, mk::operators::AllReduceOpArgs,
    mk::operators::defineRsagStageSchema, mk::operators::RsagTiling,
    {"allreduce_rsag_stage_kernel", "all_reduce", "./operators/all_reduce/op_kernel/all_reduce.cpp", blade::TileOpTypeVector, true});
MK_DEFINE_OP(all_reduce_rsag_scatter, mk::operators::AllReduceOpArgs,
    mk::operators::defineRsagScatterSchema, mk::operators::RsagTiling,
    {"allreduce_rsag_scatter_kernel", "all_reduce", "./operators/all_reduce/op_kernel/all_reduce.cpp", blade::TileOpTypeVector, true});
MK_DEFINE_OP(all_reduce_rsag_publish, mk::operators::AllReduceOpArgs,
    mk::operators::defineRsagPublishSchema, mk::operators::RsagTiling,
    {"allreduce_rsag_publish_kernel", "all_reduce", "./operators/all_reduce/op_kernel/all_reduce.cpp", blade::TileOpTypeVector, true});
MK_DEFINE_OP(all_reduce_rsag_gather, mk::operators::AllReduceOpArgs,
    mk::operators::defineRsagGatherSchema, mk::operators::RsagTiling,
    {"allreduce_rsag_gather_kernel", "all_reduce", "./operators/all_reduce/op_kernel/all_reduce.cpp", blade::TileOpTypeVector, true});
#endif
