#include "register_matmul.h"

#include <algorithm>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

using namespace blade;

static blade::SchemaBuilder defineMatmulSchema() {
    using namespace blade;
    auto op = schemaBuilder("Matmul").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    // op.coarse();
    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {axismap::dim("m"), axismap::all()})
        .reads("B", {axismap::all(), axismap::dim("n")});
    op.inlineSync();
    return op;
}

void DefaultTilingStrategy(int m, int n, int k, int l1m_block, int l1n_block, int l1k_block, uint64_t& tm, uint64_t& tn) {
    // Cap initial tile sizes to dimension sizes to avoid tile > dim
    tm = std::min(l1m_block, m);
    if ((n / l1n_block) > 24) {
        tn = (n / 24 + 128 - 1) / 128 * 128;
    } else {
        tn = std::min(l1n_block, n);
    }
    tn = std::min((int)tn, n);
    // Ceiling division ensures tilesN >= 1 (since tn <= n after capping)
    int tilesN = (n + (int)tn - 1) / (int)tn;
    if (tilesN > 0 && tilesN <= 12) {
        int tilesM = 24 / tilesN;
        // Cap tilesM so that TM >= l1m_block, avoiding tiles too small for hardware MMAD
        int maxTilesM = (m + l1m_block - 1) / l1m_block;
        tilesM = std::min(tilesM, maxTilesM);
        if (tilesM > 0) {
            tm = (m + tilesM - 1) / tilesM; // 低时延场景BS很小，优先切N再切M
            tm = std::min((int)tm, m);
        }
    }
    return;
}

void TilingStrategyLmHead(int m, int n, int k, int l1m_block, int l1n_block, int l1k_block, uint64_t& tm, uint64_t& tn) {
    // lmhead的N较大，可以只切N
    tm = std::min(l1m_block, m);
    if ((n / l1n_block) > 22) {
        tn = (n / 22 + 128 - 1) / 128 * 128;
    } else {
        tn = std::min(l1n_block, n);
    }
    tn = std::min((int)tn, n);
    return;
}

static std::vector<blade::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];

    // total_tiles attr: when >= 1, override DefaultTilingStrategy by deriving
    // TM/TN from the requested total tile count.
    int64_t attrTileCount = ctx.attrs.get<int64_t>("tile_count", -1);
    if (attrTileCount >= 1) {
        mk_err("[MatmulF32Bf16TilingFunc]attrTileCount is not used!");
    }
    DefaultTilingStrategy(tilingData.M,tilingData.N,tilingData.K, 64, 256, 256, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}

static std::vector<blade::TileSize> MatmulQKVTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    DefaultTilingStrategy(tilingData.M,tilingData.N,tilingData.K, 32, 128, 512, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}

static std::vector<blade::TileSize> MatmulGateTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    DefaultTilingStrategy(tilingData.M,tilingData.N,tilingData.K, 16, 16, 1024, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}

static std::vector<blade::TileSize> MatmulLmHeadTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    TilingStrategyLmHead(tilingData.M,tilingData.N,tilingData.K, 64, 256, 256, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};

    return {{"C", sizes}};
}

static blade::SchemaBuilder defineMatmulQkvSchema() {
    using namespace blade;
    auto op = schemaBuilder("matmul_qkv").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {axismap::dim("m"), axismap::all()})
        .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

static blade::SchemaBuilder defineMatmulGateSchema() {
    using namespace blade;
    auto op = schemaBuilder("matmul_gate").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {axismap::dim("m"), axismap::all()})
        .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

static blade::SchemaBuilder defineMatmulLmHeadSchema() {
    using namespace blade;
    auto op = schemaBuilder("matmul_lmhead").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {axismap::dim("m"), axismap::all()})
        .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

} // namespace mk::operators

MK_DEFINE_OP(Matmul,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulSchema,
    mk::operators::MatmulTilingFunc,
    {
        "tiled_matmul",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        MK_KernelType::CUBE,
    }
);

// matmul_qkv: same schema shape as Matmul, but uses the tiled_matmul_qkv_mk kernel
// (L1TileShape 32x128x512, optimized for small M like QKV projection)
MK_DEFINE_OP(matmul_qkv,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulQkvSchema,
    mk::operators::MatmulQKVTilingFunc,
    {
        "tiled_matmul_qkv_mk",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        MK_KernelType::CUBE,
    }
);

// matmul_gate: same schema shape as Matmul, but uses the tiled_matmul_gate_mk kernel
// (L1TileShape optimized for gate projection: M=num_tokens, N=num_experts, K=hidden_size)
MK_DEFINE_OP(matmul_gate,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulGateSchema,
    mk::operators::MatmulGateTilingFunc,
    {
        "tiled_matmul_gate_mk",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        MK_KernelType::CUBE,
    }
);

MK_DEFINE_OP(matmul_lmhead,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulLmHeadSchema,
    mk::operators::MatmulLmHeadTilingFunc,
    {
        "tiled_matmul_columnmajor",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        MK_KernelType::CUBE,
    }
);