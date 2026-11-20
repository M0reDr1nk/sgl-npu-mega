#include "register_matmulA5.h"

#include <algorithm>
#include <stdexcept>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

static mk::SchemaBuilder defineMatmulSchema() {
    using namespace mk;
    auto op = schemaBuilder("MatmulA5").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.coarse();
    // todo, due to reshape
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

static mk::SchemaBuilder defineMatmulF32Bf16Schema() {
    using namespace mk;
    // MoE router / gate: A=[M,K](BF16) x B=[N,K](BF16, column-major) -> C=[M,N](FP32)
    auto op = schemaBuilder("MatmulA5F32Bf16").inputs("A", "B").outputs("C");
    op.output("C")
        .like(op.input("A"))
        .dtype(DType::F32)
        .shape({dim("A", 0), dim("B", 0)});
    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {axismap::dim("m"), axismap::all()})
        // Router weight is stored as [N, K].  Its first dimension maps to
        // output N; the kernel views the same storage as logical [K, N]
        // column-major.
        .reads("B", {axismap::dim("n"), axismap::all()});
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

static std::vector<mk::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    DefaultTilingStrategy(tilingData.M,tilingData.N,tilingData.K, 64, 256, 256, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};

    return {{"C", sizes}};
}

static std::vector<mk::TileSize> MatmulF32Bf16TilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    // MoE router / gate contract: BF16 A x BF16 B (column-major) -> FP32 C.
    if (ctx.inputs.size() != 2 || ctx.outputs.size() != 1 ||
        ctx.inputs[0].dtype != DType::BF16 || ctx.inputs[1].dtype != DType::BF16 ||
        ctx.outputs[0].dtype != DType::F32) {
        throw std::runtime_error("matmulA5_f32_bf16 requires BF16,BF16 -> FP32");
    }
    // B is the router weight [N, K] stored column-major, so N = B.shape[0], K = B.shape[1].
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[0];
    tilingData.K = ctx.inputs[1].shape[1];
    uint64_t totalTiles = 0;
    
    if (tilingData.M <= 16) {
        if (tilingData.N <= 512 && tilingData.K >= 2048) {
            totalTiles = ((tilingData.N + 16 - 1) / 16);
        }  else if (tilingData.N <= 512 && tilingData.K <= 512) {
            totalTiles = ((tilingData.N + 16 - 1) / 16);
        } else if (tilingData.N == 6144 && tilingData.K == 6144) {
            totalTiles = ((tilingData.N + 192 - 1) / 192);
        } else if (tilingData.N == 19360 && tilingData.K == 6144) {
            totalTiles = ((tilingData.N + 304 - 1) / 304);
        }else {
            totalTiles = ((tilingData.N + 128 - 1) / 128);
        } 
    } else {
        totalTiles = (tilingData.M + 64 - 1) / 64 * 
                     ((tilingData.N + 128 - 1) / 128);
    }
    
    return {mk::repeatedTile("C", {static_cast<int64_t>(tilingData.M),
                                   static_cast<int64_t>(tilingData.N)},
                             static_cast<int64_t>(totalTiles))};
}

static std::vector<mk::TileSize> MatmulQKVTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    DefaultTilingStrategy(tilingData.M,tilingData.N,tilingData.K, 32, 128, 512, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}

static std::vector<mk::TileSize> MatmulGateTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    DefaultTilingStrategy(tilingData.M,tilingData.N,tilingData.K, 16, 16, 1024, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}

static std::vector<mk::TileSize> MatmulLmHeadTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[0];
    tilingData.K = ctx.inputs[1].shape[1];
    
    uint64_t totalTiles = 0;
    
    if (tilingData.M <= 16) {
        if (tilingData.N <= 512 && tilingData.K >= 2048) {
            totalTiles = ((tilingData.N + 16 - 1) / 16);
        }  else if (tilingData.N <= 512 && tilingData.K <= 512) {
            totalTiles = ((tilingData.N + 16 - 1) / 16);
        } else if (tilingData.N == 6144 && tilingData.K == 6144) {
            totalTiles = ((tilingData.N + 192 - 1) / 192);
        } else if (tilingData.N == 19360 && tilingData.K == 6144) {
            totalTiles = ((tilingData.N + 304 - 1) / 304);
        }else {
            totalTiles = ((tilingData.N + 128 - 1) / 128);
        } 
    } else {
        totalTiles = (tilingData.M + 64 - 1) / 64 * 
                     ((tilingData.N + 128 - 1) / 128);
    }
    
    return {mk::repeatedTile("C", {static_cast<int64_t>(tilingData.M),
                                   static_cast<int64_t>(tilingData.N)},
                             static_cast<int64_t>(totalTiles))};
}

static mk::SchemaBuilder defineMatmulQkvSchema() {
    using namespace mk;
    auto op = schemaBuilder("matmul_qkv").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.coarse();
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

static mk::SchemaBuilder defineMatmulGateSchema() {
    using namespace mk;
    auto op = schemaBuilder("matmul_gate").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.coarse();
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

static mk::SchemaBuilder defineMatmulLmHeadSchema() {
    using namespace mk;
    auto op = schemaBuilder("matmul_lmhead").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).dtype(DType::BF16).shape({dim("A", 0), dim("B", 0)});
    op.coarse();
    return op;
}

} // namespace mk::operators


MK_DEFINE_OP(matmulA5,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulSchema,
    mk::operators::MatmulTilingFunc,
    {
        "tiled_matmulA5",
        "matmulA5",
        "./operators/matmulA5/kernel/matmulA5.cpp",
        MK_KernelType::CUBE,
    }
);

// // matmul_qkv: same schema shape as Matmul, but uses the tiled_matmul_qkv_mk kernel
// // (L1TileShape 32x128x512, optimized for small M like QKV projection)
// MK_DEFINE_OP(matmul_qkv,
//     mk::operators::MatmulOpArgs,
//     mk::operators::defineMatmulQkvSchema,
//     mk::operators::MatmulQKVTilingFunc,
//     {
//         "tiled_matmul_qkv_mk",
//         "matmul",
//         "./operators/matmul/kernel/matmul.cpp",
//         MK_KernelType::CUBE,
//     }
// );

// // matmul_gate: same schema shape as Matmul, but uses the tiled_matmul_gate_mk kernel
// // (L1TileShape optimized for gate projection: M=num_tokens, N=num_experts, K=hidden_size)
// MK_DEFINE_OP(matmul_gate,
//     mk::operators::MatmulOpArgs,
//     mk::operators::defineMatmulGateSchema,
//     mk::operators::MatmulGateTilingFunc,
//     {
//         "tiled_matmul_gate_mk",
//         "matmul",
//         "./operators/matmul/kernel/matmul.cpp",
//         MK_KernelType::CUBE,
//     }
// );

MK_DEFINE_OP(matmul_lmheadA5,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulLmHeadSchema,
    mk::operators::MatmulLmHeadTilingFunc,
    {
        "tiled_matmul_columnmajorA5",
        "matmulA5",
        "./operators/matmul/kernel/matmulA5.cpp",
        MK_KernelType::CUBE,
    }
);

MK_DEFINE_OP(matmulA5_f32_bf16,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulF32Bf16Schema,
    mk::operators::MatmulF32Bf16TilingFunc,
    {
        "tiled_matmulA5_f32_bf16",
        "matmulA5",
        "./operators/matmulA5/kernel/matmulA5.cpp",
        MK_KernelType::CUBE,
    }
);
