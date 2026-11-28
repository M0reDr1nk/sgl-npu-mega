#include "register_matmulA5.h"
#include "../../common/matmul_dispatch_tiling.h"

#include <algorithm>
#include <stdexcept>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

using namespace blade;

static blade::SchemaBuilder defineMatmulSchema() {
    using namespace blade;
    auto op = schemaBuilder("MatmulA5").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.coarse();
    op.inlineSync();
    // todo, due to reshape
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

static blade::SchemaBuilder defineMatmulF32Bf16Schema() {
    using namespace blade;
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
    op.inlineSync();
    return op;
}

void DefaultTilingStrategy(int m, int n, int k, int l1m_block, int l1n_block, int l1k_block, uint64_t& tm, uint64_t& tn) {
    // Cap initial tile sizes to dimension sizes to avoid tile > dim
#ifdef ENABLE_PLATFORM_A3
    constexpr int max_aic = 24;
#else
    constexpr int max_aic = 32;
#endif
    tm = std::min(l1m_block, m);
    if ((n / l1n_block) > max_aic) {
        tn = (n / max_aic + 128 - 1) / 128 * 128;
    } else {
        tn = std::min(l1n_block, n);
    }
    tn = std::min((int)tn, n);
    // Ceiling division ensures tilesN >= 1 (since tn <= n after capping)
    int tilesN = (n + (int)tn - 1) / (int)tn;
    if (tilesN > 0 && tilesN <= (max_aic / 2)) {
        int tilesM = max_aic / tilesN;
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

static std::vector<blade::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    DefaultTilingStrategy(tilingData.M,tilingData.N,tilingData.K, 64, 256, 256, tilingData.TM,tilingData.TN);
    // tiled_matmulA5_impl dispatches L1ConfigBalanced (M-tile 16, TN 128).
    // TM/TN must match the kernel tile exactly or the host tile grid
    // desynchronizes from the kernel block grid.
    tilingData.TM = std::min<uint64_t>(tilingData.TM, 16);
    tilingData.TN = std::min<uint64_t>(128, tilingData.N);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};

    return {{"C", sizes}};
}

namespace {
// Largest value from supported[] that is <= tn. The kernel dispatch only has
// exact-match branches for these TN values; the Regular-tiling tile graph
// derives exact tile dependencies from the host TM/TN, so the kernel block
// grid must stay identical to the host tile grid — TN may never fall outside
// this set.
int64_t clampToSupportedTN(int64_t tn, const int64_t *supported, size_t count)
{
    for (size_t i = count; i > 0; --i) {
        if (tn >= supported[i - 1]) {
            return supported[i - 1];
        }
    }
    return supported[0];
}

// Exact-match TN branches in tiled_matmulA5_f32_bf16_impl (op_kernel/matmulA5.cpp).
const int64_t kF32Bf16SupportedTN[] = {16, 32, 64, 128, 192, 256, 320};
// Exact-match TN branches in tiled_matmul_columnmajorA5_impl (op_kernel/matmulA5.cpp).
const int64_t kColumnMajorSupportedTN[] = {16, 32, 64, 128, 192, 256, 320, 608};
} // namespace

static std::vector<blade::TileSize> MatmulF32Bf16TilingFunc(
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
    int align_n = 32;
    int num_cores = ctx.attrs.get<int64_t>("tile_count", 32);
    if (tilingData.N <= align_n * num_cores * 2) {
        align_n = 16;
    }
    if (tilingData.M <= 16) {
        int tn = (tilingData.N + num_cores - 1) / num_cores;
        tn = (tn + align_n - 1) / align_n * align_n;
        if (tn < align_n) {
            tn = align_n;
        }
        totalTiles = ((tilingData.N + tn - 1) / tn);
        tilingData.TM = tilingData.M;
        tilingData.TN = tn;
    } else {
        tilingData.TM = 16;
        int mTiles = (tilingData.M + tilingData.TM - 1) / tilingData.TM; // ceil: kernel M-tile is 16
        if (mTiles > num_cores) {
            mTiles = num_cores;
            // Kernel M-tile is 16; a larger host TM desynchronizes the M grid.
            tilingData.TM = std::min<uint64_t>((tilingData.M + mTiles - 1) / mTiles, 16);
        }
        int nTiles = num_cores / mTiles;
        int tn = (tilingData.N + nTiles - 1) / nTiles;
        tn = (tn + align_n - 1) / align_n * align_n;
        if (tn < align_n) {
            tn = align_n;
        }
        tilingData.TN = tn;
    }
    tilingData.TN = clampToSupportedTN(
        tilingData.TN, kF32Bf16SupportedTN, sizeof(kF32Bf16SupportedTN) / sizeof(kF32Bf16SupportedTN[0]));
    tilingData.TN = std::min(tilingData.TN, tilingData.N);
    tilingData.TM = std::min(tilingData.TM, tilingData.M);
    // mk_err("[MatmulLmHeadTilingFunc]M:%d N:%d K:%d TM:%d TN:%d \n",
    //     tilingData.M, tilingData.N, tilingData.K,
    //     tilingData.TM, tilingData.TN
    // );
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
    tilingData.N = ctx.inputs[1].shape[0];
    tilingData.K = ctx.inputs[1].shape[1];
    
    uint64_t totalTiles = 0;
    int align_n = 32;
    int num_cores = ctx.attrs.get<int64_t>("tile_count", 32);
    if (tilingData.N <= align_n * num_cores * 2) {
        align_n = 16;
    }
    if (tilingData.M <= 16) {
        int tn = (tilingData.N + num_cores - 1) / num_cores;
        tn = (tn + align_n - 1) / align_n * align_n;
        if (tn < align_n) {
            tn = align_n;
        }
        totalTiles = ((tilingData.N + tn - 1) / tn);
        tilingData.TM = tilingData.M;
        tilingData.TN = tn;
    } else {
        tilingData.TM = 16;
        int mTiles = (tilingData.M + tilingData.TM - 1) / tilingData.TM; // ceil: kernel M-tile is 16
        if (mTiles > num_cores) {
            mTiles = num_cores;
            // Kernel M-tile is 16; a larger host TM desynchronizes the M grid.
            tilingData.TM = std::min<uint64_t>((tilingData.M + mTiles - 1) / mTiles, 16);
        }
        int nTiles = num_cores / mTiles;
        int tn = (tilingData.N + nTiles - 1) / nTiles;
        tn = (tn + align_n - 1) / align_n * align_n;
        if (tn < align_n) {
            tn = align_n;
        }
        tilingData.TN = tn;
    }
    tilingData.TN = clampToSupportedTN(
        tilingData.TN, kColumnMajorSupportedTN, sizeof(kColumnMajorSupportedTN) / sizeof(kColumnMajorSupportedTN[0]));
    tilingData.TN = std::min(tilingData.TN, tilingData.N);
    tilingData.TM = std::min(tilingData.TM, tilingData.M);
    // mk_err("[MatmulLmHeadTilingFunc]M:%d N:%d K:%d TM:%d TN:%d \n",
    //     tilingData.M, tilingData.N, tilingData.K,
    //     tilingData.TM, tilingData.TN
    // );
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}

static blade::SchemaBuilder defineMatmulQkvSchema() {
    using namespace blade;
    auto op = schemaBuilder("matmul_qkv").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.coarse();
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

static blade::SchemaBuilder defineMatmulGateSchema() {
    using namespace blade;
    auto op = schemaBuilder("matmul_gate").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.coarse();
    op.inlineSync();
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

static blade::SchemaBuilder defineMatmulLmHeadSchema() {
    using namespace blade;
    auto op = schemaBuilder("matmul_lmhead").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).dtype(DType::BF16).shape({dim("A", 0), dim("B", 0)});
    op.coarse();
    op.inlineSync();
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
