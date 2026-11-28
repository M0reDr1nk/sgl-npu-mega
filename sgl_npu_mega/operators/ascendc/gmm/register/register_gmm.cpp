#include "register_gmm.h"

#include <algorithm>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

using namespace blade;

// ── 常量 (与 host SetMatMulTiling 对齐) ─────────────────────────────────────
constexpr uint64_t GMM_BASE_M = 256;
constexpr uint64_t GMM_BASE_N = 256;
constexpr uint64_t GMM_BASE_K = 64;
constexpr uint64_t GMM_STEP_KB = 4;
constexpr uint64_t GMM_GROUP_SIZE = 32; // MX per-32-K-block

// ── Schema (布局与 grouped_matmul_w4a8 对齐: 声明形式) ──────────────────────
// 输入 (ios 顺序, 与 op_kernel/gmm.cpp GmmIoIndex 对应):
//   X (A)           [M, K]                        FP8_E4M3  激活 (ND)
//   W (B)           [numGroups, K_blk, N_blk, 16, 32]  U8  权重 FP4 packed (NZ fractal)
//                    物理 = [g][kBlk][nBlk][n16][k32], 与 kernel 的 NZ 分型布局一致
//   antiquantScale  [numGroups, N, scaleK/2, 2]   FP8_E8M0  weight MX scale (scaleB)
//                    物理 = 每组 N*scaleK 字节连续 (scaleK/2,2 仅形状表达)
//   perTokenScale   [M, scaleK/2, 2]              FP8_E8M0  A MX scale (scaleA)
//                    物理 = M*scaleK 字节连续
//   groupList       [numGroups]                   INT64     cumsum (type 0)
// 输出:
//   Y (C)           [M, N]                        BF16      (ND)
// 注: W 用 U8 承载 packed FP4, 物理 NZ fractal 布局由 kernel 解释.
static blade::SchemaBuilder defineGmmSchema() {
    using namespace blade;
    auto op = schemaBuilder("tiled_gmm")
        .inputs("X", "W", "antiquantScale", "perTokenScale", "groupList")
        .outputs("Y");
    // Y: [M, N] BF16; M 来自 X dim0, N = W.dim2*W.dim3 = N_blk*16 (与 w4a8 一致)
    op.output("Y").dtype(DType::BF16).shape({dim("X", 0), dim("W", 2) * dim("W", 3)});
    op.outputTile("Y")
        .tileDims("em", "h")
        .reads("X", {axismap::all(), axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()})
        .reads("antiquantScale", {axismap::all(), axismap::all(), axismap::all(), axismap::all()})
        .reads("perTokenScale", {axismap::all(), axismap::all(), axismap::all()})
        .reads("groupList", {axismap::all()});
    op.skipPreDispatch();
    return op;
}

// ── TilingFunc ──────────────────────────────────────────────────────────────
// N-resplit 最简分支: 要求 N % (coreNum * baseN) == 0, 此时
//   mainBlockSize = baseN, mainBlockCount = N / baseN (总 N 块数), 所有 tail = 0.
// 多 tile 单组模型: Y 沿 M 切成 numGroups 个 tile (tile id == group idx), 每个 tile
// 由框架派到一组 AIC+AIV 上, kernel 入口用 tId 定位 group 并只处理该 group.
// 相比单 tile + controller 多组循环: 跨 group 无 AIC/AIV 竞态, 且天然并行.
// coreNum 固定 1: 每个 tile 在单个 AIC+AIV 上串行跑完该 group 的全部 N-block
// (controller 的多核 diagonal 遍历依赖 blockIdx, 与 megakernel tile 调度不兼容).
static std::vector<blade::TileSize> GmmTilingFunc(const OpTilingContext &ctx, GmmOpArgs &opArgs) {
    int64_t M = ctx.inputs[0].shape[0];
    int64_t K = ctx.inputs[0].shape[1];
    // W 声明为 5D [numGroups, K_blk, N_blk, 16, 32] (NZ fractal), N = N_blk*16
    int64_t numGroups = ctx.inputs[1].shape[0];
    int64_t N = ctx.inputs[1].shape[2] * ctx.inputs[1].shape[3];

    opArgs.M = static_cast<uint64_t>(M);
    opArgs.N = static_cast<uint64_t>(N);
    opArgs.K = static_cast<uint64_t>(K);
    opArgs.numGroups = static_cast<uint64_t>(numGroups);
    opArgs.groupSize = GMM_GROUP_SIZE;
    opArgs.baseM = GMM_BASE_M;
    opArgs.baseN = GMM_BASE_N;
    opArgs.baseK = GMM_BASE_K;
    opArgs.stepKb = GMM_STEP_KB;
    opArgs.groupListType = 0; // cumsum
    opArgs.hasBias = 0;

    // megakernel 无 blockIdx 概念, controller 多核对角遍历不适用 -> coreNum=1.
    opArgs.coreNum = 1;

    // N-resplit: 单核串行, mainBlockCount = N/baseN 个 N 块全部由该核顺序处理.
    opArgs.mainBlockSize = GMM_BASE_N;
    opArgs.mainBlockCount = (static_cast<uint64_t>(N) + GMM_BASE_N - 1) / GMM_BASE_N;
    opArgs.firstTailBlockCount = 0;
    opArgs.firstTailBlockSize = 0;
    opArgs.secondTailBlockCount = 0;
    opArgs.secondTailBlockSize = 0;

    // repeatedTile: 生成 numGroups 个 tile, 每个 tile 的 span 都是完整 [M,N],
    // 不按行数切 M、不按专家数平均分配. tile id 0..numGroups-1 即 group idx,
    // 具体切块完全由 kernel 侧按 groupList 的累加值选取 (参考 grouped_matmul_w4a8:
    //   groupIdx = tId; m = groupList[g] - groupList[g-1];
    //   A/C 行偏移 = groupList[g-1]).
    // 这样 group 大小可以不相等, 无 M % numGroups == 0 的限制.
    return {blade::repeatedTile("Y", {M, N}, numGroups)};
}

} // namespace mk::operators

MK_DEFINE_OP(tiled_gmm,
    mk::operators::GmmOpArgs,
    mk::operators::defineGmmSchema,
    mk::operators::GmmTilingFunc,
    {
        "tiled_gmm",
        "gmm",
        "./operators/gmm/kernel/gmm.cpp",
        blade::TileOpTypeMix,
    }
);
