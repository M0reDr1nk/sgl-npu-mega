/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * GMM (grouped matmul w4a8 / MXA8W4) megakernel 算子入口 —— AscendC Matmul API 实现.
 *
 * 移植自 grouped_matmul 仓库 op_kernel/grouped_matmul_apt.cpp 的 MXA8W4 非 blaze 路径:
 *   GMMWeightQuantResplitController<fp8, fp4, e8m0, ..., MXA8W4_NZNK, VEC_ANTIQUANT_CONFIG_DYNAMIC>
 *
 * 数据类型 (与 catlass 版 grouped_matmul_w4a8 一致):
 *   X (A)           [M, K]              FP8_E4M3   激活 (ND)
 *   W (B)           [numGroups, K, N]   FP4_E2M1   权重 (NZ, bTrans)
 *   antiquantScale  [numGroups, scaleK, N] FP8_E8M0 weight 的 MX scale (scaleB)
 *   perTokenScale   [M, scaleK]         FP8_E8M0   A 的 MX scale (scaleA), scaleK = CeilDiv(K,32)
 *   groupList       [numGroups]         INT64      cumsum (type 0)
 *   Y (C)           [M, N]              BF16       输出 (ND)
 * 计算: C = (perTokenScale ⊙ A) × (antiquantScale ⊙ dequant_W), MX per-32-K-block.
 *
 * 流水 (vcv/vector-antiquant):
 *   AIV: FP4 权重反量化为 FP8 写 L1 + E8M0 MX scale 处理
 *   AIC: FP8×FP8 MMAD (int32 累加)
 *   AIV: Y 反量化 -> BF16
 * 调度: GMMWeightQuantResplitController 内部 GetBlockIdx() + coreNum 对角遍历 group + N-resplit,
 *       1:2 AIC:AIV mix (AIV GetBlockIdx>>1).
 *
 * megakernel 约定: 入口 (ios, args, tId, tCnt); 单 tile 触发, 跨核并行由 controller 内部完成.
 *   ios 顺序: X, W, antiquantScale, perTokenScale, groupList, Y
 *   args 平铺 GmmOpArgs (见 register_gmm.h)
 */
#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#include "grouped_matmul_utils.h"
#include "grouped_matmul_tiling_data_apt.h"
// 必须先 include basic_block_config.h (含 WqmmConfig/QuantType/BasicBlockOffsetParam/
// VecAntiQuantConfig 等) 与 grouped_matmul_utils.h (含 TILING_TYPE/MKN_LIST_LEN/
// GetTensorAddr/CeilAlign 等公共工具), 再 include resplit_controller.h.
// 仅使用 resplit_controller + WeightQuantMatmulBasicBlock (vc 流水, MXA8W4),
// 不引入 basic_controller / vcv_basic_block (多余依赖).
#include "weight_quant_basic_block/basic_block_config.h"
#include "weight_quant_basic_block/grouped_matmul_weight_quant_resplit_controller.h"
#include "weight_quant_basic_block/weight_quant_basic_block.h"

using namespace AscendC;
using namespace matmul;
using namespace GROUPED_MATMUL;
using WeightQuantBatchMatmulV2::Arch35::MXA8W4_NZNK;
using WeightQuantBatchMatmulV2::Arch35::VecAntiQuantConfig;
using WeightQuantBatchMatmulV2::Arch35::WqmmConfig;
using WeightQuantBatchMatmulV2::Arch35::WeightQuantMatmulBasicBlock;

// ── ios[] 布局 (按 register_gmm schema 声明顺序) ─────────────────────────────
enum GmmIoIndex {
    IO_X = 0,              // A [M,K] FP8
    IO_W = 1,              // weight [numGroups,K,N] FP4
    IO_ANTIQUANT_SCALE = 2, // scaleB [numGroups,scaleK,N] E8M0
    IO_PER_TOKEN_SCALE = 3, // scaleA [M,scaleK] E8M0
    IO_GROUP_LIST = 4,     // [numGroups] I64
    IO_Y = 5,              // [M,N] BF16
};

// ── args[] 布局 (GmmOpArgs 平铺) ─────────────────────────────────────────────
enum GmmArgIndex {
    ARG_M = 0,
    ARG_N = 1,
    ARG_K = 2,
    ARG_NUM_GROUPS = 3,
    ARG_CORE_NUM = 4,
    ARG_GROUP_SIZE = 5,      // 32 (MX)
    ARG_BASE_M = 6,          // 256
    ARG_BASE_N = 7,          // 256
    ARG_BASE_K = 8,          // 64
    ARG_STEP_KB = 9,         // 4
    ARG_MAIN_BLOCK_COUNT = 10,
    ARG_MAIN_BLOCK_SIZE = 11,
    ARG_FIRST_TAIL_COUNT = 12,
    ARG_FIRST_TAIL_SIZE = 13,
    ARG_SECOND_TAIL_COUNT = 14,
    ARG_SECOND_TAIL_SIZE = 15,
    ARG_GROUP_LIST_TYPE = 16, // 0 = cumsum
    ARG_HAS_BIAS = 17,        // 0
};

// ── 类型 (MXA8W4: FP8 A × FP4 W + E8M0 scale + FP16 out) ─────────────────────
using XType             = fp8_e4m3fn_t;
using WType             = fp4x2_e2m1_t;
using AntiQuantScaleType = fp8_e8m0_t;   // scaleB (weight antiquant)
// quant scale: WeightQuantMatmulBasicBlock::UpdateGlobalAddr -> cubeCompute_.UpdateGlobalAddr
// 的 quantScale 参数硬编码为 __gm__ uint64_t*, 故 ScaleType 必须为 uint64_t (MXA8W4 实际不用它)
using ScaleType         = uint64_t;
using PerTokenScaleType = fp8_e8m0_t;    // scaleA
using BiasType          = half;
using YType             = bfloat16_t;   // 输出 BF16 (与 w4a8/测试脚本对齐)

// VEC_ANTIQUANT_CONFIG_DYNAMIC = {4, 0}
static constexpr VecAntiQuantConfig VEC_ANTIQUANT_CONFIG_DYNAMIC = {4, 0};

// isSingleMultiSingle=false: W 为单个连续 3D 张量 [numGroups,K,N] (非 tensor list)
using GmmController = GMMWeightQuantResplitController<
    XType, WType, AntiQuantScaleType, ScaleType, PerTokenScaleType, BiasType, YType,
    WeightQuantMatmulBasicBlock, MXA8W4_NZNK, VEC_ANTIQUANT_CONFIG_DYNAMIC, false>;

// ── 构造 GMMWeightQuantParam (从 args) ───────────────────────────────────────
__aicore__ inline GMMWeightQuantParam MakeBaseParams(__gm__ uint64_t *args)
{
    GMMWeightQuantParam p{};
    p.groupNum = static_cast<uint32_t>(args[ARG_NUM_GROUPS]);
    p.coreNum = static_cast<uint32_t>(args[ARG_CORE_NUM]);
    p.kSize = args[ARG_K];
    p.nSize = args[ARG_N];
    p.singleX = 1;
    p.singleWeight = 1;   // 单 3D 权重 (与 isSingleMultiSingle=false 一致)
    p.singleY = 1;
    p.groupType = 0;      // split M
    p.groupListType = static_cast<uint8_t>(args[ARG_GROUP_LIST_TYPE]);
    p.hasBias = static_cast<uint8_t>(args[ARG_HAS_BIAS]);
    p.cubeNumBlocksN = static_cast<uint8_t>(args[ARG_CORE_NUM]);
    p.groupSize = static_cast<uint32_t>(args[ARG_GROUP_SIZE]);
    p.mainBlockSize = static_cast<uint32_t>(args[ARG_MAIN_BLOCK_SIZE]);
    p.mainBlockCount = args[ARG_MAIN_BLOCK_COUNT];
    p.firstTailBlockSize = static_cast<uint16_t>(args[ARG_FIRST_TAIL_SIZE]);
    p.secondTailBlockSize = static_cast<uint16_t>(args[ARG_SECOND_TAIL_SIZE]);
    p.firstTailBlockCount = static_cast<uint16_t>(args[ARG_FIRST_TAIL_COUNT]);
    p.secondTailBlockCount = static_cast<uint16_t>(args[ARG_SECOND_TAIL_COUNT]);
    return p;
}

// ── 构造 TCubeTiling (从 args, 字段值与 host SetMatMulTiling 对齐) ───────────
__aicore__ inline TCubeTiling MakeMmTiling(__gm__ uint64_t *args)
{
    TCubeTiling t{};
    uint32_t baseM = static_cast<uint32_t>(args[ARG_BASE_M]);
    uint32_t baseN = static_cast<uint32_t>(args[ARG_BASE_N]);
    uint32_t baseK = static_cast<uint32_t>(args[ARG_BASE_K]);
    uint32_t stepKb = static_cast<uint32_t>(args[ARG_STEP_KB]);
    uint32_t K = static_cast<uint32_t>(args[ARG_K]);
    uint32_t N = static_cast<uint32_t>(args[ARG_N]);
    t.baseM = baseM;
    t.baseN = baseN;
    t.baseK = baseK;
    t.singleCoreM = baseM;
    t.singleCoreN = baseN;
    t.singleCoreK = K;
    t.M = 0;            // 动态 (按 group 变), controller 不用 mmTiling.M
    t.N = N;
    t.Ka = K;
    t.Kb = K;
    t.stepKa = stepKb;
    t.stepKb = stepKb;
    t.stepM = 1;
    t.stepN = 1;
    t.depthA1 = 8;
    t.depthB1 = 8;
    t.dbL0A = 2;
    t.dbL0B = 2;
    t.dbL0C = 1;
    t.isBias = 0;
    t.shareL0CSize = baseM * baseN * sizeof(float);
    return t;
}

// ============================================================================
// megakernel 算子入口
// ============================================================================
// 多 tile 单组模型: 输出 Y 沿 M 切成 numGroups 个 tile (tile id == group idx),
// 每个 tile 由框架派到一组 AIC+AIV 上, 只处理 groupIdx=tId 这一个 group.
// 相比单 tile + controller 内部多组循环: 跨 group 无 AIC/AIV 竞态、无双缓冲状态
// 污染, 且 tile 间天然并行 (参见 register_gmm.cpp GmmTilingFunc / matmul_mxfp8).
// 输入指针按 group 偏移推进到 group 起点; mSize 由完整累加 groupList 计算.
extern "C" __attribute__((noinline)) __aicore__ void tiled_gmm_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    const uint32_t groupIdx = tId; // tile id == group idx (GmmTilingFunc 按 M/group 切 tile)

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR ptrX              = (GM_ADDR)(ios_ptr[IO_X]);
    GM_ADDR ptrW              = (GM_ADDR)(ios_ptr[IO_W]);
    GM_ADDR ptrAntiquantScale = (GM_ADDR)(ios_ptr[IO_ANTIQUANT_SCALE]);
    GM_ADDR ptrPerTokenScale  = (GM_ADDR)(ios_ptr[IO_PER_TOKEN_SCALE]);
    GM_ADDR ptrGroupList      = (GM_ADDR)(ios_ptr[IO_GROUP_LIST]);
    GM_ADDR ptrY              = (GM_ADDR)(ios_ptr[IO_Y]);

    __gm__ uint64_t *args_ptr = (__gm__ uint64_t *)args;
    GMMWeightQuantParam baseParams = MakeBaseParams(args_ptr);
    TCubeTiling mmTiling = MakeMmTiling(args_ptr);

    // 由完整累加 groupList 计算本组 mSize 及 M 起点 (groupList: int64 累加, 与 host 一致).
    __gm__ const int64_t *groupList = (__gm__ const int64_t *)ptrGroupList;
    const uint32_t mStart = (groupIdx == 0) ? 0 : static_cast<uint32_t>(groupList[groupIdx - 1]);
    const uint32_t mSize  = static_cast<uint32_t>(groupList[groupIdx]) - mStart;
    const uint32_t kSize  = baseParams.kSize;
    const uint32_t nSize  = baseParams.nSize;
    const uint32_t scaleK = CeilDivide(kSize, baseParams.groupSize); // MX groupSize=32

    // 指针推进到本组起点:
    //   X      ND [M,K]                      -> 每行 K  元素, 组基址偏移 mStart*K  元素
    //   W      NZ fractal [g][kBlk][nBlk]..   -> 每组 (N*K)>>1 字节 (fp4x2=1字节)
    //   scaleB ND [g][N,scaleK]              -> 每组 N*scaleK 字节
    //   scaleA ND [M,scaleK]                 -> 每行 scaleK 元素, 组基址偏移 mStart*scaleK 元素
    //   Y      ND [M,N] bf16                 -> 每行 N 元素(2字节), 组基址偏移 mStart*N 元素
    GM_ADDR gX    = (GM_ADDR)((__gm__ uint8_t *)ptrX + (uint64_t)mStart * kSize);
    GM_ADDR gW    = (GM_ADDR)((__gm__ uint8_t *)ptrW + (uint64_t)groupIdx * (((uint64_t)nSize * kSize) >> 1));
    GM_ADDR gSclB = (GM_ADDR)((__gm__ uint8_t *)ptrAntiquantScale + (uint64_t)groupIdx * ((uint64_t)nSize * scaleK));
    GM_ADDR gSclA = (GM_ADDR)((__gm__ uint8_t *)ptrPerTokenScale + (uint64_t)mStart * scaleK);
    GM_ADDR gY    = (GM_ADDR)((__gm__ uint16_t *)ptrY + (uint64_t)mStart * nSize);   // bf16 = 2 字节, uint16_t* 步进正确

    // 单组: groupNum=1, 不使用 controller 的多组 groupList 解析 (mSize 直传).
    baseParams.groupNum = 1;
    baseParams.coreNum = 1;

    TPipe tPipe;

    // MXA8W4: Init(x, weight, scale, antiquantScale, antiquantOffset, bias, groupList,
    //               perTokenScale, y, &baseTiling, &mmTiling, tiling, &tPipe)
    // scale(quant) / antiquantOffset / bias 不用 (hasBias=0, 无 offset, 无 quant), 传 nullptr.
    GmmController op;
    op.Init(gX, gW, nullptr, gSclB, nullptr, nullptr, nullptr,
            gSclA, gY, &baseParams, &mmTiling, nullptr, &tPipe);
    op.ProcessSingleGroup(mSize);
}

// megakernel 框架要求的空全局符号 (ccec 链接)
// 1:2 AIC:AIV mix (与 controller 的 GetBlockIdx>>1 同步协议一致)
extern "C" __global__ __aicore__ void tiled_gmm()
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    __gm__ uint8_t *null_ptr = nullptr;
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        tiled_gmm_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
    }
}
