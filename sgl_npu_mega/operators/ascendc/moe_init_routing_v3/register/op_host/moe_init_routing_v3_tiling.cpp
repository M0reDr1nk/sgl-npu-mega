#include "../op_host/moe_init_routing_v3_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

constexpr int64_t DTYPE_X_SIZE = 2;  // sizeof(bfloat16_t)
constexpr int64_t SIMT_DCACHE_SIZE = 64 * 1024LL;
constexpr int64_t UB_BLOCK_SIZE = 32LL;
constexpr int64_t NUM_TWO = 2LL;
constexpr int64_t DIM_TWO = 2ULL;
// One vector-register pass = VECTOR_REG_WIDTH bytes. vfComputeDataOCP stores a full
// VL per repetition and deliberately ignores the tail element count ((void)xElemNum),
// while xQuantOutQueue_ is sized from perLoopCols. If perLoopCols is not a whole
// number of VLs the last store runs past the buffer by up to one block and lands in
// mxScaleOutQueue_ (the next InitBuffer), corrupting this column block's scales.
// Keep every per-loop column block a multiple of the VL element count.
constexpr int64_t VF_VL_ELEMS = 256LL;

constexpr int64_t EXPERT_TOKENS_TYPE_CUMSUM = 0LL;
constexpr int64_t EXPERT_TOKENS_TYPE_COUNT = 1LL;
constexpr int64_t EXPERT_TOKENS_TYPE_KEY_VALUE = 2LL;
constexpr int64_t DROP_PAD_MODE = 1LL;
constexpr int64_t QUANT_MODE_MXFP8_E4M3FN = 3LL;
constexpr int OutputNum = 4;


using namespace TileOps;

namespace {
/**
 * if y is 0, return x
 */
template <typename T>
typename std::enable_if<std::is_signed<T>::value, T>::type CeilDiv(T x, T y)
{
    if (y != 0 && x != 0) {
        const T quotient = x / y;
        return (x % y != 0 && ((x ^ y) >= 0)) ? (quotient + 1) : quotient;
    }

    return x;
}

/**
   * if y is 0, return x
   */
template <typename T>
typename std::enable_if<std::is_unsigned<T>::value, T>::type CeilDiv(T x, T y)
{
    if (y != 0 && x != 0) {
        const T quotient = x / y;
        return (x % y != 0) ? (quotient + 1) : quotient;
    }

    return x;
}
}  // namespace

template <typename T1, typename T2>
static inline T1 CeilAlign(T1 a, T2 b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b * b;
}

inline static int64_t Align(int64_t elementNum, int64_t bytes)
{
    if (bytes == 0) {
        return 0;
    }
    return (elementNum * bytes + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE / bytes;
}

inline static int64_t AlignBytes(int64_t elementNum, int64_t bytes)
{
    return (elementNum * bytes + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;
}


namespace TileOps {

inline static int64_t CeilLog4(int64_t x)
{
    return static_cast<int64_t>(std::ceil(std::log(x) / std::log(NUM_FOUR)));
}

void MoeInitRoutingTilingBase::Reset()
{
    opName = nullptr;
    return;
}

uint64_t MoeInitRoutingTilingBase::GetUserWorkspace()
{
    return workspaceSize_;
}

TilingStatus MoeInitRoutingTilingBase::DoTiling(MoeInitRoutingV3TilingData* TilingData, const char* OpName,
                                                int64_t numExperts, size_t active_rows, std::vector<MoeInitRoutingTensorShape> InputShape,
                                                std::vector<MoeInitRoutingTensorShape> OutputShape, uint32_t aivLanes)
{
    if (numExperts <= 0) {
        return TilingStatus::TILING_FAILED;
    }
    expertNum = numExperts;
    expertStart = 0;
    expertEnd = numExperts;
    auto ret = GetShapeAttrsInfo(OpName, active_rows, InputShape, OutputShape);
    if (ret != TilingStatus::TILING_SUCCESS) {
        return ret;
    }
    ret = GetPlatformInfo(aivLanes);
    if (ret != TilingStatus::TILING_SUCCESS) {
        return ret;
    }
    ret = DoOpTiling();
    if (ret != TilingStatus::TILING_SUCCESS) {
        return ret;
    }
    ret = GetWorkspaceSize();
    if (ret != TilingStatus::TILING_SUCCESS) {
        return ret;
    }
    moeInitRoutingV3TilingData.tilingkey = GetTilingKey();
    *TilingData = moeInitRoutingV3TilingData;
    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeInitRoutingTilingBase::GetPlatformInfo(uint32_t aivLanes)
{
    // The AIV lane count is resolved by the register side (the only place with an
    // OpTilingContext) through blade::rowTileLanes()/blade::get_core_num(AIV) and handed
    // down. It used to be the literal `8`, left behind by 92515154f ("fix 多轮卡死
    // 问题"), which cut the original 56 (= 28 AIC x 2, full width at the time) down
    // to 8 cores while the real defect was a missing FreeTensor. That pinned this
    // VEC op to 8 of 64 AIV lanes. Never assign a literal here.
    if (aivLanes == 0) {
        // rowTileLanes() never returns 0, so a zero here is a caller bug - and
        // silently running on 1 core would be a 64x cliff that looks like a hang.
        // Fail loudly instead.
        return TilingStatus::TILING_FAILED;
    }
    aivNum = static_cast<int64_t>(aivLanes);

    aicoreParams_.blockDim = aivNum;
    // std::cout<< "aivNum "<<  aivNum <<std::endl;
    uint64_t ubSizePlatForm = 196352;
    uint64_t l1SizePlatForm = 524032;
    uint64_t l0CSizePlatForm = 131072;
    aicoreParams_.ubSize = ubSizePlatForm;
    aicoreParams_.l1Size = l1SizePlatForm;
    aicoreParams_.l0cSize = l0CSizePlatForm;
    moeInitRoutingV3TilingData.coreNum = aivNum;
    //   moeInitRoutingV3TilingData.set_coreNum(aivNum);
    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeInitRoutingTilingBase::CheckOutShape(std::vector<MoeInitRoutingTensorShape> OutputShape)
{
    // 获取输入shape
    if (OutputShape.size() != OutputNum)
        return puts("Output Number should be 3"), TilingStatus::TILING_FAILED;
    const MoeInitRoutingTensorShape expandedXShape = OutputShape[0];
    const MoeInitRoutingTensorShape expandedRowIdxShape = OutputShape[1];
    const MoeInitRoutingTensorShape expandedExpertTokensCountShape = OutputShape[2];
    const MoeInitRoutingTensorShape expandedScaleShape = OutputShape[3];

    size_t expandedXDimNnum = expandedXShape.GetDimNum();
    if (expandedXDimNnum != DIM_TWO) {
        puts("The dim number of expanded_x should be 2.");
        return TilingStatus::TILING_FAILED;
    }

    size_t expandedRowIdxDimNnum = expandedRowIdxShape.GetDimNum();
    if (expandedRowIdxDimNnum != DIM_ONE) {
        puts("The dim number of expanded_row_idx should be 1.");
        return TilingStatus::TILING_FAILED;
    }

    // if (expandedRowIdxShape != expandedExpertIdxShape) {
    //     puts("The shape of expanded_row_idx and expanded_expert_idx should be same.");
    //     return TilingStatus::TILING_FAILED;
    // }

    if (expandedXShape.GetDim(0) != std::min(moeInitRoutingV3TilingData.n, activateNum) * moeInitRoutingV3TilingData.k) {
        printf("The first dim of expanded_x should be %ld.",
               std::min(moeInitRoutingV3TilingData.n, activateNum) * moeInitRoutingV3TilingData.k);
        return TilingStatus::TILING_FAILED;
    }

    if (expandedXShape.GetDim(1) != moeInitRoutingV3TilingData.cols) {
        printf("The second dim of expanded_x should be %ld.", moeInitRoutingV3TilingData.cols);
        return TilingStatus::TILING_FAILED;
    }

    if (expandedRowIdxShape.GetDim(0) != totalLength) {
        printf("The first dim of expanded_row_idx and expanded_expert_idx should be %ld.", totalLength);
        return TilingStatus::TILING_FAILED;
    }

    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeInitRoutingTilingBase::GetShapeAttrsInfo(const char* OpNodeName, size_t active_rows,
                                                         std::vector<MoeInitRoutingTensorShape> InputShape,
                                                         std::vector<MoeInitRoutingTensorShape> OutputShape)
{
    opName = OpNodeName;

    if (InputShape.size() != 4 || OutputShape.size() != 2) {
        puts("Input tensor number should be 4 and output tensor number should be 2!");
        return TilingStatus::TILING_FAILED;
    }
    // 获取输入shape
    const MoeInitRoutingTensorShape xShape = InputShape[0];
    // const MoeInitRoutingTensorShape rowIdxShape = InputShape[1];
    const MoeInitRoutingTensorShape expertIdxShape = InputShape[1];

    activateNum = active_rows;
    // 参数校验
    size_t xDimNnum = xShape.GetDimNum();
    if (xDimNnum != DIM_TWO) {
        puts("The dim number of x should be 2.");
        return TilingStatus::TILING_FAILED;
    }

    if (xShape.GetDim(0) != expertIdxShape.GetDim(0)) {
        puts("Input rows should be same.");
        return TilingStatus::TILING_FAILED;
    }

    if (activateNum < 0) {
        puts("active_num must be a non-negative number.");
        return TilingStatus::TILING_FAILED;
    }

    this->n_ = expertIdxShape.GetDim(0);
    this->k_ = expertIdxShape.GetDim(1);
    this->cols_ = xShape.GetDim(1);
    moeInitRoutingV3TilingData.n = (expertIdxShape.GetDim(0));
    moeInitRoutingV3TilingData.k = (expertIdxShape.GetDim(1));
    moeInitRoutingV3TilingData.cols = (xShape.GetDim(1));

    totalLength = moeInitRoutingV3TilingData.n * moeInitRoutingV3TilingData.k;

    // auto ret = CheckOutShape(OutputShape);
    inputXDtypeSize_ = DTYPE_X_SIZE;
    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeInitRoutingTilingBase::DoOpTiling()
{   
    moeInitRoutingV3TilingData.quantMode = QUANT_MODE_MXFP8_E4M3FN;
    moeInitRoutingV3TilingData.isInputOffset = 0;
    moeInitRoutingV3TilingData.isInputScale = 0;
    moeInitRoutingV3TilingData.gatherFirstFullload = 0;
    moeInitRoutingV3TilingData.activeNum = n_ * k_;
    moeInitRoutingV3TilingData.expertCapacity = 0;
    // 专家参数：kernel 依赖 actualExpertNum 计算 expertTotalCount 的读取偏移并据此
    // 决定 needCoreNum_（actualExpertNum=0 会让核空转、输出全 0）。从类默认值写入，
    // 保持一致。rowIdxType=1(SCATTER)：从 expandedRowIdx 读每行源索引。
    moeInitRoutingV3TilingData.expertNum = expertNum;
    moeInitRoutingV3TilingData.actualExpertNum = expertNum;
    moeInitRoutingV3TilingData.expertStart = expertStart;
    moeInitRoutingV3TilingData.expertEnd = expertEnd;
    moeInitRoutingV3TilingData.rowIdxType = rowIdxType;
    moeInitRoutingV3TilingData.expertTokensNumType = expertTokensNumType;
    moeInitRoutingV3TilingData.expertTokensNumFlag = expertTokensNumFlag;
    // CalcMaxRowIdxPerLoopMxQuant 依赖 availUbSize_ 计算每循环可容纳的行索引数；
    // 若不设置（保持 0），其返回负数 -> Tiling4GatherOutMxQuant 提前 return，
    // colsLoops/perLoopCols/lastLoopCols 保持 0 -> kernel 的列循环不执行 -> 输出全 0。
    // 与 moe_sort 的 DoOpTiling 一致：availUbSize_ = ubSize - SIMT_DCACHE_SIZE。
    availUbSize_ = aicoreParams_.ubSize - SIMT_DCACHE_SIZE;
    sortLoopMaxElement = (aicoreParams_.ubSize - aivNum * ONE_BLOCK_BYTE) / (NUM_FOUR * NUM_TWO * NUM_FOUR) /
                         SORT32_ALIGN_ELEMENT * SORT32_ALIGN_ELEMENT;
    Tiling4GatherOutMxQuant();
    return TilingStatus::TILING_SUCCESS;
}

uint64_t MoeInitRoutingTilingBase::GetTilingKey() const
{
    return tilingKey_;
}

TilingStatus MoeInitRoutingTilingBase::GetWorkspaceSize()
{
    // 计算workspace大小
    size_t sortWorkspaceSize = totalLength * sizeof(float) * NUM_TWO * NUM_THREE;  // 排序需要的空间
    size_t coreSyncWorkspaceSize =
        moeInitRoutingV3TilingData.coreNum * SORT32_ALIGN_ELEMENT * NUM_TWO;  // 多核同步需要的空间
    size_t scatterWorkspaceSize = totalLength * sizeof(int32_t);
    workspaceSize_ =
        sortWorkspaceSize + coreSyncWorkspaceSize + scatterWorkspaceSize + SIZE_16 * LENGTH_1024 * LENGTH_1024;
    return TilingStatus::TILING_SUCCESS;
}

int64_t MoeInitRoutingTilingBase::CalcMaxRowIdxPerLoopMxQuant(int64_t perLoopCols)
{
    // 输入x[cols]所占大小：cols*sizeof(dtypeX)+cols*sizeof(Byte)
    int64_t xInSize = AlignBytes(perLoopCols, inputXDtypeSize_) + AlignBytes(perLoopCols, sizeof(int8_t));
    // 输出scale[cols]所占大小：scaleCols*sizeof(dtypeX)*2+scaleCols*sizeof(Byte)
    int64_t scaleSize = 2 * AlignBytes(perLoopCols / MX_QUANT_BLOCK_SIZE, inputXDtypeSize_) +
                        AlignBytes(perLoopCols / MX_QUANT_BLOCK_SIZE, sizeof(int8_t));
    // 输出xOut[cols]所占大小：
    int64_t xOutSize = Align(perLoopCols / 4, sizeof(int8_t)) * 4;
    // 返回的是(availUbSize-每行输入x、输出scale、输出xOut所占的大小)/sizeof(int32)，应该是留给sortedRowIdx元素的数目
    return (availUbSize_ - (xInSize + scaleSize + xOutSize)) / static_cast<int64_t>(sizeof(int32_t));
}

void MoeInitRoutingTilingBase::SetIndicesLoopParams4GatherOut(
    int64_t perLoopMaxIndicesElements)
{
    auto *gatherOutTiling = &(moeInitRoutingV3TilingData.gatherOutComputeParamsOp);
    int64_t perCorePerLoopIndicesElements = std::min(perLoopMaxIndicesElements, gatherOutTiling->perCoreIndicesElements);
    int64_t perCoreIndicesLoops = CeilDiv(gatherOutTiling->perCoreIndicesElements, perCorePerLoopIndicesElements);
    int64_t perCoreLastLoopIndicesElements =
        gatherOutTiling->perCoreIndicesElements - (perCoreIndicesLoops - 1) * perCorePerLoopIndicesElements;
    gatherOutTiling->perCoreIndicesLoops = perCoreIndicesLoops;
    gatherOutTiling->perCorePerLoopIndicesElements = perCorePerLoopIndicesElements;
    gatherOutTiling->perCoreLastLoopIndicesElements = perCoreLastLoopIndicesElements;

    int64_t lastCorePerLoopIndicesElements = std::min(perLoopMaxIndicesElements, gatherOutTiling->lastCoreIndicesElements);
    int64_t lastCoreIndicesLoops = CeilDiv(gatherOutTiling->lastCoreIndicesElements, lastCorePerLoopIndicesElements);
    int64_t lastCoreLastLoopIndicesElements =
        gatherOutTiling->lastCoreIndicesElements - (lastCoreIndicesLoops - 1) * lastCorePerLoopIndicesElements;
    gatherOutTiling->lastCoreIndicesLoops = lastCoreIndicesLoops;
    gatherOutTiling->lastCorePerLoopIndicesElements = lastCorePerLoopIndicesElements;
    gatherOutTiling->lastCoreLastLoopIndicesElements = lastCoreLastLoopIndicesElements;
}

void MoeInitRoutingTilingBase::Tiling4GatherOutMxQuant()
{
    auto *gatherOutTiling = &(moeInitRoutingV3TilingData.gatherOutComputeParamsOp);
    int64_t perCoreIndicesElements = CeilDiv(totalLength, moeInitRoutingV3TilingData.coreNum);
    if (perCoreIndicesElements <= 0) {
        gatherOutTiling->needCoreNum = 0;
        return;
    }
    int64_t needCoreNum = CeilDiv(totalLength, perCoreIndicesElements);
    int64_t lastCoreIndicesElements = totalLength - (needCoreNum - 1) * perCoreIndicesElements;

    int64_t perLoopCols = CeilAlign(moeInitRoutingV3TilingData.cols, VF_VL_ELEMS);
    int64_t perLoopMaxIndicesElements = CalcMaxRowIdxPerLoopMxQuant(perLoopCols);
    while (perLoopMaxIndicesElements <= 0 && perLoopCols > VF_VL_ELEMS) {
        perLoopCols = CeilAlign(CeilDiv(perLoopCols, NUM_TWO), VF_VL_ELEMS);
        perLoopMaxIndicesElements = CalcMaxRowIdxPerLoopMxQuant(perLoopCols);
    }
    if (perLoopMaxIndicesElements <= 0) {
        return;
    }
    int64_t colsLoops = CeilDiv(moeInitRoutingV3TilingData.cols, perLoopCols);
    int64_t lastLoopCols = moeInitRoutingV3TilingData.cols - (colsLoops - 1) * perLoopCols;
    gatherOutTiling->needCoreNum = needCoreNum; // 没用这个，kernel根据读取到的expertTotalCount重新计算tiling相关值
    gatherOutTiling->perCoreIndicesElements =
        perCoreIndicesElements; // 没用这个，kernel根据读取到的expertTotalCount重新计算tiling相关值
    gatherOutTiling->lastCoreIndicesElements =
        lastCoreIndicesElements; // 没用这个，kernel根据读取到的expertTotalCount重新计算tiling相关值
    gatherOutTiling->colsLoops = colsLoops;
    gatherOutTiling->perLoopCols = perLoopCols;
    gatherOutTiling->lastLoopCols = lastLoopCols;

    SetIndicesLoopParams4GatherOut(perLoopMaxIndicesElements);
    gatherOutTiling->activeNum = moeInitRoutingV3TilingData.activeNum;
}

}  // namespace TileOps
