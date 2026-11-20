#include "../op_host/moe_init_routing_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

constexpr int64_t DTYPE_X_SIZE = 2;  // sizeof(bfloat16_t)
constexpr int OutputNum = 3;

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

TilingStatus MoeInitRoutingTilingBase::DoTiling(MoeInitRoutingTilingData* TilingData, const char* OpName,
                                                size_t active_rows, std::vector<MoeInitRoutingTensorShape> InputShape,
                                                std::vector<MoeInitRoutingTensorShape> OutputShape)
{
    auto ret = GetShapeAttrsInfo(OpName, active_rows, InputShape, OutputShape);
    if (ret != TilingStatus::TILING_SUCCESS) {
        return ret;
    }
    ret = GetPlatformInfo();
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
    moeInitRoutingTilingData.tilingkey = GetTilingKey();
    *TilingData = moeInitRoutingTilingData;
    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeInitRoutingTilingBase::GetPlatformInfo()
{
    const char* socVersion = "Ascend910B3";
//  auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
//  if(ascendcPlatform == nullptr)return puts("fail to get platform info"),TilingStatus::TILING_FAILED;
//   auto platformInfo = context_->GetPlatformInfo();
//   OPS_CHECK(platformInfo == nullptr, OPS_REPORT_VECTOR_INNER_ERR(opName, "fail to get platform info"),
//                   return ge::GRAPH_FAILED);
//   auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
//  aivNum = ascendcPlatform->GetCoreNumAiv();
#ifdef ENABLE_PLATFORM_A3
    aivNum = 48;
#else
    aivNum = 40;
#endif
    aicoreParams_.blockDim = aivNum;
    //    std::cout<< "aivNum "<<  aivNum <<std::endl;
    uint64_t ubSizePlatForm = 196352;
    uint64_t l1SizePlatForm = 524032;
    uint64_t l0CSizePlatForm = 131072;
    //  ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    //  std::cout<< "ub "<<  ubSizePlatForm <<std::endl;
    //  ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1SizePlatForm);
    //    std::cout<< "l1SizePlatForm "<<  l1SizePlatForm <<std::endl;
    //  ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0CSizePlatForm);
    //    std::cout<< "l0CSizePlatForm "<<  l0CSizePlatForm <<std::endl;
    aicoreParams_.ubSize = ubSizePlatForm;
    aicoreParams_.l1Size = l1SizePlatForm;
    aicoreParams_.l0cSize = l0CSizePlatForm;
    moeInitRoutingTilingData.coreNum = aivNum;
    //   moeInitRoutingTilingData.set_coreNum(aivNum);
    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeInitRoutingTilingBase::CheckOutShape(std::vector<MoeInitRoutingTensorShape> OutputShape)
{
    // 获取输入shape
    if (OutputShape.size() != OutputNum)
        return puts("Output Number should be 3"), TilingStatus::TILING_FAILED;
    const MoeInitRoutingTensorShape expandedXShape = OutputShape[0];
    const MoeInitRoutingTensorShape expandedRowIdxShape = OutputShape[1];
    const MoeInitRoutingTensorShape expandedExpertIdxShape = OutputShape[2];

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

    if (expandedRowIdxShape != expandedExpertIdxShape) {
        puts("The shape of expanded_row_idx and expanded_expert_idx should be same.");
        return TilingStatus::TILING_FAILED;
    }

    if (expandedXShape.GetDim(0) != std::min(moeInitRoutingTilingData.n, activateNum) * moeInitRoutingTilingData.k) {
        printf("The first dim of expanded_x should be %ld.",
               std::min(moeInitRoutingTilingData.n, activateNum) * moeInitRoutingTilingData.k);
        return TilingStatus::TILING_FAILED;
    }

    if (expandedXShape.GetDim(1) != moeInitRoutingTilingData.cols) {
        printf("The second dim of expanded_x should be %ld.", moeInitRoutingTilingData.cols);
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
    if (InputShape.size() != 3 || OutputShape.size() != 3) {
        puts("Input and output tensor number should be 3!");
        return TilingStatus::TILING_FAILED;
    }
    // 获取输入shape
    const MoeInitRoutingTensorShape xShape = InputShape[0];
    const MoeInitRoutingTensorShape rowIdxShape = InputShape[1];
    const MoeInitRoutingTensorShape expertIdxShape = InputShape[2];

    activateNum = active_rows;
    // 参数校验
    size_t xDimNnum = xShape.GetDimNum();
    if (xDimNnum != DIM_TWO) {
        puts("The dim number of x should be 2.");
        return TilingStatus::TILING_FAILED;
    }

    size_t rowIdxDimNum = rowIdxShape.GetDimNum();
    if (rowIdxDimNum != DIM_TWO) {
        puts("The dim number of row_idx should be 2.");
        return TilingStatus::TILING_FAILED;
    }

    if (rowIdxShape != expertIdxShape) {
        puts("The shape of row_idx and expert_idx should be same.");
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
    moeInitRoutingTilingData.n = (expertIdxShape.GetDim(0));
    moeInitRoutingTilingData.k = (expertIdxShape.GetDim(1));
    moeInitRoutingTilingData.cols = (xShape.GetDim(1));

    totalLength = moeInitRoutingTilingData.n * moeInitRoutingTilingData.k;

    auto ret = CheckOutShape(OutputShape);
    inuptXDtypeSize_ = DTYPE_X_SIZE;
    return ret;
}

TilingStatus MoeInitRoutingTilingBase::DoOpTiling()
{
    sortLoopMaxElement = (aicoreParams_.ubSize - aivNum * ONE_BLOCK_BYTE) / (NUM_FOUR * NUM_TWO * NUM_FOUR) /
                         SORT32_ALIGN_ELEMENT * SORT32_ALIGN_ELEMENT;
    Tiling4VBSCompute();
    Tiling4VMSMiddleCompute();
    Tiling4SortOutCompute();
    Tiling4SrcToDstCompute();
    Tiling4GatherOutCompute();
    //   ShowTilingData();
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
        moeInitRoutingTilingData.coreNum * SORT32_ALIGN_ELEMENT * NUM_TWO;  // 多核同步需要的空间
    size_t scatterWorkspaceSize = totalLength * sizeof(int32_t);
    workspaceSize_ =
        sortWorkspaceSize + coreSyncWorkspaceSize + scatterWorkspaceSize + SIZE_16 * LENGTH_1024 * LENGTH_1024;
    return TilingStatus::TILING_SUCCESS;
}

void MoeInitRoutingTilingBase::Tinlig4VBSOneCoreCompute(VBSComputeTilingData* tilingData)
{
    tilingData->needCoreNum = 1;
    tilingData->perCoreElements = totalLength;
    tilingData->perCoreLoops = 1;
    tilingData->perCorePerLoopElements = totalLength;
    tilingData->perCoreLastLoopElements = totalLength;
    tilingData->lastCoreElements = totalLength;
    tilingData->lastCoreLoops = 1;
    tilingData->lastCorePerLoopElements = totalLength;
    tilingData->lastCoreLastLoopElements = totalLength;
}

void MoeInitRoutingTilingBase::Tinlig4VBSMultiCoreCompute(VBSComputeTilingData* tilingData)
{
    int64_t needCoreNum = CeilDiv(totalLength, sortLoopMaxElement);  // 向上取整
    needCoreNum = static_cast<int64_t>(std::pow(4, CeilLog4(needCoreNum)));  // 用到多核时，核数最多是4^x
    needCoreNum = std::min(needCoreNum, aivNum);  // 不能超过物理核数

    int64_t perCoreElements = totalLength / needCoreNum;  // 每个核处理的元素数
    int64_t alineFloorPerCoreElements = perCoreElements - perCoreElements % SORT32_ALIGN_ELEMENT;
    int64_t lastCoreElement = totalLength - (needCoreNum - 1) * alineFloorPerCoreElements;
    int64_t alineCeilPerCoreElements = perCoreElements + SORT32_ALIGN_ELEMENT - perCoreElements % SORT32_ALIGN_ELEMENT;
    if (lastCoreElement > alineCeilPerCoreElements) {
        perCoreElements = alineCeilPerCoreElements;
        needCoreNum = CeilDiv(totalLength, perCoreElements);
    } else {
        perCoreElements = alineFloorPerCoreElements;
    }
    tilingData->needCoreNum = needCoreNum;
    //   tilingData->set_needCoreNum(needCoreNum);
    do {
        tilingData->perCoreElements = perCoreElements;
        tilingData->perCoreLoops = CeilDiv(tilingData->perCoreElements, sortLoopMaxElement);
        tilingData->perCorePerLoopElements = std::min(tilingData->perCoreElements, sortLoopMaxElement);
        tilingData->perCoreLastLoopElements =
            tilingData->perCoreElements - (tilingData->perCoreLoops - 1) * tilingData->perCorePerLoopElements;
        tilingData->lastCoreElements = totalLength - (tilingData->needCoreNum - 1) * tilingData->perCoreElements;
        tilingData->lastCoreLoops = tilingData->perCoreLoops;
        int64_t lastCorePerLoopElements =
            CeilDiv(CeilDiv(tilingData->lastCoreElements, tilingData->lastCoreLoops), SORT32_ALIGN_ELEMENT) *
            SORT32_ALIGN_ELEMENT;
        tilingData->lastCorePerLoopElements = lastCorePerLoopElements;
        tilingData->lastCoreLastLoopElements =
            tilingData->lastCoreElements - (tilingData->lastCoreLoops - 1) * tilingData->lastCorePerLoopElements;
        perCoreElements -= SORT32_ALIGN_ELEMENT;
    } while (tilingData->lastCoreLastLoopElements <= 0 && perCoreElements > 0);
    if (tilingData->lastCoreLastLoopElements <= 0) {
        puts(opName);
        puts("vbs tiling failed");
    }
}

void MoeInitRoutingTilingBase::Tiling4VBSCompute()
{
    if (totalLength <= sortLoopMaxElement) {  // 排序只用到一个核排序
        tilingKey_ = 1UL;
    } else {
        tilingKey_ = 2UL;
    }

    auto tilingData = &moeInitRoutingTilingData.vbsComputeParamsOp;
    tilingData->oneLoopMaxElements = sortLoopMaxElement;
    //   tilingData->set_oneLoopMaxElements(sortLoopMaxElement);
    if (GetTilingKey() == 1UL) {  // 只用到一个核
        Tinlig4VBSOneCoreCompute(tilingData);
        return;
    }
    Tinlig4VBSMultiCoreCompute(tilingData);
}

void MoeInitRoutingTilingBase::Tiling4VMSMiddleCompute()
{
    auto vbsComputeTilingData = &moeInitRoutingTilingData.vbsComputeParamsOp;
    auto tilingData = &moeInitRoutingTilingData.vmsMiddleComputeParamsOp;
    if (vbsComputeTilingData->needCoreNum <= MRG_LIST_NUM) {
        tilingData->needCoreNum = 0;
        return;
    }
    int64_t needCoreNum = CeilDiv(vbsComputeTilingData->needCoreNum, MRG_LIST_NUM);
    tilingData->needCoreNum = needCoreNum;  // 需要的核数
}

void MoeInitRoutingTilingBase::Tiling4SortOutCompute()
{
    auto tilingData = &moeInitRoutingTilingData.sortOutComputeParamsOp;
    tilingData->oneLoopMaxElements = mrgSortListMaxElement;
}

void MoeInitRoutingTilingBase::Tiling4SrcToDstCompute()
{
    auto tilingData = &moeInitRoutingTilingData.srcToDstComputeParamsOp;

    int64_t perLoopMaxRows = (aicoreParams_.ubSize - ASSIST_NUM * sizeof(float) - aivNum * SORT32_ALIGN_ELEMENT) /
                             (SORT32_ALIGN_ELEMENT * NUM_TWO) / NUM_TWO;
    int64_t perCoreRows = CeilDiv(totalLength, aivNum);
    int64_t needCoreNum = CeilDiv(totalLength, perCoreRows);
    tilingData->needCoreNum = needCoreNum;
    int lastCoreNum = totalLength - perCoreRows * (tilingData->needCoreNum - 1);
    tilingData->perCoreRows = perCoreRows;
    if (perLoopMaxRows >= tilingData->perCoreRows) {  // 一个loop结束
        tilingData->perCorePerLoopRows = tilingData->perCoreRows;
        tilingData->perCoreLastLoopRows = tilingData->perCoreRows;
    } else {
        tilingData->perCorePerLoopRows = perLoopMaxRows;
        tilingData->perCoreLastLoopRows =
            tilingData->perCoreRows - (CeilDiv(tilingData->perCoreRows, perLoopMaxRows) - 1) * perLoopMaxRows;
    }

    tilingData->lastCoreRows = lastCoreNum;
    if (perLoopMaxRows >= tilingData->lastCoreRows) {
        tilingData->lastCorePerLoopRows = tilingData->lastCoreRows;
        tilingData->lastCoreLastLoopRows = tilingData->lastCoreRows;
    } else {
        tilingData->lastCorePerLoopRows = perLoopMaxRows;
        tilingData->lastCoreLastLoopRows =
            tilingData->lastCoreRows - (CeilDiv(tilingData->lastCoreRows, perLoopMaxRows) - 1) * perLoopMaxRows;
    }
}

void MoeInitRoutingTilingBase::Tiling4GatherOutComputeSplitK()
{
    auto tilingData = &moeInitRoutingTilingData.gatherOutComputeParamsOp;
    tilingData->splitFlag = SPLIT_K;
    int64_t realRows = moeInitRoutingTilingData.n;

    activateNum = std::min(activateNum, realRows);
    if (activateNum <= 0) {
        puts(opName);
        printf("activateNum or numRows is %ld, less than or equal to0", activateNum);
        tilingData->needCoreNum = 0;
        return;
    }
    tilingData->perCoreRows = moeInitRoutingTilingData.n;
    tilingData->lastCoreRows = activateNum;
    tilingData->activateRows = activateNum * moeInitRoutingTilingData.k;
    int64_t perCoreK = CeilDiv(moeInitRoutingTilingData.k, aivNum);
    tilingData->perCoreK = perCoreK;
    int needCoreNum = CeilDiv(moeInitRoutingTilingData.k, perCoreK);
    tilingData->needCoreNum = needCoreNum;
    tilingData->lastCoreK = moeInitRoutingTilingData.k - (tilingData->needCoreNum - 1) * tilingData->perCoreK;

    int64_t maxColsOneLoop = std::min(MAX_COLS_ONE_LOOP, moeInitRoutingTilingData.cols);
    tilingData->maxColsOneLoop = maxColsOneLoop;

    int64_t kFactor = tilingData->perCoreK;

    int64_t perLoopMaxRows =
        (static_cast<int64_t>(aicoreParams_.ubSize) / NUM_TWO - kFactor * ONE_BLOCK_BYTE) /
        (static_cast<int64_t>(sizeof(int32_t)) * kFactor + (maxColsOneLoop * inuptXDtypeSize_ + ONE_BLOCK_BYTE));
    while (perLoopMaxRows <= 0) {
        kFactor = kFactor / NUM_TWO;
        perLoopMaxRows =
            (static_cast<int64_t>(aicoreParams_.ubSize) / NUM_TWO - kFactor * ONE_BLOCK_BYTE) /
            (static_cast<int64_t>(sizeof(int32_t)) * kFactor + (maxColsOneLoop * inuptXDtypeSize_ + ONE_BLOCK_BYTE));
    }
    tilingData->perCorePerLoopK = kFactor;
    tilingData->perCoreLastLoopK = tilingData->perCoreK - (CeilDiv(tilingData->perCoreK, kFactor) - 1) * kFactor;
    tilingData->lastCorePerLoopK = kFactor;
    tilingData->lastCoreLastLoopK = tilingData->perCoreK - (CeilDiv(tilingData->perCoreK, kFactor) - 1) * kFactor;
    tilingData->perCorePerLoopRows = std::min(tilingData->perCoreRows, perLoopMaxRows);
    tilingData->perCoreLastLoopRows =
        tilingData->perCoreRows -
        (CeilDiv(tilingData->perCoreRows, tilingData->perCorePerLoopRows) - 1) * tilingData->perCorePerLoopRows;
    tilingData->lastCorePerLoopRows = std::min(tilingData->lastCoreRows, perLoopMaxRows);
    tilingData->lastCoreLastLoopRows =
        tilingData->lastCoreRows -
        (CeilDiv(tilingData->lastCoreRows, tilingData->lastCorePerLoopRows) - 1) * tilingData->lastCorePerLoopRows;
}

void MoeInitRoutingTilingBase::Tiling4GatherOutComputeSplitN()
{
    auto tilingData = &moeInitRoutingTilingData.gatherOutComputeParamsOp;
    tilingData->splitFlag = SPLIT_N;
    int64_t realRows = moeInitRoutingTilingData.n;
    //   tilingData->set_splitFlag(SPLIT_N);
    //   int64_t realRows = moeInitRoutingTilingData.get_n();
    activateNum = std::min(activateNum, realRows);
    int perCoreRows = CeilDiv(realRows, aivNum);
    if (perCoreRows <= 0) {
        tilingData->perCoreRows = 0;
        return;
    }
    int64_t maxColsOneLoop = std::min(MAX_COLS_ONE_LOOP, moeInitRoutingTilingData.cols);
    tilingData->maxColsOneLoop = maxColsOneLoop;
    int64_t kFactor = moeInitRoutingTilingData.k;

    int64_t perLoopMaxRows =
        (static_cast<int64_t>(aicoreParams_.ubSize) / NUM_TWO - kFactor * ONE_BLOCK_BYTE) /
        (static_cast<int64_t>(sizeof(int32_t)) * kFactor + (maxColsOneLoop * inuptXDtypeSize_ + ONE_BLOCK_BYTE));
    while (perLoopMaxRows <= 0) {
        kFactor = kFactor / NUM_TWO;
        perLoopMaxRows =
            (static_cast<int64_t>(aicoreParams_.ubSize) / NUM_TWO - kFactor * ONE_BLOCK_BYTE) /
            (static_cast<int64_t>(sizeof(int32_t)) * kFactor + (maxColsOneLoop * inuptXDtypeSize_ + ONE_BLOCK_BYTE));
    }
    tilingData->perCoreK = moeInitRoutingTilingData.k;
    tilingData->perCorePerLoopK = kFactor;
    tilingData->perCoreLastLoopK =
        moeInitRoutingTilingData.k - (CeilDiv(moeInitRoutingTilingData.k, kFactor) - 1) * kFactor;
    tilingData->lastCoreK = moeInitRoutingTilingData.k;
    tilingData->lastCorePerLoopK = kFactor;
    tilingData->lastCoreLastLoopK =
        moeInitRoutingTilingData.k - (CeilDiv(moeInitRoutingTilingData.k, kFactor) - 1) * kFactor;

    tilingData->activateRows = activateNum * moeInitRoutingTilingData.k;
    tilingData->perCoreRows = perCoreRows;
    tilingData->needCoreNum = CeilDiv(realRows, tilingData->perCoreRows);
    tilingData->perCorePerLoopRows = std::min(tilingData->perCoreRows, perLoopMaxRows);

    tilingData->perCoreLastLoopRows =
        tilingData->perCoreRows -
        (CeilDiv(tilingData->perCoreRows, tilingData->perCorePerLoopRows) - 1) * tilingData->perCorePerLoopRows;
    tilingData->needCoreNum = CeilDiv(realRows, tilingData->perCoreRows);
    tilingData->lastCoreRows = realRows - (tilingData->needCoreNum - 1) * tilingData->perCoreRows;
    tilingData->lastCorePerLoopRows = std::min(tilingData->lastCoreRows, perLoopMaxRows);
    tilingData->lastCoreLastLoopRows =
        tilingData->lastCoreRows -
        (CeilDiv(tilingData->lastCoreRows, tilingData->lastCorePerLoopRows) - 1) * tilingData->lastCorePerLoopRows;
}

void MoeInitRoutingTilingBase::Tiling4GatherOutComputeRow()
{
    auto tilingData = &moeInitRoutingTilingData.gatherOutComputeParamsOp;

    tilingData->splitFlag = SPLIT_ACTIVATE_ROW;
    int64_t realRows = moeInitRoutingTilingData.n;
    activateNum = std::min(activateNum, realRows) * moeInitRoutingTilingData.k;
    int perCoreRows = CeilDiv(activateNum, aivNum);
    if (perCoreRows <= 0) {
        tilingData->perCoreRows = 0;
        return;
    }
    int64_t maxColsOneLoop = std::min(MAX_COLS_ONE_LOOP, moeInitRoutingTilingData.cols);
    //   int64_t maxColsOneLoop = std::min(MAX_COLS_ONE_LOOP, moeInitRoutingTilingData.get_cols());
    int64_t xUbSize = (maxColsOneLoop * inuptXDtypeSize_ + ONE_BLOCK_BYTE - 1) / ONE_BLOCK_BYTE * ONE_BLOCK_BYTE;
    int64_t perLoopMaxRows = (static_cast<int64_t>(aicoreParams_.ubSize) / NUM_TWO - xUbSize) /
                             static_cast<int64_t>(sizeof(int32_t)) / ONE_BLOCK_BYTE * ONE_BLOCK_BYTE;
    while (perLoopMaxRows <= 0) {
        maxColsOneLoop = maxColsOneLoop / NUM_TWO;
        xUbSize = (maxColsOneLoop * inuptXDtypeSize_ + ONE_BLOCK_BYTE - 1) / ONE_BLOCK_BYTE * ONE_BLOCK_BYTE;
        perLoopMaxRows = (static_cast<int64_t>(aicoreParams_.ubSize) / NUM_TWO - xUbSize) /
                         static_cast<int64_t>(sizeof(int32_t)) / ONE_BLOCK_BYTE * ONE_BLOCK_BYTE;
    }
    tilingData->maxColsOneLoop = maxColsOneLoop;
    tilingData->activateRows = activateNum;
    tilingData->perCoreRows = perCoreRows;
    tilingData->needCoreNum = CeilDiv(activateNum, tilingData->perCoreRows);
    tilingData->perCorePerLoopRows = std::min(tilingData->perCoreRows, perLoopMaxRows);

    tilingData->perCoreLastLoopRows =
        tilingData->perCoreRows -
        (CeilDiv(tilingData->perCoreRows, tilingData->perCorePerLoopRows) - 1) * tilingData->perCorePerLoopRows;
    tilingData->needCoreNum = CeilDiv(activateNum, tilingData->perCoreRows);
    tilingData->lastCoreRows = activateNum - (tilingData->needCoreNum - 1) * tilingData->perCoreRows;
    tilingData->lastCorePerLoopRows = std::min(tilingData->lastCoreRows, perLoopMaxRows);
    tilingData->lastCoreLastLoopRows =
        tilingData->lastCoreRows -
        (CeilDiv(tilingData->lastCoreRows, tilingData->lastCorePerLoopRows) - 1) * tilingData->lastCorePerLoopRows;
}

bool MoeInitRoutingTilingBase::IsFullLoad()
{
    if (this->cols_ > MAX_COLS_ONE_LOOP) {
        return false;
    }
    int64_t realRows = moeInitRoutingTilingData.n;
    //   int64_t realRows = moeInitRoutingTilingData.get_n();

    activateNum = std::min(activateNum, realRows);
    int64_t perCoreRows = CeilDiv(realRows, aivNum);
    int64_t sortSpace = CeilDiv(this->totalLength, SORT32_ALIGN_ELEMENT) * SORT32_ALIGN_ELEMENT * sizeof(int32_t) *
                        KV_FACTOR * ONE_CORE_SORT_BUFFER;
    int64_t gatherSpace = 0;
    int64_t remainUbAfterSort = 0;
    if (this->n_ < aivNum && this->n_ < this->k_) {
        gatherSpace =
            CeilDiv(moeInitRoutingTilingData.cols * inuptXDtypeSize_, ONE_BLOCK_BYTE) * ONE_BLOCK_BYTE * realRows;
        // gatherSpace = CeilDiv(moeInitRoutingTilingData.get_cols() * inuptXDtypeSize_, ONE_BLOCK_BYTE) *
        //               ONE_BLOCK_BYTE * realRows;
        remainUbAfterSort = aicoreParams_.ubSize - sortSpace - gatherSpace;
        if (remainUbAfterSort > 0) {
            Tiling4GatherOutComputeSplitK();
            return true;
        }
    }
    gatherSpace =
        CeilDiv(moeInitRoutingTilingData.cols * inuptXDtypeSize_, ONE_BLOCK_BYTE) * ONE_BLOCK_BYTE * perCoreRows;
    remainUbAfterSort = aicoreParams_.ubSize - sortSpace - gatherSpace;
    if (remainUbAfterSort > 0) {
        Tiling4GatherOutComputeSplitN();
        return true;
    }
    return false;
}

void MoeInitRoutingTilingBase::Tiling4GatherOutCompute()
{
    if (GetTilingKey() == 1) {
        bool isFullLoad = IsFullLoad();
        if (isFullLoad) {
            tilingKey_ = 0;
            return;
        }
    }
    if (moeInitRoutingTilingData.n / NUM_TWO > activateNum) {
        tilingKey_ = tilingKey_ + 2L;
        return Tiling4GatherOutComputeRow();
    }

    if (moeInitRoutingTilingData.n < aivNum && moeInitRoutingTilingData.n < moeInitRoutingTilingData.k) {
        return Tiling4GatherOutComputeSplitK();
    }
    return Tiling4GatherOutComputeSplitN();
}

}  // namespace TileOps
