#include "../op_host/moe_sort_expertidx_and_token_count_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <string>

constexpr int64_t DTYPE_X_SIZE = 2;  // sizeof(bfloat16_t)
constexpr int64_t SIMT_DCACHE_SIZE = 64 * 1024LL;
constexpr int64_t UB_BLOCK_SIZE = 32LL;
constexpr int64_t NUM_TWO = 2LL;
constexpr int64_t DIM_TWO = 2ULL;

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

void MoeSortExpertIdxAndTokenCountTilingBase::Reset()
{
    opName = nullptr;
    return;
}

uint64_t MoeSortExpertIdxAndTokenCountTilingBase::GetUserWorkspace()
{
    return workspaceSize_;
}

TilingStatus MoeSortExpertIdxAndTokenCountTilingBase::DoTiling(MoeSortExpertIdxAndTokenCountTilingData* TilingData, const char* OpName,
                                                int64_t numExperts, size_t active_rows, std::vector<MoeSortExpertIdxAndTokenCountTensorShape> InputShape,
                                                std::vector<MoeSortExpertIdxAndTokenCountTensorShape> OutputShape)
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
    moeSortExpertIdxAndTokenCountTilingData.tilingkey = GetTilingKey();
    *TilingData = moeSortExpertIdxAndTokenCountTilingData;
    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeSortExpertIdxAndTokenCountTilingBase::GetPlatformInfo()
{
    const char* socVersion = "Ascend950PR";
    aivNum = 1;

    aicoreParams_.blockDim = aivNum;
    // std::cout<< "aivNum "<<  aivNum <<std::endl;
    uint64_t ubSizePlatForm = 196352;
    uint64_t l1SizePlatForm = 524032;
    uint64_t l0CSizePlatForm = 131072;
    aicoreParams_.ubSize = ubSizePlatForm;
    aicoreParams_.l1Size = l1SizePlatForm;
    aicoreParams_.l0cSize = l0CSizePlatForm;
    // MK_MOE_SORT_HISTOGRAM=OFF/0/FALSE reverts to the legacy path without a
    // rebuild. Keep the feature switch separate from coreNum: coreNum is used
    // by the downstream tiling calculations and must retain its actual meaning.
    bool histogramEnabled = true;
    if (const char* value = std::getenv("MK_MOE_SORT_HISTOGRAM")) {
        std::string upper(value);
        std::transform(upper.begin(), upper.end(), upper.begin(), ::toupper);
        histogramEnabled = !(upper == "OFF" || upper == "0" || upper == "FALSE");
    }
    moeSortExpertIdxAndTokenCountTilingData.coreNum = aivNum;
    // MoeSortHistogram accepts any n/k/E that fits one Sort pass in UB. Its
    // footprint (see moe_sort_histogram.h Init) is ~44 bytes per sorted element
    // (key/payload queues + sort scratch + kMajor work) plus ~12 bytes per
    // expert, so gate on the measured budget instead of a fixed geometry.
    const int64_t nk = n_ * k_;
    const int64_t histogramSortNum = CeilAlign(nk, static_cast<int64_t>(32));
    const int64_t histogramExpertNum = expertEnd - expertStart;
    const int64_t histogramUbBytes =
        44 * histogramSortNum + 12 * histogramExpertNum + 256;
    moeSortExpertIdxAndTokenCountTilingData.enableMoeSortHistogram =
        (histogramEnabled && nk >= 1 && nk <= MOE_SORT_HISTOGRAM_MAX_NK &&
         histogramExpertNum >= 1 &&
         histogramUbBytes <= static_cast<int64_t>(aicoreParams_.ubSize))
            ? 1
            : 0;
    // Vector walk inside the fast path. Same gate/logic as the source branch,
    // but ON by default: the vectorised cumsum is the default optimisation and
    // the scalar walk remains the runtime fallback (nk/expert bounds, or an
    // explicit disable below).
    //   MK_MOE_SORT_VEC_CUMSUM=0 / OFF / FALSE : scalar walk
    //   unset / 1 / anything else            : vector walk (default)
    //   MK_MOE_SORT_VEC_PHASE=1/2/3 (optional, debug only): when the vector
    //     walk is on, run ONLY that phase vectorised and the rest scalar. For
    //     isolating a fault to one phase. Unset (default) = all phases.
    bool vecCumsumEnabled = true;
    if (const char* value = std::getenv("MK_MOE_SORT_VEC_CUMSUM")) {
        std::string upper(value);
        std::transform(upper.begin(), upper.end(), upper.begin(), ::toupper);
        vecCumsumEnabled = !(upper == "OFF" || upper == "0" || upper == "FALSE" || upper.empty());
    }
    int64_t vecPhase = 0;  // 0 = all phases
    if (const char* value = std::getenv("MK_MOE_SORT_VEC_PHASE")) {
        char* end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end != value && *end == '\0' && parsed >= 1 && parsed <= 3) {
            vecPhase = static_cast<int64_t>(parsed);
        }
    }
    // Optional nk lower bound for the vector walk (MK_MOE_SORT_VEC_MIN_NK).
    // Default 1 = no bound: the measured-good configuration runs the vector
    // walk at every nk.
    int64_t vecMinNk = MOE_SORT_VEC_WALK_MIN_NK_DEFAULT;
    if (const char* value = std::getenv("MK_MOE_SORT_VEC_MIN_NK")) {
        char* end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end != value && *end == '\0' && parsed >= 1) {
            vecMinNk = static_cast<int64_t>(parsed);
        }
    }
    const bool vecWalkAllowed =
        moeSortExpertIdxAndTokenCountTilingData.enableMoeSortHistogram == 1 &&
        histogramExpertNum >= 1 && histogramExpertNum <= MOE_SORT_VEC_WALK_MAX_EXPERTS &&
        nk >= vecMinNk;
    // Pack: [0] = master switch, [1] = V1 only, [2] = V2 only, [3] = V3 only.
    // vecPhase=0 (all) is encoded as master=1, no phase bits.
    // vecPhase=N is encoded as master=1, bit N set.
    int64_t packed = 0;
    if (vecCumsumEnabled && vecWalkAllowed) {
        packed = 1;
        if (vecPhase >= 1 && vecPhase <= 3) {
            packed |= (1LL << vecPhase);
        }
    }
    moeSortExpertIdxAndTokenCountTilingData.enableMoeSortVecCumsum = packed;
    // Diagnostics: MK_MOE_SORT_VEC_DEBUG=1 prints which walk this geometry takes
    // (nk, expert count, the vec-walk gate inputs and the packed phase mode).
    if (const char* dbg = std::getenv("MK_MOE_SORT_VEC_DEBUG")) {
        if (dbg[0] != '\0' && dbg[0] != '0') {
            printf("[moe_sort tiling] n=%lld k=%lld nk=%lld experts=%lld hist=%lld "
                   "minNk=%lld vecMode=0x%llx walk=%s\n",
                   static_cast<long long>(n_), static_cast<long long>(k_),
                   static_cast<long long>(nk), static_cast<long long>(histogramExpertNum),
                   static_cast<long long>(moeSortExpertIdxAndTokenCountTilingData.enableMoeSortHistogram),
                   static_cast<long long>(vecMinNk), static_cast<long long>(packed),
                   packed != 0 ? "VEC" : "SCALAR");
            fflush(stdout);
        }
    }
    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeSortExpertIdxAndTokenCountTilingBase::GetShapeAttrsInfo(const char* OpNodeName, size_t active_rows,
                                                         std::vector<MoeSortExpertIdxAndTokenCountTensorShape> InputShape,
                                                         std::vector<MoeSortExpertIdxAndTokenCountTensorShape> OutputShape)
{
    opName = OpNodeName;

    if (InputShape.size() != 1 || OutputShape.size() != 3) {
        puts("Input tensor number should be 3 and output tensor number should be 4!");
        return TilingStatus::TILING_FAILED;
    }

    const MoeSortExpertIdxAndTokenCountTensorShape expertIdxShape = InputShape[0];

    activateNum = active_rows;

    if (activateNum < 0) {
        puts("active_num must be a non-negative number.");
        return TilingStatus::TILING_FAILED;
    }

    this->n_ = expertIdxShape.GetDim(0);
    this->k_ = expertIdxShape.GetDim(1);

    moeSortExpertIdxAndTokenCountTilingData.n = (expertIdxShape.GetDim(0));
    moeSortExpertIdxAndTokenCountTilingData.k = (expertIdxShape.GetDim(1));

    totalLength = moeSortExpertIdxAndTokenCountTilingData.n * moeSortExpertIdxAndTokenCountTilingData.k;

    // auto ret = CheckOutShape(OutputShape);
    inputXDtypeSize_ = DTYPE_X_SIZE;
    return TilingStatus::TILING_SUCCESS;
}

TilingStatus MoeSortExpertIdxAndTokenCountTilingBase::DoOpTiling()
{   
    moeSortExpertIdxAndTokenCountTilingData.quantMode = QUANT_MODE_MXFP8_E4M3FN;
    moeSortExpertIdxAndTokenCountTilingData.isInputOffset = 0;
    moeSortExpertIdxAndTokenCountTilingData.isInputScale = 0;
    moeSortExpertIdxAndTokenCountTilingData.gatherFirstFullload = 0;
    moeSortExpertIdxAndTokenCountTilingData.activeNum = n_ * k_;
    moeSortExpertIdxAndTokenCountTilingData.expertCapacity = 0;
    sortLoopMaxElement = (aicoreParams_.ubSize - aivNum * ONE_BLOCK_BYTE) / (NUM_FOUR * NUM_TWO * NUM_FOUR) /
                         SORT32_ALIGN_ELEMENT * SORT32_ALIGN_ELEMENT;
    Tiling4VBSCompute();
    Tiling4VMSMiddleCompute();
    Tiling4SortOutCompute();
    // Tiling4SrcToDstCompute();
    Tiling4ExpertTokensCountCompute();
    // Tiling4GatherOutMxQuant();
    return TilingStatus::TILING_SUCCESS;
}

uint64_t MoeSortExpertIdxAndTokenCountTilingBase::GetTilingKey() const
{
    return tilingKey_;
}

TilingStatus MoeSortExpertIdxAndTokenCountTilingBase::GetWorkspaceSize()
{
    // 计算workspace大小
    size_t sortWorkspaceSize = totalLength * sizeof(float) * NUM_TWO * NUM_THREE;  // 排序需要的空间
    size_t coreSyncWorkspaceSize =
        moeSortExpertIdxAndTokenCountTilingData.coreNum * SORT32_ALIGN_ELEMENT * NUM_TWO;  // 多核同步需要的空间
    size_t scatterWorkspaceSize = totalLength * sizeof(int32_t);
    workspaceSize_ =
        sortWorkspaceSize + coreSyncWorkspaceSize + scatterWorkspaceSize + SIZE_16 * LENGTH_1024 * LENGTH_1024;
    return TilingStatus::TILING_SUCCESS;
}

void MoeSortExpertIdxAndTokenCountTilingBase::Tinlig4VBSOneCoreCompute(VBSComputeTilingData* tilingData)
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

void MoeSortExpertIdxAndTokenCountTilingBase::Tinlig4VBSMultiCoreCompute(VBSComputeTilingData* tilingData)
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

void MoeSortExpertIdxAndTokenCountTilingBase::Tiling4VBSCompute()
{
    if (totalLength <= sortLoopMaxElement) {  // 排序只用到一个核排序
        tilingKey_ = 1UL;
    } else {
        tilingKey_ = 2UL;
    }

    auto tilingData = &moeSortExpertIdxAndTokenCountTilingData.vbsComputeParamsOp;
    tilingData->oneLoopMaxElements = sortLoopMaxElement;
    //   tilingData->set_oneLoopMaxElements(sortLoopMaxElement);
    if (GetTilingKey() == 1UL) {  // 只用到一个核
        Tinlig4VBSOneCoreCompute(tilingData);
        return;
    }
    Tinlig4VBSMultiCoreCompute(tilingData);
}

void MoeSortExpertIdxAndTokenCountTilingBase::Tiling4VMSMiddleCompute()
{
    auto vbsComputeTilingData = &moeSortExpertIdxAndTokenCountTilingData.vbsComputeParamsOp;
    auto tilingData = &moeSortExpertIdxAndTokenCountTilingData.vmsMiddleComputeParamsOp;
    if (vbsComputeTilingData->needCoreNum <= MRG_LIST_NUM) {
        tilingData->needCoreNum = 0;
        return;
    }
    int64_t needCoreNum = CeilDiv(vbsComputeTilingData->needCoreNum, MRG_LIST_NUM);
    tilingData->needCoreNum = needCoreNum;  // 需要的核数
}

void MoeSortExpertIdxAndTokenCountTilingBase::Tiling4SortOutCompute()
{
    auto tilingData = &moeSortExpertIdxAndTokenCountTilingData.sortOutComputeParamsOp;
    tilingData->oneLoopMaxElements = mrgSortListMaxElement;
}

void MoeSortExpertIdxAndTokenCountTilingBase::Tiling4ExpertTokensCountCompute()
{
    moeSortExpertIdxAndTokenCountTilingData.expertEnd = expertEnd;
    moeSortExpertIdxAndTokenCountTilingData.expertStart = expertStart;
    moeSortExpertIdxAndTokenCountTilingData.actualExpertNum = expertEnd-expertStart;
    moeSortExpertIdxAndTokenCountTilingData.expertNum = expertNum;
    moeSortExpertIdxAndTokenCountTilingData.expertTokensNumType = expertTokensNumType;
    moeSortExpertIdxAndTokenCountTilingData.expertTokensNumFlag = expertTokensNumFlag;
    moeSortExpertIdxAndTokenCountTilingData.dropPadMode = dropPadMode;
    moeSortExpertIdxAndTokenCountTilingData.rowIdxType = rowIdxType;
    auto tilingData = &moeSortExpertIdxAndTokenCountTilingData.expertTokensCountParamsOp;
    int64_t totalElements = moeSortExpertIdxAndTokenCountTilingData.n * moeSortExpertIdxAndTokenCountTilingData.k;
    // int64_t coreNum = 1;
    int64_t perCoreElements = CeilDiv(totalElements, moeSortExpertIdxAndTokenCountTilingData.coreNum);
    // int64_t perCoreElements = CeilDiv(totalElements, coreNum);
    int64_t needCoreNum = CeilDiv(totalElements, perCoreElements);
    int64_t lastCoreElements = totalElements - (needCoreNum - 1) * perCoreElements;
    tilingData->needCoreNum = needCoreNum;
    tilingData->perCoreElements = perCoreElements;
    tilingData->lastCoreElements = lastCoreElements;

    int64_t expertNumElement = (moeSortExpertIdxAndTokenCountTilingData.expertTokensNumType != EXPERT_TOKENS_TYPE_KEY_VALUE) ?
                                   moeSortExpertIdxAndTokenCountTilingData.actualExpertNum :
                                   (moeSortExpertIdxAndTokenCountTilingData.actualExpertNum + 1) * DIM_TWO;
    availUbSize_ = aicoreParams_.ubSize - SIMT_DCACHE_SIZE;
    int64_t maxElementsPerLoop =
        (availUbSize_ -
         CeilAlign(expertNumElement, UB_BLOCK_SIZE) *
             (static_cast<int64_t>(sizeof(int32_t)) * NUM_TWO + static_cast<int64_t>(sizeof(int64_t))) -
         UB_BLOCK_SIZE) /
        static_cast<int64_t>(sizeof(int32_t));
    int64_t perCoreLoops = CeilDiv(perCoreElements, maxElementsPerLoop);
    int64_t perCorePerLoopElements = CeilDiv(perCoreElements, perCoreLoops);
    int64_t perCoreLastLoopElements = perCoreElements - (perCoreLoops - 1) * perCorePerLoopElements;
    tilingData->perCoreLoops = perCoreLoops;
    tilingData->perCorePerLoopElements = perCorePerLoopElements;
    tilingData->perCoreLastLoopElements = perCoreLastLoopElements;

    int64_t lastCoreLoops = CeilDiv(lastCoreElements, maxElementsPerLoop);
    int64_t lastCorePerLoopElements = CeilDiv(lastCoreElements, lastCoreLoops);
    int64_t lastCoreLastLoopElements = lastCoreElements - (lastCoreLoops - 1) * lastCorePerLoopElements;
    tilingData->lastCoreLoops = lastCoreLoops;
    tilingData->lastCorePerLoopElements = lastCorePerLoopElements;
    tilingData->lastCoreLastLoopElements = lastCoreLastLoopElements;
}

}  // namespace TileOps
