#ifndef MOE_INIT_ROUTING_TILING_FOR_REGISTER_H
#define MOE_INIT_ROUTING_TILING_FOR_REGISTER_H

#include <cstdint>
#include <vector>
#include <iostream>

namespace TileOps {

const static int64_t SPLIT_N = 0;
const static int64_t SPLIT_K = 1;
const static int64_t SPLIT_ACTIVATE_ROW = 2;
const static int64_t NUM_TWO = 2;
const static int64_t NUM_THREE = 3;
const static int64_t NUM_FOUR = 4;
const static int64_t MRG_LIST_NUM = 4;
const static int64_t SORT32_ALIGN_ELEMENT = 32;
const static int64_t ONE_BLOCK_BYTE = 32;
const static size_t DIM_ONE = 1;
const static size_t DIM_TWO = 2;
const static int32_t SIZE_16 = 16;
const static int32_t SIZE_31 = 31;
const static int32_t LENGTH_1024 = 1024;
const static int64_t MAX_COLS_ONE_LOOP = 16376;
const static int64_t ASSIST_NUM = 256;
const static int64_t SPLIT_K_THRESHOLD = 512;
const static int64_t KV_FACTOR = 2;
const static int64_t ONE_CORE_SORT_BUFFER = 6;
const static int64_t MX_QUANT_BLOCK_SIZE = 32LL;
const static int64_t MXFPX_SCALE_BLOCK_SIZE = 64LL;

#pragma pack(1)
struct SortOutComputeTilingData {
    int64_t oneLoopMaxElements = 0;
};
#pragma pack()

#pragma pack(1)
struct VMSMiddleComputeTilingData {
    int64_t needCoreNum = 0;
};
#pragma pack()

#pragma pack(1)
struct VBSComputeTilingData {
    int64_t needCoreNum = 0;
    int64_t perCoreElements = 0;
    int64_t perCoreLoops = 0;
    int64_t perCorePerLoopElements = 0;
    int64_t perCoreLastLoopElements = 0;
    int64_t lastCoreElements = 0;
    int64_t lastCoreLoops = 0;
    int64_t lastCorePerLoopElements = 0;
    int64_t lastCoreLastLoopElements = 0;
    int64_t oneLoopMaxElements = 0;
};
#pragma pack()

#pragma pack(1)
struct MoeExpertTokensCountTilingData {
    int64_t needCoreNum = 0;
    int64_t perCoreElements = 0;
    int64_t lastCoreElements = 0;
    int64_t perCoreLoops = 0;
    int64_t perCorePerLoopElements = 0;
    int64_t perCoreLastLoopElements = 0;
    int64_t lastCoreLoops = 0;
    int64_t lastCorePerLoopElements = 0;
    int64_t lastCoreLastLoopElements = 0;
};
#pragma pack()

#pragma pack(1)
struct MoeSortExpertIdxAndTokenCountTilingData {
    void* x;
    void* rowIdx;
    void* expertIdx;
    void* expandedX;
    void* expandedRowIdx;
    void* expandedExpertIdx;
    void* workspace;
    void* assist;
    void* expertTokensCount;

    int64_t coreNum = 0;
    int64_t n = 0;
    int64_t cols = 0;
    int64_t k = 0;
    int64_t expertEnd = 0;
    int64_t expertStart = 0;
    int64_t actualExpertNum = 0;
    int64_t expertNum = 0;
    int64_t expertTokensNumType = 0;
    int64_t expertTokensNumFlag = 0;
    int64_t dropPadMode = 0;
    int64_t rowIdxType = 0;
    int64_t quantMode = 0;
    int64_t isInputScale = 0;
    int64_t isInputOffset = 0;
    int64_t gatherFirstFullload = 0;
    int64_t activeNum = 0;
    int64_t expertCapacity = 0;
    VBSComputeTilingData vbsComputeParamsOp;
    VMSMiddleComputeTilingData vmsMiddleComputeParamsOp;
    SortOutComputeTilingData sortOutComputeParamsOp;
    MoeExpertTokensCountTilingData expertTokensCountParamsOp;
    int64_t tilingkey = 0;
};
#pragma pack()

struct MoeSortExpertIdxAndTokenCountTensorShape {
    std::vector<int64_t> DimInfo;
    size_t GetDimNum() const {
        return DimInfo.size();
    }
    int64_t GetDim(int idx) const {
        if (DimInfo.size() <= idx) return -1;
        return DimInfo[idx];
    }
    bool operator !=(const MoeSortExpertIdxAndTokenCountTensorShape &x) const {
        if (DimInfo.size() != x.DimInfo.size()) return false;
        for (int i = 0; i < DimInfo.size(); ++i) if (DimInfo[i] != x.DimInfo[i]) return true;
        return false;
    }
};

struct AiCoreParams {
    uint64_t ubSize;
    uint64_t blockDim;
    uint64_t aicNum;
    uint64_t l1Size;
    uint64_t l0aSize;
    uint64_t l0bSize;
    uint64_t l0cSize;
};

enum class TilingStatus {
    TILING_SUCCESS = 0,
    TILING_FAILED = 1
};

class MoeSortExpertIdxAndTokenCountTilingBase {
 public:
  explicit MoeSortExpertIdxAndTokenCountTilingBase() {}
  ~MoeSortExpertIdxAndTokenCountTilingBase() = default;
  TilingStatus DoTiling(MoeSortExpertIdxAndTokenCountTilingData *TilingData, const char* OpName, size_t active_rows,
                                                std::vector<MoeSortExpertIdxAndTokenCountTensorShape> InputShape, std::vector<MoeSortExpertIdxAndTokenCountTensorShape> OutputShape);
  uint64_t GetUserWorkspace();

 protected:
  uint32_t blockDim_{0};
  uint64_t workspaceSize_{0};
  uint64_t tilingKey_{0};
  AiCoreParams aicoreParams_{0, 0, 0, 0, 0, 0, 0};

  bool IsCapable() {
    return true;
  }
  TilingStatus GetPlatformInfo();
  TilingStatus GetShapeAttrsInfo(const char* OpNodeName, size_t active_row, std::vector<MoeSortExpertIdxAndTokenCountTensorShape> InputShape,
                                                            std::vector<MoeSortExpertIdxAndTokenCountTensorShape> OutputShape);
  TilingStatus DoOpTiling();
  TilingStatus DoLibApiTiling();
  uint64_t GetTilingKey() const;
  TilingStatus GetWorkspaceSize();
  TilingStatus PostTiling();
  void Reset();

 private:
  TilingStatus CheckOutShape(std::vector<MoeSortExpertIdxAndTokenCountTensorShape> OutputShape);
  void Tiling4GatherOutComputeSplitK();
  void Tiling4GatherOutComputeSplitN();
  void Tiling4GatherOutComputeRow();
  void Tiling4GatherOutCompute();
  void Tiling4SrcToDstCompute();
  void Tiling4SortOutCompute();
  void Tiling4ExpertTokensCountCompute();
  void Tiling4VMSMiddleCompute();
  void Tiling4VBSCompute();
  void Tiling4GatherOutMxQuant();
  void Tinlig4VBSMultiCoreCompute(VBSComputeTilingData* tilingData);
  void Tinlig4VBSOneCoreCompute(VBSComputeTilingData* tilingData);
  bool IsFullLoad();
  int64_t CalcMaxRowIdxPerLoopMxQuant(int64_t perLoopCols);
  void SetIndicesLoopParams4GatherOut(int64_t perLoopMaxIndicesElements);


  int64_t aivNum;
  int64_t sortLoopMaxElement = 0;
  int64_t mrgSortListMaxElement = 1024;
  int64_t totalLength = 0;
  int64_t activateNum = 0;
  int64_t expertEnd = 256;
  int64_t expertStart = 0;
  int64_t expertNum = 256;
  int64_t expertTokensNumType = 1;
  int64_t expertTokensNumFlag = 1;
  int64_t dropPadMode = 0;
  int64_t rowIdxType = 1;
  int64_t n_ = 0;
  int64_t k_ = 0;
  int64_t cols_ = 0;
  int64_t inputXDtypeSize_ = 0;
  int64_t availUbSize_ = 0;

  const char* opName = "";
  MoeSortExpertIdxAndTokenCountTilingData moeSortExpertIdxAndTokenCountTilingData;
};

} // namespace TileOps

#endif // MOE_INIT_ROUTING_TILING_FOR_REGISTER_H
