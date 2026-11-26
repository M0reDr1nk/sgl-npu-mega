#pragma once
#include <cstdint>
#include <iostream>
#include <numeric>
#include "blade.h"

namespace mk::operators {

using namespace blade;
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
struct VMSMiddleComputeTilingData {
    int64_t needCoreNum = 0;
};
#pragma pack()

#pragma pack(1)
struct SortOutComputeTilingData {
    int64_t oneLoopMaxElements = 0;
};
#pragma pack()

#pragma pack(1)
struct GatherOutComputeTilingData {
    int64_t needCoreNum = 0;
    int64_t activateRows = 0;
    int64_t perCoreRows = 0;
    int64_t perCoreK = 0;
    int64_t perCorePerLoopK = 0;
    int64_t perCoreLastLoopK = 0;
    int64_t perCorePerLoopRows = 0;
    int64_t perCoreLastLoopRows = 0;
    int64_t lastCoreRows = 0;
    int64_t lastCoreK = 0;
    int64_t lastCorePerLoopK = 0;
    int64_t lastCoreLastLoopK = 0;
    int64_t lastCorePerLoopRows = 0;
    int64_t lastCoreLastLoopRows = 0;
    int64_t maxColsOneLoop = 0;
    int64_t splitFlag = 0;
};
#pragma pack()

#ifndef MK_MOE_V3_ARCH35_GATHER_OUT_COMPUTE_TILING_DATA_DEFINED
#define MK_MOE_V3_ARCH35_GATHER_OUT_COMPUTE_TILING_DATA_DEFINED
#pragma pack(1)
struct MoeV3Arch35GatherOutComputeTilingData {
    int64_t needCoreNum{0};
    int64_t perCoreIndicesElements{0};
    int64_t lastCoreIndicesElements{0};
    int64_t perCoreIndicesLoops{0};
    int64_t perCorePerLoopIndicesElements{0};
    int64_t perCoreLastLoopIndicesElements{0};
    int64_t lastCoreIndicesLoops{0};
    int64_t lastCorePerLoopIndicesElements{0};
    int64_t lastCoreLastLoopIndicesElements{0};
    int64_t colsLoops{0};
    int64_t perLoopCols{0};
    int64_t lastLoopCols{0};
    int64_t activeNum{0};
    int64_t xCopyInQueueBufferNum{2};
    int64_t useCompactGatherOutDropPad{0};
};
#pragma pack()
#endif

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
struct MoeSortExpertIdxAndTokenCountOpArgs {
    // 8 void* placeholder fields matching kernel's MoeSortExpertIdxAndTokenCountTilingData layout.
    // Kernel reads GM addresses from ios[], not args, but InitTilingData() expects
    // coreNum at offset 8*sizeof(void*) = 64, so these placeholders are required.
    // Note: ios[] layout changed (assist removed), but these placeholders are for
    // the kernel's internal struct alignment, not for ios[] mapping.
    void* x = nullptr;
    void* rowIdx = nullptr;
    void* expertIdx = nullptr;
    void* expandedX = nullptr;
    void* expandedRowIdx = nullptr;
    void* expandedExpertIdx = nullptr;
    void* workspace = nullptr;
    void* assist = nullptr;  // placeholder for alignment, kernel reads assist from __gm__ const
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
    int64_t enableMoeSortHistogram = 0;
    // Packed vector-walk phase selection, see the op_host tiling header.
    int64_t enableMoeSortVecCumsum = 0;
};
#pragma pack()

struct TileRegion {
    std::vector<std::pair<int64_t, int64_t>> ranges;
    std::vector<int64_t> dims;

    TileRegion(const std::vector<int64_t> &dims_){
        ranges.resize(dims_.size());
        for(size_t i = 0; i < dims_.size(); i++){
            ranges[i] = {0, dims_[i]};
        }
        dims = dims_;
    }

    TileRegion(std::vector<int64_t> upperbound, const std::vector<int64_t> &dims_){
        ranges.resize(dims_.size());
        for(size_t i=0; i<dims_.size(); ++i){
            ranges[i] = {0, upperbound[i]};
        }
        dims = dims_;
    }

    TileRegion(std::vector<std::pair<int64_t, int64_t>> ranges_, const std::vector<int64_t> &dims_){
        ranges.resize(dims_.size());
        for(size_t i=0; i<dims_.size(); ++i){
            ranges[i] = ranges_[i];
        }
        dims = dims_;
    }

    TileRegion(int64_t mStart, int64_t mEnd, int64_t nStart, int64_t nEnd, int64_t M, int64_t N){
        ranges.resize(2);
        dims.resize(2);
        ranges[0].first = mStart;
        ranges[0].second = mEnd;
        ranges[1].first = nStart;
        ranges[1].second = nEnd;
        dims[0] = M; dims[1] = N;
    }

    std::vector<int64_t> GetTileSize(void) {
        if (ranges.size() == 1) {
            return {ranges[0].second - ranges[0].first};
        }
        return {ranges[0].second - ranges[0].first, ranges[1].second - ranges[1].first};
    }

    bool overlaps(const TileRegion& other) const
    {
        size_t total_size1 = std::accumulate(dims.begin(), dims.end(),
                                             1ULL, std::multiplies<size_t>());
        size_t total_size2 = std::accumulate(other.dims.begin(), other.dims.end(),
                                             1ULL, std::multiplies<size_t>());
        if (total_size1 != total_size2) {
            std::cout << "Error case:\n";
            std::cout << dims[0] << " " << dims[1] << "\n";
            std::cout << other.dims[0] << " " << other.dims[1] << "\n";
            std::cout << "should never happen" << std::endl;
            exit(1);
        }

        if (dims == other.dims) {
            for (size_t i = 0; i < dims.size(); i++) {
                if (ranges[i].second <= other.ranges[i].first ||
                    other.ranges[i].second <= ranges[i].first) {
                    return false;
                }
            }
            return true;
        }

        if (dims.size() == 1) {
            return check1DOverlap(ranges[0].first, ranges[1].second, other);
        }
        if (other.dims.size() == 1) {
            return check1DOverlap(other.ranges[0].first, other.ranges[0].second, *this);
        }

        auto intervals1 = toLinearIntervals();
        auto intervals2 = other.toLinearIntervals();
        return intervalsOverlap(intervals1, intervals2);
    }

private:
    static bool check1DOverlap(int64_t start, int64_t end, const TileRegion& multi)
    {
        auto intervals = multi.toLinearIntervals();

        for (const auto& interval : intervals) {
            if (static_cast<size_t>(start) < interval.second &&
                interval.first < static_cast<size_t>(end)) {
                return true;
            }
        }
        return false;
    }

    std::vector<std::pair<size_t, size_t>> toLinearIntervals() const
    {
        std::vector<std::pair<size_t, size_t>> intervals;

        std::vector<size_t> strides(dims.size());
        strides.back() = 1;
        for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * static_cast<size_t>(dims[i + 1]);
        }

        generateIntervals(0, 0, strides, intervals);

        return intervals;
    }

    void generateIntervals(size_t dim_idx, size_t base_offset,
                            const std::vector<size_t>& strides,
                            std::vector<std::pair<size_t, size_t>>& intervals) const
    {
        if (dim_idx == dims.size() - 1) {
            size_t start = base_offset + static_cast<size_t>(ranges[dim_idx].first) * strides[dim_idx];
            size_t end = base_offset + static_cast<size_t>(ranges[dim_idx].second) * strides[dim_idx];
            intervals.push_back({start, end});
        } else {
            for (int64_t idx = ranges[dim_idx].first; idx < ranges[dim_idx].second; ++idx) {
                size_t offset = base_offset + static_cast<size_t>(idx) * strides[dim_idx];
                generateIntervals(dim_idx + 1, offset, strides, intervals);
            }
        }
    }

    static bool intervalsOverlap(const std::vector<std::pair<size_t, size_t>>& intervals1,
                                const std::vector<std::pair<size_t, size_t>>& intervals2)
    {
        size_t i = 0, j = 0;

        while (i < intervals1.size() && j < intervals2.size()) {
            if (intervals1[i].first < intervals2[j].second && 
                intervals2[j].first < intervals1[i].second) {
                return true;
            }
            
            if (intervals1[i].second <= intervals2[j].second) {
                i++;
            } else {
                j++;
            }
        }
        
        return false;
    }
};

} // namespace mk::operators

MK_DECLARE_OP(moe_sort_expertidx_and_token_count, 4);
