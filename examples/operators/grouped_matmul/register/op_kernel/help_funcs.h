#pragma once

#include <iomanip>
#include <iostream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <ctime>
#include <cstdlib>
#include <cmath>

template <typename T = int32_t>
std::vector<T> GenerateGroupList(uint32_t m, uint32_t problemCnt) {
    std::vector<T> groupList(problemCnt);
    std::srand(std::time(nullptr));
    for (int i = 0; i < problemCnt - 1; ++i){
        groupList[i] = rand() % (m + 1);
    }
    
    groupList[problemCnt - 1] = m;
    std::sort(groupList.begin(), groupList.end());

    return groupList;
}

template <typename T>
void fill_random(std::vector<T> &data, float low = 0.0f, float high = 1.0f){
    for (auto& v : data) {
        float r = low + (static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX)) * (high - low);
        v = static_cast<T>(r);
    }
}

inline uint32_t nzRoundUp(uint32_t val, uint32_t align) {
    return (val + align - 1) / align * align;
}

template<typename Element>
int64_t nzGetOffset(uint32_t row, uint32_t col, uint32_t orgRows, uint32_t orgCols) {
    constexpr uint32_t BYTE_PER_C0 = 32;
    constexpr uint32_t C0_NUM_PER_FRACTAL = 16;
    constexpr uint32_t ELE_NUM_PER_C0 = BYTE_PER_C0 * 8 / (sizeof(Element) * 8);
    constexpr uint32_t ELE_NUM_PER_FRACTAL = ELE_NUM_PER_C0 * C0_NUM_PER_FRACTAL;

    uint32_t rowsRound = nzRoundUp(orgRows, ELE_NUM_PER_C0);
    uint32_t colsRound = nzRoundUp(orgCols, C0_NUM_PER_FRACTAL);

    int64_t strideRowsInFractal = 1;
    int64_t strideRowsByFractal = static_cast<int64_t>(colsRound) * ELE_NUM_PER_C0;
    int64_t strideColsInFractal = ELE_NUM_PER_C0;
    int64_t strideColsByFractal = ELE_NUM_PER_FRACTAL;

    return static_cast<int64_t>(row / ELE_NUM_PER_C0) * strideRowsByFractal
         + static_cast<int64_t>(col / C0_NUM_PER_FRACTAL) * strideColsByFractal
         + static_cast<int64_t>(row % ELE_NUM_PER_C0) * strideRowsInFractal
         + static_cast<int64_t>(col % C0_NUM_PER_FRACTAL) * strideColsInFractal;
}

template<typename Element>
size_t nzCapacity(uint32_t orgRows, uint32_t orgCols) {
    constexpr uint32_t BYTE_PER_C0 = 32;
    constexpr uint32_t C0_NUM_PER_FRACTAL = 16;
    constexpr uint32_t ELE_NUM_PER_C0 = BYTE_PER_C0 * 8 / (sizeof(Element) * 8);
    uint32_t rowsRound = nzRoundUp(orgRows, ELE_NUM_PER_C0);
    uint32_t colsRound = nzRoundUp(orgCols, C0_NUM_PER_FRACTAL);
    int64_t strideRowsByFractal = static_cast<int64_t>(colsRound) * ELE_NUM_PER_C0;
    uint32_t rowsByFractal = rowsRound / ELE_NUM_PER_C0;
    return static_cast<size_t>(strideRowsByFractal) * rowsByFractal;
}

template<typename Element>
void convertGroupedColMajorBToNZ(const std::vector<Element> &src, std::vector<Element> &dst,
                                  uint32_t n, uint32_t k, uint32_t numGroups) {
    size_t singleGroupNZ = nzCapacity<Element>(k, n);
    dst.assign(numGroups * singleGroupNZ, Element(0));
    for (uint32_t g = 0; g < numGroups; ++g) {
        size_t srcOffset = g * k * n;
        for (uint32_t col = 0; col < n; ++col) {
            for (uint32_t row = 0; row < k; ++row) {
                int64_t nzOffset = nzGetOffset<Element>(row, col, k, n);
                dst[g * singleGroupNZ + nzOffset] = src[srcOffset + col * k + row];
            }
        }
    }
}

template<typename ElementInput, typename ElementGolden, typename ElementGroupList>
void computeGroupedMatmul(
    std::vector<ElementInput> &hostA, std::vector<ElementInput> &hostB, std::vector<ElementGolden> &hostGolden,
    uint32_t m, uint32_t n, uint32_t k,
    std::vector<ElementGroupList> &hostGroupList
){
    size_t inGroupOffsetA = 0;
    size_t inGroupOffsetB = 0;
    size_t inGroupOffsetGolden = 0;
    size_t singleGroupNZ = nzCapacity<ElementInput>(k, n);
    for(int problemId = 0; problemId < hostGroupList.size(); ++problemId){
        uint32_t currentM = (problemId == 0) ? hostGroupList[problemId] : hostGroupList[problemId] - hostGroupList[problemId - 1];
        for(int i = 0; i < currentM; ++i){
            for(int j = 0; j < n; ++j){
                ElementGolden accumulator = 0;
                for(int kk = 0; kk < k; ++kk){
                    int64_t nzOffset = nzGetOffset<ElementInput>(kk, j, k, n);
                    accumulator += (ElementGolden)hostA[inGroupOffsetA + i * k + kk]
                                 * (ElementGolden)hostB[inGroupOffsetB + nzOffset];
                }
                hostGolden[inGroupOffsetGolden + i * n + j] = accumulator;
            }
        }
        inGroupOffsetA += currentM * k;
        inGroupOffsetB += singleGroupNZ;
        inGroupOffsetGolden += currentM * n;
    }
}

template<class ElementResult, class ElementCompare>
std::vector<uint64_t> CompareData(const std::vector<ElementResult>& result, const std::vector<ElementCompare>& expect,
    uint32_t computeNum, uint32_t validNum)
{
    const uint32_t computeNumThreshold = 2048;
    const float rtolGeneral = 1.0f / 256;
    const float rtolOverThreshold = 1.0f / 128;

    float rtol = computeNum < computeNumThreshold ? rtolGeneral : rtolOverThreshold;
    std::vector<uint64_t> errorIndices;
    for (uint64_t i = 0; i < validNum; ++i) {
        ElementCompare actualValue = static_cast<ElementCompare>(result[i]);
        ElementCompare expectValue = expect[i];
        float diff = std::fabs(static_cast<float>(actualValue) - static_cast<float>(expectValue));
        if (diff > rtol * std::max(1.0f, std::fabs(static_cast<float>(expectValue)))) {
            std::cout << "At " << i << " expected: " << expectValue << ", but got: " << actualValue << std::endl;
            errorIndices.push_back(i);
        }
    }
    return errorIndices;
}
