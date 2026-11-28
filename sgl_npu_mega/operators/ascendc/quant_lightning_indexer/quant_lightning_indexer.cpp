#include "blade.h"
#include "pk_launch.h"
#include "fp16_t.h"

#include "register/register_quant_lightning_indexer.h"
#include "register/op_host/quant_lightning_indexer_tiling_data.h"
#include "print_callback/print_callback.h"

#include <acl/acl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using fp16_t = op::fp16_t;

namespace {

constexpr uint32_t DEFAULT_AICORE_NUM = 24;
constexpr uint32_t S2_BASE_SIZE = 128;
constexpr uint32_t MAX_S1_BASE_SIZE = 4;
constexpr int64_t BATCH_SIZE = 2;
constexpr int64_t S1_SIZE = 4;
constexpr int64_t N1_SIZE = 64;
constexpr int64_t N2_SIZE = 1;
constexpr int64_t HEAD_DIM = 128;

// Exact encodings of +/-1.0 in the two 8-bit formats used by arch35.
// FP8 E4M3FN: E=0111, M=000. HiFloat8: D=0001 (E=0), M=000.
constexpr uint8_t FP8_E4M3_ONE = 0x38;
constexpr uint8_t FP8_E4M3_NEG_ONE = 0xB8;
constexpr uint8_t HIFLOAT8_ONE = 0x08;
constexpr uint8_t HIFLOAT8_NEG_ONE = 0x88;

struct TestCase {
    std::string name;
    uint32_t qkDtype;
    uint32_t weightsDtype;
    uint32_t scaleDtype;
    int64_t s2Size;
    int64_t actualSeqK0;
    int64_t sparseCount;
    uint32_t sparseMode;
    std::string keyLayout = "BSND";
    int64_t blockSize=0;
};

struct HostInputs {
    std::vector<uint8_t> query;//原始字节给NPU
    std::vector<uint8_t> key;
    std::vector<uint8_t> weights;
    std::vector<uint8_t> queryScale;
    std::vector<uint8_t> keyScale;
    std::vector<int8_t> queryValues;//解码后给CPU
    std::vector<int8_t> keyValues;
    std::vector<float> weightValues;
    std::vector<float> queryScaleValues;
    std::vector<float> keyScaleValues;
};

struct CpuGolden {
    std::vector<int32_t> indices;
    std::vector<float> scores;
    std::vector<float> thresholds;
};

template <typename T>
T AlignUp(T value, T alignment)
{
    return alignment == 0 ? value : (value + alignment - 1) / alignment * alignment;
}

void MallocDevice(void **ptr, size_t size)
{
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(ptr, size, ACL_MEM_MALLOC_HUGE_FIRST));
}

void CopyToDevice(void *dst, const void *src, size_t size)
{
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(dst, size, src, size, ACL_MEMCPY_HOST_TO_DEVICE));
}

void CopyFromDevice(void *dst, const void *src, size_t size)
{
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(dst, size, src, size, ACL_MEMCPY_DEVICE_TO_HOST));
}

template <typename T>
std::vector<uint8_t> ToBytes(const std::vector<T> &values)
{
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

uint32_t MixBits(uint32_t value)
{
    value ^= value >> 16;
    value *= 0x7FEB352DU;
    value ^= value >> 15;
    value *= 0x846CA68BU;
    return value ^ (value >> 16);
}

int8_t MakeSignedUnit(uint32_t seed)
{
    return (MixBits(seed) & 1U) == 0U ? static_cast<int8_t>(-1) : static_cast<int8_t>(1);
}

uint8_t EncodeQkValue(uint32_t qkDtype, int8_t value)
{
    if (qkDtype == Mega::QLI_DTYPE_FLOAT8_E4M3FN) {
        return value < 0 ? FP8_E4M3_NEG_ONE : FP8_E4M3_ONE;
    }
    if (qkDtype == Mega::QLI_DTYPE_HIFLOAT8) {
        return value < 0 ? HIFLOAT8_NEG_ONE : HIFLOAT8_ONE;
    }
    return static_cast<uint8_t>(value);
}

uint16_t FloatToBf16Bits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t roundBias = 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<uint16_t>((bits + roundBias) >> 16);
}

float Bf16BitsToFloat(uint16_t value)
{
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint32_t GetAiCoreNum()
{
    const char *value = std::getenv("QLI_AICORE_NUM");
    if (value == nullptr) {
        return DEFAULT_AICORE_NUM;
    }
    uint32_t coreNum = static_cast<uint32_t>(std::stoul(value));
    if (coreNum == 0) {
        throw std::runtime_error("QLI_AICORE_NUM must be positive.");
    }
    return coreNum;
}

blade::DType GetWeightGraphDtype(uint32_t weightsDtype)
{
    return weightsDtype == Mega::QLI_DTYPE_BFLOAT16 ? blade::DType::BF16 : blade::DType::FP16;
}

blade::DType GetScaleGraphDtype(uint32_t scaleDtype)
{
    return scaleDtype == Mega::QLI_DTYPE_FLOAT32 ? blade::DType::F32 : blade::DType::FP16;
}

void ValidateA5DtypeCombination(const TestCase &testCase)
{
    bool fp8Fp16 = testCase.qkDtype == Mega::QLI_DTYPE_FLOAT8_E4M3FN &&
        testCase.weightsDtype == Mega::QLI_DTYPE_FLOAT16 &&
        testCase.scaleDtype == Mega::QLI_DTYPE_FLOAT16;
    bool fp8Bf16 = testCase.qkDtype == Mega::QLI_DTYPE_FLOAT8_E4M3FN &&
        testCase.weightsDtype == Mega::QLI_DTYPE_BFLOAT16 &&
        testCase.scaleDtype == Mega::QLI_DTYPE_FLOAT32;
    bool hifloat8 = testCase.qkDtype == Mega::QLI_DTYPE_HIFLOAT8 &&
        testCase.weightsDtype == Mega::QLI_DTYPE_BFLOAT16 &&
        testCase.scaleDtype == Mega::QLI_DTYPE_FLOAT32;
    bool int8 = testCase.qkDtype == Mega::QLI_DTYPE_INT8 &&
        testCase.weightsDtype == Mega::QLI_DTYPE_FLOAT16 &&
        testCase.scaleDtype == Mega::QLI_DTYPE_FLOAT16;
    if (!(fp8Fp16 || fp8Bf16 || hifloat8 || int8)) {
        throw std::runtime_error("Unsupported QuantLightningIndexer A5 dtype combination.");
    }
}

float Fp16BitsToFloat(uint16_t value)
{
    float sign = (value & 0x8000U) == 0U ? 1.0f : -1.0f;
    uint16_t exponent = static_cast<uint16_t>((value >> 10) & 0x1FU);
    uint16_t mantissa = static_cast<uint16_t>(value & 0x03FFU);
    if (exponent == 0U) {
        return sign * std::ldexp(static_cast<float>(mantissa), -24);
    }
    if (exponent == 0x1FU) {
        return mantissa == 0U
            ? sign * std::numeric_limits<float>::infinity()
            : std::numeric_limits<float>::quiet_NaN();
    }
    return sign * std::ldexp(1.0f + static_cast<float>(mantissa) / 1024.0f,
                             static_cast<int>(exponent) - 15);
}

float MakeUniformValue(size_t index, uint32_t seed, float low, float high)
{
    uint32_t bits = MixBits(seed ^ (static_cast<uint32_t>(index) * 0x9E3779B9U));
    float unit = static_cast<float>(bits >> 8) * (1.0f / 16777216.0f);
    return low + (high - low) * unit;
}

std::vector<float> BuildUniformValues(size_t count, uint32_t seed, float low, float high)
{
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = MakeUniformValue(i, seed, low, high);
    }
    return values;
}

std::vector<uint8_t> EncodeFp16(const std::vector<float> &values)
{
    std::vector<fp16_t> encoded(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        encoded[i] = static_cast<fp16_t>(values[i]);
    }
    return ToBytes(encoded);
}

std::vector<uint8_t> EncodeBf16(const std::vector<float> &values)
{
    std::vector<uint16_t> encoded(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        encoded[i] = FloatToBf16Bits(values[i]);
    }
    return ToBytes(encoded);
}

std::vector<float> DecodeFp16(const std::vector<uint8_t> &bytes)
{
    std::vector<float> values(bytes.size() / sizeof(uint16_t));
    for (size_t i = 0; i < values.size(); ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, bytes.data() + i * sizeof(bits), sizeof(bits));
        values[i] = Fp16BitsToFloat(bits);
    }
    return values;
}

std::vector<float> DecodeBf16(const std::vector<uint8_t> &bytes)
{
    std::vector<float> values(bytes.size() / sizeof(uint16_t));
    for (size_t i = 0; i < values.size(); ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, bytes.data() + i * sizeof(bits), sizeof(bits));
        values[i] = Bf16BitsToFloat(bits);
    }
    return values;
}

float RoundToFp16(float value)
{
    fp16_t encoded = static_cast<fp16_t>(value);
    uint16_t bits = 0;
    static_assert(sizeof(encoded) == sizeof(bits), "Unexpected fp16_t size.");
    std::memcpy(&bits, &encoded, sizeof(bits));
    return Fp16BitsToFloat(bits);
}

HostInputs BuildHostInputs(const TestCase &testCase)
{
    HostInputs inputs;
    size_t queryElements = static_cast<size_t>(BATCH_SIZE * S1_SIZE * N1_SIZE * HEAD_DIM);
    size_t keyElements = static_cast<size_t>(BATCH_SIZE * testCase.s2Size * N2_SIZE * HEAD_DIM);
    size_t groupElements = static_cast<size_t>(BATCH_SIZE * S1_SIZE * N1_SIZE);
    size_t keyScaleElements = static_cast<size_t>(BATCH_SIZE * testCase.s2Size * N2_SIZE);
    inputs.query.resize(queryElements);
    inputs.key.resize(keyElements);
    inputs.queryValues.resize(queryElements);
    inputs.keyValues.resize(keyElements);

    for (int64_t bIdx = 0; bIdx < BATCH_SIZE; ++bIdx) {
        for (int64_t s1Idx = 0; s1Idx < S1_SIZE; ++s1Idx) {
        for (int64_t gIdx = 0; gIdx < N1_SIZE; ++gIdx) {
            for (int64_t dIdx = 0; dIdx < HEAD_DIM; ++dIdx) {
                size_t offset = static_cast<size_t>(
                    ((((bIdx * S1_SIZE) + s1Idx) * N1_SIZE + gIdx) * HEAD_DIM) + dIdx);
                uint32_t seed = static_cast<uint32_t>(
                    bIdx * 0x9E37 + s1Idx * 0x27D4 + gIdx * 0x85EB + dIdx * 0xC2B2 + 17);
                int8_t value = MakeSignedUnit(seed);
                inputs.queryValues[offset] = value;
                inputs.query[offset] = EncodeQkValue(testCase.qkDtype, value);
            }
        }
        }

        for (int64_t s2Idx = 0; s2Idx < testCase.s2Size; ++s2Idx) {
            for (int64_t dIdx = 0; dIdx < HEAD_DIM; ++dIdx) {
                size_t offset = static_cast<size_t>(((bIdx * testCase.s2Size + s2Idx) * HEAD_DIM) + dIdx);
                uint32_t seed = static_cast<uint32_t>(bIdx * 0x27D4 + s2Idx * 0x1656 + dIdx * 0x9E37 + 29);
                int8_t value = MakeSignedUnit(seed);
                inputs.keyValues[offset] = value;
                inputs.key[offset] = EncodeQkValue(testCase.qkDtype, value);
            }
        }
    }

    std::vector<float> randomWeights = BuildUniformValues(groupElements, 0x13579BDFU, -130.0f, 130.0f);
    std::vector<float> randomQueryScale = BuildUniformValues(groupElements, 0x2468ACE0U, 0.0f, 255.0f);
    std::vector<float> randomKeyScale = BuildUniformValues(keyScaleElements, 0xFDB97531U, 0.0f, 65504.0f);

    inputs.weights = testCase.weightsDtype == Mega::QLI_DTYPE_BFLOAT16
        ? EncodeBf16(randomWeights) : EncodeFp16(randomWeights);
    inputs.weightValues = testCase.weightsDtype == Mega::QLI_DTYPE_BFLOAT16
        ? DecodeBf16(inputs.weights) : DecodeFp16(inputs.weights);
    if (testCase.scaleDtype == Mega::QLI_DTYPE_FLOAT32) {
        inputs.queryScaleValues = std::move(randomQueryScale);
        inputs.keyScaleValues = std::move(randomKeyScale);
        inputs.queryScale = ToBytes(inputs.queryScaleValues);
        inputs.keyScale = ToBytes(inputs.keyScaleValues);
    } else {
        inputs.queryScale = EncodeFp16(randomQueryScale);
        inputs.keyScale = EncodeFp16(randomKeyScale);
        inputs.queryScaleValues = DecodeFp16(inputs.queryScale);
        inputs.keyScaleValues = DecodeFp16(inputs.keyScale);
    }
    return inputs;
}

int64_t GetVisibleS2Len(const TestCase &testCase,
                        int64_t s1Idx,
                        int32_t actualSeqQ,
                        int32_t actualSeqK)
{
    if (testCase.sparseMode != 3) {
        return actualSeqK;
    }
    int64_t visible = static_cast<int64_t>(actualSeqK) - actualSeqQ + s1Idx + 1;
    return std::max<int64_t>(0, std::min<int64_t>(visible, actualSeqK));
}

CpuGolden BuildCpuGolden(const TestCase &testCase,
                         const HostInputs &inputs,
                         const std::vector<int32_t> &actualSeqQ,
                         const std::vector<int32_t> &actualSeqK)
{
    struct ScoredIndex {
        float score;
        int32_t index;
    };

    CpuGolden golden;
    golden.indices.assign(static_cast<size_t>(BATCH_SIZE * S1_SIZE * testCase.sparseCount), -1);
    golden.scores.assign(static_cast<size_t>(BATCH_SIZE * S1_SIZE * testCase.s2Size),
                         -std::numeric_limits<float>::infinity());
    golden.thresholds.assign(static_cast<size_t>(BATCH_SIZE * S1_SIZE),
                             -std::numeric_limits<float>::infinity());
    for (int64_t bIdx = 0; bIdx < BATCH_SIZE; ++bIdx) {
        for (int64_t s1Idx = 0; s1Idx < S1_SIZE; ++s1Idx) {
            int64_t validS2 = GetVisibleS2Len(
                testCase, s1Idx, actualSeqQ[static_cast<size_t>(bIdx)],
                actualSeqK[static_cast<size_t>(bIdx)]);
            std::vector<ScoredIndex> scores;
            scores.reserve(static_cast<size_t>(validS2));
            for (int64_t s2Idx = 0; s2Idx < validS2; ++s2Idx) {
                float reduced = 0.0f;
                for (int64_t gIdx = 0; gIdx < N1_SIZE; ++gIdx) {
                    int32_t dot = 0;
                    for (int64_t dIdx = 0; dIdx < HEAD_DIM; ++dIdx) {
                        size_t qOffset = static_cast<size_t>(
                            ((((bIdx * S1_SIZE) + s1Idx) * N1_SIZE + gIdx) * HEAD_DIM) + dIdx);
                        size_t kOffset = static_cast<size_t>(
                            (((bIdx * testCase.s2Size + s2Idx) * HEAD_DIM) + dIdx));
                        dot += static_cast<int32_t>(inputs.queryValues[qOffset]) *
                               static_cast<int32_t>(inputs.keyValues[kOffset]);
                    }
                    float qk = static_cast<float>(dot);
                    if (testCase.qkDtype == Mega::QLI_DTYPE_INT8) {
                        qk = RoundToFp16(std::max(qk / 1024.0f, 0.0f));
                    } else {
                        qk = std::max(qk, 0.0f);
                    }
                    size_t groupOffset = static_cast<size_t>(
                        ((bIdx * S1_SIZE + s1Idx) * N1_SIZE) + gIdx);
                    float weightedScale = inputs.weightValues[groupOffset] *
                                          inputs.queryScaleValues[groupOffset];
                    if (testCase.qkDtype == Mega::QLI_DTYPE_INT8) {
                        weightedScale = RoundToFp16(weightedScale);
                    }
                    reduced += weightedScale * qk;
                }
                size_t scaleOffset = static_cast<size_t>(bIdx * testCase.s2Size + s2Idx);
                float score = reduced * inputs.keyScaleValues[scaleOffset];
                if (testCase.qkDtype != Mega::QLI_DTYPE_INT8) {
                    score = Bf16BitsToFloat(FloatToBf16Bits(score));
                }
                size_t scoreOffset = static_cast<size_t>(
                    (bIdx * S1_SIZE + s1Idx) * testCase.s2Size + s2Idx);
                golden.scores[scoreOffset] = score;
                scores.push_back({score, static_cast<int32_t>(s2Idx)});
            }

            std::stable_sort(scores.begin(), scores.end(), [](const ScoredIndex &lhs, const ScoredIndex &rhs) {
                return lhs.score > rhs.score;
            });
            size_t selected = std::min(scores.size(), static_cast<size_t>(testCase.sparseCount));
            size_t rowIdx = static_cast<size_t>(bIdx * S1_SIZE + s1Idx);
            if (selected > 0) {
                golden.thresholds[rowIdx] = scores[selected - 1].score;
            }
            size_t outputBase = rowIdx * static_cast<size_t>(testCase.sparseCount);
            for (size_t rank = 0; rank < selected; ++rank) {
                golden.indices[outputBase + rank] = scores[rank].index;
            }
        }
    }
    return golden;
}

bool IsNearThreshold(float value, float threshold)
{
    if (threshold == 0.0f) {
        return value == 0.0f;
    }
    return std::abs(value - threshold) / std::abs(threshold) <= 1.0e-4f;
}

bool CheckTopK(const TestCase &testCase,
               const std::vector<int32_t> &actualSeqQ,
               const std::vector<int32_t> &actualSeqK,
               const CpuGolden &golden,
               const std::vector<int32_t> &output)
{
    bool pass = true;
    size_t setMismatchCount = 0;
    size_t orderMismatchCount = 0;

    for (int64_t bIdx = 0; bIdx < BATCH_SIZE; ++bIdx) {
        for (int64_t s1Idx = 0; s1Idx < S1_SIZE; ++s1Idx) {
        size_t rowIdx = static_cast<size_t>(bIdx * S1_SIZE + s1Idx);
        size_t outputBase = rowIdx * static_cast<size_t>(testCase.sparseCount);
        std::vector<int32_t> expectedRow(
            golden.indices.begin() + outputBase,
            golden.indices.begin() + outputBase + static_cast<size_t>(testCase.sparseCount));
        std::vector<int32_t> actualRow(static_cast<size_t>(testCase.sparseCount));

        for (int64_t rank = 0; rank < testCase.sparseCount; ++rank) {
            actualRow[static_cast<size_t>(rank)] = output[outputBase + static_cast<size_t>(rank)];
            if (actualRow[static_cast<size_t>(rank)] != expectedRow[static_cast<size_t>(rank)]) {
                ++orderMismatchCount;
            }
        }

        int64_t visibleS2 = GetVisibleS2Len(
            testCase, s1Idx, actualSeqQ[static_cast<size_t>(bIdx)],
            actualSeqK[static_cast<size_t>(bIdx)]);
        int64_t validCount = std::min<int64_t>(visibleS2, testCase.sparseCount);
        std::vector<int32_t> expectedValid(expectedRow.begin(), expectedRow.begin() + validCount);
        std::vector<int32_t> actualValid;
        size_t invalidCount = 0;
        for (int32_t index : actualRow) {
            if (index == -1) {
                ++invalidCount;
            } else if (index < 0 || index >= visibleS2) {
                std::cerr << "[" << testCase.name << "] invalid output index: batch=" << bIdx
                          << ", s1=" << s1Idx << ", index=" << index << std::endl;
                pass = false;
            } else {
                actualValid.push_back(index);
            }
        }
        if (actualValid.size() != static_cast<size_t>(validCount) ||
            invalidCount != static_cast<size_t>(testCase.sparseCount - validCount)) {
            std::cerr << "[" << testCase.name << "] valid/-1 count mismatch: batch=" << bIdx
                      << ", s1=" << s1Idx
                      << ", expected_valid=" << validCount
                      << ", actual_valid=" << actualValid.size()
                      << ", actual_minus_one=" << invalidCount << std::endl;
            pass = false;
        }

        std::sort(expectedValid.begin(), expectedValid.end());
        std::sort(actualValid.begin(), actualValid.end());
        if (std::adjacent_find(actualValid.begin(), actualValid.end()) != actualValid.end()) {
            std::cerr << "[" << testCase.name << "] duplicate TopK index: batch=" << bIdx
                      << ", s1=" << s1Idx << std::endl;
            pass = false;
        }

        std::vector<int32_t> onlyExpected;
        std::vector<int32_t> onlyActual;
        std::set_difference(expectedValid.begin(), expectedValid.end(),
                            actualValid.begin(), actualValid.end(), std::back_inserter(onlyExpected));
        std::set_difference(actualValid.begin(), actualValid.end(),
                            expectedValid.begin(), expectedValid.end(), std::back_inserter(onlyActual));
        float threshold = golden.thresholds[rowIdx];
        bool equivalentAtBoundary = onlyExpected.size() == onlyActual.size();
        //检查onlyExpected和onlyActual是否是边界元素，如果是，可以接受
        for (int32_t index : onlyExpected) {
            float score = golden.scores[rowIdx * static_cast<size_t>(testCase.s2Size) + index];
            equivalentAtBoundary = equivalentAtBoundary && IsNearThreshold(score, threshold);
        }
        for (int32_t index : onlyActual) {
            float score = golden.scores[rowIdx * static_cast<size_t>(testCase.s2Size) + index];
            equivalentAtBoundary = equivalentAtBoundary && IsNearThreshold(score, threshold);
        }
        //差异元素不在边界附近
        if (!equivalentAtBoundary) {
            setMismatchCount += std::max(onlyExpected.size(), onlyActual.size());
            pass = false;
            size_t shown = std::min<size_t>(16, std::max(onlyExpected.size(), onlyActual.size()));
            for (size_t i = 0; i < shown; ++i) {
                std::cerr << "[" << testCase.name << "] TopK set mismatch: batch=" << bIdx
                          << ", s1=" << s1Idx
                          << ", expected=" << (i < onlyExpected.size() ? onlyExpected[i] : -1)
                          << ", actual=" << (i < onlyActual.size() ? onlyActual[i] : -1)
                          << ", threshold=" << threshold << std::endl;
            }
        } else if (!onlyExpected.empty()) {
            std::cout << "[" << testCase.name << "] batch " << bIdx << ", s1 " << s1Idx << " accepted "
                      << onlyExpected.size() << " boundary-equivalent TopK replacement(s)." << std::endl;
        }
        }
    }
    std::cout << std::endl;
    std::cout << "[" << testCase.name << "] TopK index set: "
              << (pass ? "PASS" : "FAIL")
              << ", set_mismatches=" << setMismatchCount << std::endl;
    return pass;
}

template <typename ScoreKey>
void DumpScoreWorkspaceTyped(const TestCase &testCase,
                             const std::vector<uint8_t> &workspace,
                             uint32_t aiCoreNum)
{
    size_t alignedS2 = AlignUp(static_cast<size_t>(testCase.s2Size), static_cast<size_t>(S2_BASE_SIZE));
    size_t s1BaseSize = BATCH_SIZE * S1_SIZE <= 64 ? MAX_S1_BASE_SIZE / 2 : MAX_S1_BASE_SIZE;
    size_t singleCoreBytes = s1BaseSize * alignedS2 * sizeof(ScoreKey);
    size_t shown = 0;

    for (uint32_t coreIdx = 0; coreIdx < aiCoreNum && shown < 4; ++coreIdx) {
        size_t coreOffset = static_cast<size_t>(coreIdx) * singleCoreBytes;
        if (coreOffset + alignedS2 * sizeof(ScoreKey) > workspace.size()) {
            break;
        }
        const ScoreKey *row = reinterpret_cast<const ScoreKey *>(workspace.data() + coreOffset);
        size_t nonzero = 0;
        size_t increasing = 0;
        for (int64_t i = 0; i < testCase.s2Size; ++i) {
            nonzero += row[i] != 0;
            if (i > 0 && row[i] > row[i - 1]) {
                ++increasing;
            }
        }
        if (nonzero == 0) {
            continue;
        }

        auto sample = [&](int64_t index) -> uint64_t {
            return static_cast<uint64_t>(row[static_cast<size_t>(index)]);
        };
        std::cout << "[" << testCase.name << "] score workspace: core=" << coreIdx
                  << ", nonzero=" << nonzero
                  << ", increasing_adjacent=" << increasing
                  << ", key[0]=" << sample(0)
                  << ", key[255]=" << sample(255)
                  << ", key[256]=" << sample(256)
                  << ", key[1535]=" << sample(1535)
                  << ", key[2047]=" << sample(2047)
                  << ", key[2303]=" << sample(2303)
                  << std::endl;
        std::cout << "[" << testCase.name << "] first 16 score keys: ";
        for (size_t i = 0; i < 16; ++i) {
            std::cout << sample(static_cast<int64_t>(i)) << " ";
        }
        std::cout << std::endl;
        ++shown;
    }
}

void DumpOutputStats(const TestCase &testCase,
                     const std::vector<int32_t> &actualSeqQ,
                     const std::vector<int32_t> &actualSeqK,
                     const std::vector<int32_t> &output)
{
    for (int64_t bIdx = 0; bIdx < BATCH_SIZE; ++bIdx) {
        for (int64_t s1Idx = 0; s1Idx < S1_SIZE; ++s1Idx) {
        int64_t visibleS2 = GetVisibleS2Len(
            testCase, s1Idx, actualSeqQ[static_cast<size_t>(bIdx)],
            actualSeqK[static_cast<size_t>(bIdx)]);
        size_t base = static_cast<size_t>(
            (bIdx * S1_SIZE + s1Idx) * testCase.sparseCount);
        std::vector<int32_t> row(output.begin() + base,
                                 output.begin() + base + static_cast<size_t>(testCase.sparseCount));
        size_t negative = 0;
        size_t outOfRange = 0;
        size_t even = 0;
        size_t odd = 0;
        int32_t minIndex = std::numeric_limits<int32_t>::max();
        int32_t maxIndex = std::numeric_limits<int32_t>::min();
        for (int32_t index : row) {
            if (index < 0) {
                ++negative;
                continue;
            }
            if (index >= visibleS2) {
                ++outOfRange;
            }
            minIndex = std::min(minIndex, index);
            maxIndex = std::max(maxIndex, index);
            (index % 2 == 0 ? even : odd)++;
        }
        std::sort(row.begin(), row.end());
        size_t unique = static_cast<size_t>(std::unique(row.begin(), row.end()) - row.begin());
        std::cout << "[" << testCase.name << "] output stats: batch=" << bIdx
                  << ", s1=" << s1Idx
                  << ", visible_s2=" << visibleS2
                  << ", min=" << (minIndex == std::numeric_limits<int32_t>::max() ? -1 : minIndex)
                  << ", max=" << (maxIndex == std::numeric_limits<int32_t>::min() ? -1 : maxIndex)
                  << ", unique=" << unique
                  << ", negative=" << negative
                  << ", out_of_range=" << outOfRange
                  << ", even=" << even
                  << ", odd=" << odd
                  << std::endl;
        }
    }
}

void DumpScoreWorkspace(const TestCase &testCase,
                        const void *workspaceDevice,
                        size_t workspaceBytes,
                        uint32_t aiCoreNum)
{
    std::vector<uint8_t> workspace(workspaceBytes);
    CopyFromDevice(workspace.data(), workspaceDevice, workspaceBytes);
    if (testCase.qkDtype == Mega::QLI_DTYPE_INT8) {
        DumpScoreWorkspaceTyped<uint32_t>(testCase, workspace, aiCoreNum);
    } else {
        DumpScoreWorkspaceTyped<uint16_t>(testCase, workspace, aiCoreNum);
    }
}

bool RunCase(const TestCase &testCase, aclrtStream stream, uint32_t aiCoreNum)
{
    using namespace blade;

    ValidateA5DtypeCombination(testCase);
    std::cout << "\n========== Running " << testCase.name << " ==========" << std::endl;

    const std::vector<int32_t> actualSeqQ = {
        static_cast<int32_t>(S1_SIZE), static_cast<int32_t>(S1_SIZE)};
    const std::vector<int32_t> actualSeqK = {
        static_cast<int32_t>(testCase.actualSeqK0),
        static_cast<int32_t>(std::min<int64_t>(1536, testCase.s2Size))};
    const std::vector<int64_t> actualSeqQAttr = {S1_SIZE, S1_SIZE};
    // Deliberately stale static fallback: batch 1's runtime tensor below is
    // shorter.  This verifies that graph execution uses the tensor value,
    // rather than baking these attributes into the kernel behavior.
    const std::vector<int64_t> actualSeqKAttr = {
        testCase.s2Size,
        testCase.s2Size};

    bool isPageAttention = testCase.keyLayout == "PA_BSND";
    int64_t maxBlockNumPerBatch = isPageAttention
        ? AlignUp(testCase.s2Size, testCase.blockSize) / testCase.blockSize
        : 1;
    int64_t physicalBlockNum = isPageAttention
        ? BATCH_SIZE * maxBlockNumPerBatch
        : BATCH_SIZE;
    int64_t physicalKeyTokenNum = isPageAttention
        ? physicalBlockNum * testCase.blockSize
        : BATCH_SIZE * testCase.s2Size;

    size_t queryElements = static_cast<size_t>(BATCH_SIZE * S1_SIZE * N1_SIZE * HEAD_DIM);
    size_t keyElements = static_cast<size_t>(
        physicalKeyTokenNum * N2_SIZE * HEAD_DIM);
    size_t weightsElements = static_cast<size_t>(BATCH_SIZE * S1_SIZE * N1_SIZE);
    size_t queryScaleElements = weightsElements;
    size_t keyScaleElements = static_cast<size_t>(
        physicalKeyTokenNum * N2_SIZE);
    size_t blockTableElements = static_cast<size_t>(
        BATCH_SIZE * maxBlockNumPerBatch);
    size_t outputElements = static_cast<size_t>(BATCH_SIZE * S1_SIZE * N2_SIZE * testCase.sparseCount);

    size_t queryBytes = queryElements;
    size_t keyBytes = keyElements;
    size_t weightsBytes = weightsElements * sizeof(uint16_t);
    size_t scaleElementBytes = testCase.scaleDtype == Mega::QLI_DTYPE_FLOAT32
        ? sizeof(float) : sizeof(fp16_t);
    size_t queryScaleBytes = queryScaleElements * scaleElementBytes;
    size_t keyScaleBytes = keyScaleElements * scaleElementBytes;
    size_t actualSeqBytes = static_cast<size_t>(BATCH_SIZE) * sizeof(int32_t);
    size_t blockTableBytes = blockTableElements * sizeof(int32_t);
    size_t sparseCountShapeBytes = static_cast<size_t>(testCase.sparseCount);

    size_t singleCoreScoreBytes = static_cast<size_t>(MAX_S1_BASE_SIZE) *
        AlignUp(static_cast<size_t>(testCase.s2Size), static_cast<size_t>(S2_BASE_SIZE)) * sizeof(uint32_t);
    size_t workspaceBytes = aiCoreNum * singleCoreScoreBytes;

    void *queryDevice = nullptr;
    void *keyDevice = nullptr;
    void *weightsDevice = nullptr;
    void *queryScaleDevice = nullptr;
    void *keyScaleDevice = nullptr;
    void *actualSeqQDevice = nullptr;
    void *actualSeqKDevice = nullptr;
    void *blockTableDevice = nullptr;
    

    MallocDevice(&queryDevice, queryBytes);
    MallocDevice(&keyDevice, keyBytes);
    MallocDevice(&weightsDevice, weightsBytes);
    MallocDevice(&queryScaleDevice, queryScaleBytes);
    MallocDevice(&keyScaleDevice, keyScaleBytes);
    MallocDevice(&actualSeqQDevice, actualSeqBytes);
    MallocDevice(&actualSeqKDevice, actualSeqBytes);
    MallocDevice(&blockTableDevice, blockTableBytes);


    HostInputs hostInputs = BuildHostInputs(testCase);
    CpuGolden golden = BuildCpuGolden(testCase, hostInputs, actualSeqQ, actualSeqK);
    std::vector<int32_t> hostBlockTable(blockTableElements, 0);
    std::vector<uint8_t> keyStorage = hostInputs.key;
    std::vector<uint8_t> keyScaleStorage = hostInputs.keyScale;

    if (isPageAttention) {
        keyStorage.assign(keyBytes, 0);
        keyScaleStorage.assign(keyScaleBytes, 0);
        size_t keyTokenBytes = static_cast<size_t>(N2_SIZE * HEAD_DIM);
        size_t scaleTokenBytes = static_cast<size_t>(N2_SIZE) * scaleElementBytes;
        for (int64_t bIdx = 0; bIdx < BATCH_SIZE; ++bIdx) {
            for (int64_t logicalBlock = 0;logicalBlock < maxBlockNumPerBatch; ++logicalBlock) {
                int64_t tableOffset = bIdx * maxBlockNumPerBatch + logicalBlock;
                int64_t physicalBlock = physicalBlockNum - 1 - tableOffset;
                hostBlockTable[tableOffset] = static_cast<int32_t>(physicalBlock);

                int64_t logicalToken = logicalBlock * testCase.blockSize;
                int64_t copyTokens = std::min(
                    testCase.blockSize, testCase.s2Size - logicalToken);
                if (copyTokens <= 0) {
                    continue;
                }
                size_t keySrcOffset = static_cast<size_t>(
                    (bIdx * testCase.s2Size + logicalToken) * keyTokenBytes);
                size_t keyDstOffset = static_cast<size_t>(
                    physicalBlock * testCase.blockSize * keyTokenBytes);
                std::memcpy(keyStorage.data() + keyDstOffset,
                            hostInputs.key.data() + keySrcOffset,
                            static_cast<size_t>(copyTokens) * keyTokenBytes);

                size_t scaleSrcOffset = static_cast<size_t>(
                    (bIdx * testCase.s2Size + logicalToken) * scaleTokenBytes);
                size_t scaleDstOffset = static_cast<size_t>(
                    physicalBlock * testCase.blockSize * scaleTokenBytes);
                std::memcpy(keyScaleStorage.data() + scaleDstOffset,
                            hostInputs.keyScale.data() + scaleSrcOffset,
                            static_cast<size_t>(copyTokens) * scaleTokenBytes);
            }
        }
    }

    CopyToDevice(queryDevice, hostInputs.query.data(), queryBytes);
    CopyToDevice(keyDevice, keyStorage.data(), keyBytes);
    CopyToDevice(weightsDevice, hostInputs.weights.data(), weightsBytes);
    CopyToDevice(queryScaleDevice, hostInputs.queryScale.data(), queryScaleBytes);
    CopyToDevice(keyScaleDevice, keyScaleStorage.data(), keyScaleBytes);
    CopyToDevice(actualSeqQDevice, actualSeqQ.data(), actualSeqBytes);
    CopyToDevice(actualSeqKDevice, actualSeqK.data(), actualSeqBytes);
    CopyToDevice(blockTableDevice, hostBlockTable.data(), blockTableBytes);


    GraphBuilder graphBuilder;

    GraphTensor queryTensor = graphBuilder
        .tensor("query", {BATCH_SIZE, S1_SIZE, N1_SIZE, HEAD_DIM}, DType::I8)
        .pool(MemoryPool::External)
        .addr(queryDevice);
    GraphTensor keyTensor = graphBuilder
        .tensor("key",
                isPageAttention
                    ? std::vector<int64_t>{physicalBlockNum, testCase.blockSize, N2_SIZE, HEAD_DIM}
                    : std::vector<int64_t>{BATCH_SIZE, testCase.s2Size, N2_SIZE, HEAD_DIM},
                DType::I8)
        .pool(MemoryPool::External)
        .addr(keyDevice);
    GraphTensor weightsTensor = graphBuilder
        .tensor("weights", {BATCH_SIZE, S1_SIZE, N1_SIZE}, GetWeightGraphDtype(testCase.weightsDtype))
        .pool(MemoryPool::External)
        .addr(weightsDevice);
    GraphTensor queryScaleTensor = graphBuilder
        .tensor("query_dequant_scale", {BATCH_SIZE, S1_SIZE, N1_SIZE}, GetScaleGraphDtype(testCase.scaleDtype))
        .pool(MemoryPool::External)
        .addr(queryScaleDevice);
    GraphTensor keyScaleTensor = graphBuilder
        .tensor("key_dequant_scale",
                isPageAttention
                    ? std::vector<int64_t>{physicalBlockNum, testCase.blockSize, N2_SIZE}
                    : std::vector<int64_t>{BATCH_SIZE, testCase.s2Size, N2_SIZE},
                GetScaleGraphDtype(testCase.scaleDtype))
        .pool(MemoryPool::External)
        .addr(keyScaleDevice);
    GraphTensor actualSeqQTensor = graphBuilder
        .tensor("actual_seq_lengths_query", {BATCH_SIZE}, DType::I32)
        .pool(MemoryPool::External)
        .addr(actualSeqQDevice);
    GraphTensor actualSeqKTensor = graphBuilder
        .tensor("actual_seq_lengths_key", {BATCH_SIZE}, DType::I32)
        .pool(MemoryPool::External)
        .addr(actualSeqKDevice);
    GraphTensor blockTableTensor = graphBuilder
        .tensor("block_table", {BATCH_SIZE, maxBlockNumPerBatch}, DType::I32)
        .pool(MemoryPool::External)
        .addr(blockTableDevice);

    OpAttributes attrs;
    attrs.items["layout_query"] = std::string("BSND");
    attrs.items["layout_key"] = testCase.keyLayout;
    attrs.items["sparse_count"] = testCase.sparseCount;
    attrs.items["sparse_mode"] = static_cast<int64_t>(testCase.sparseMode);
    attrs.items["query_quant_mode"] = static_cast<int64_t>(0);
    attrs.items["key_quant_mode"] = static_cast<int64_t>(0);
    attrs.items["is_ascend_950"] = static_cast<int64_t>(1);
    attrs.items["qk_dtype"] = static_cast<int64_t>(testCase.qkDtype);
    attrs.items["weights_dtype"] = static_cast<int64_t>(testCase.weightsDtype);
    attrs.items["scale_dtype"] = static_cast<int64_t>(testCase.scaleDtype);
    attrs.items["actual_seq_lengths_query"] = actualSeqQAttr;
    attrs.items["actual_seq_lengths_key"] = actualSeqKAttr;

    auto result = ops::quant_lightning_indexer(
        attrs,
        queryTensor,
        keyTensor,
        weightsTensor,
        queryScaleTensor,
        keyScaleTensor,
        actualSeqQTensor,
        actualSeqKTensor,
        blockTableTensor);


    OpGraph graph = graphBuilder.buildOpGraph();
    LaunchPlanner planner;
    CompileOptions compileOptions;
    const char *megaKernelHome = std::getenv("MEGA_KERNEL_HOME");
    compileOptions.mega_kernel_home = megaKernelHome == nullptr ? "" : megaKernelHome;
    auto plan = planner.buildLaunchPlan<pk_runtime::callbacks::PrintCtx>(graph, compileOptions);

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.updateTensorAddress("query", queryDevice);
    bufferManager.updateTensorAddress("key", keyDevice);
    bufferManager.updateTensorAddress("weights", weightsDevice);
    bufferManager.updateTensorAddress("query_dequant_scale", queryScaleDevice);
    bufferManager.updateTensorAddress("key_dequant_scale", keyScaleDevice);
    bufferManager.updateTensorAddress("actual_seq_lengths_query", actualSeqQDevice);
    bufferManager.updateTensorAddress("actual_seq_lengths_key", actualSeqKDevice);
    bufferManager.updateTensorAddress("block_table", blockTableDevice);

    bufferManager.bindOpHandles();

    std::string callbackPath = compileOptions.mega_kernel_home + "/libprint_callback.so";
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(
        plan.opHandles.data(),
        plan.opHandles.size(),
        aiCoreNum,
        1,
        stream,
        callbackPath.c_str(),
        plan.serializedCbCtx.data(),
        plan.serializedCbCtx.size()));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stream));

    std::vector<int32_t> hostOutput(outputElements, -2);
    bufferManager.copyFromTensor(hostOutput.data(), result.id());
    // DumpScoreWorkspace(testCase, workspaceDevice, workspaceBytes, aiCoreNum);
    DumpOutputStats(testCase, actualSeqQ, actualSeqK, hostOutput);
    bool pass = CheckTopK(testCase, actualSeqQ, actualSeqK, golden, hostOutput);

    aclrtFree(queryDevice);
    aclrtFree(keyDevice);
    aclrtFree(weightsDevice);
    aclrtFree(queryScaleDevice);
    aclrtFree(keyScaleDevice);
    aclrtFree(actualSeqQDevice);
    aclrtFree(actualSeqKDevice);
    aclrtFree(blockTableDevice);
    return pass;
}

} // namespace

int main()
{
    const TestCase testCase = {
            "fp8_bf16_fp32",
            Mega::QLI_DTYPE_FLOAT8_E4M3FN,
            Mega::QLI_DTYPE_BFLOAT16,
            Mega::QLI_DTYPE_FLOAT32,
            2304,
            2304,
            2048,
            3,
            "PA_BSND",
            128,
        };
     /* 
        query/key , weights , query_dequant_scale/key_dequant_scale 分别支持下面的输入类型 
            FP8 + FP16:       FLOAT8_E4M3FN, FLOAT16,  FLOAT16
            FP8 + BF16/F32:   FLOAT8_E4M3FN, BFLOAT16, FLOAT32
            HiFloat8 + BF16:  HIFLOAT8,      BFLOAT16, FLOAT32
            INT8 + FP16:      INT8,          FLOAT16,  FLOAT16
    */
    /*
        为了便于构造测试属于，PA_BSND格式的K是从BSND转换过来的，因此测试用例构造需要用到s2
        针对不同输入类型，有以下测试样本：
            const TestCase testCase = {
                "int8_fp16",
                Mega::QLI_DTYPE_INT8,
                Mega::QLI_DTYPE_FLOAT16,
                Mega::QLI_DTYPE_FLOAT16,
                2304,
                2304,
                2048,
                3,
            };
        const TestCase testCase = {
            "fp8_fp16",
            Mega::QLI_DTYPE_FLOAT8_E4M3FN,
            Mega::QLI_DTYPE_FLOAT16,
            Mega::QLI_DTYPE_FLOAT16,
            2304, // S2 size
            2304, // batch 0 actualSeqK
            2048, // sparseCount
            3,//sparse_mode
        };
        const TestCase testCase = {
            "fp8_bf16_fp32",
            Mega::QLI_DTYPE_FLOAT8_E4M3FN,
            Mega::QLI_DTYPE_BFLOAT16,
            Mega::QLI_DTYPE_FLOAT32,
            2304,
            2304,
            2048,
            3,
        };
        const TestCase testCase = {
            "hifloat8_bf16_fp32",
            Mega::QLI_DTYPE_HIFLOAT8,
            Mega::QLI_DTYPE_BFLOAT16,
            Mega::QLI_DTYPE_FLOAT32,
            2304,
            2304,
            2048,
            3,
        };
    */
    const char *deviceIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = deviceIdEnv == nullptr ? 0 : std::stoi(deviceIdEnv);

    aclrtStream stream = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stream));
    uint32_t aiCoreNum = GetAiCoreNum();
    std::cout << "QuantLightningIndexer test AIC worker count: " << aiCoreNum << std::endl;
    std::cout << "Running exactly one test case: " << testCase.name << std::endl;
    bool pass = RunCase(testCase, stream, aiCoreNum);

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stream));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    std::cout << "\nQuantLightningIndexer A5 test [" << testCase.name << "]: "
              << (pass ? "PASS" : "FAIL") << std::endl;
    return pass ? 0 : 1;
}
