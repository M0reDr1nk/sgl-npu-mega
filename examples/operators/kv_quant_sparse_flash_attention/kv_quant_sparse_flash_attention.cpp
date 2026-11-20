#include "blade.h"
#include "megakernel.h"
#include "fp16_t.h"

#include "register/register_kv_quant_sparse_flash_attention.h"
#include "register/op_host/kv_quant_sparse_flash_attention_tiling_data.h"
#include "print_callback/print_callback.h"

#include <acl/acl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using fp16_t = op::fp16_t;

namespace {

constexpr int64_t KV_HEADS = 1;
constexpr int64_t Q_DIM = 576;
constexpr int64_t LATENT_DIM = 512;
constexpr int64_t ROPE_DIM = 64;
constexpr int64_t PACKED_K_DIM = 656;
constexpr int64_t SCALE_GROUP = 128;
constexpr int64_t SCALE_COUNT = LATENT_DIM / SCALE_GROUP;
const float SOFTMAX_SCALE = 0.041666666666666664F; // 1 / sqrt(576)
constexpr uint32_t DEFAULT_AICORE_NUM = 24;

constexpr uint8_t FP8_E4M3_ONE = 0x38;
constexpr uint8_t FP8_E4M3_NEG_ONE = 0xB8;
constexpr uint8_t HIFLOAT8_ONE = 0x08;
constexpr uint8_t HIFLOAT8_NEG_ONE = 0x88;

static_assert(LATENT_DIM + ROPE_DIM * 2 + SCALE_COUNT * static_cast<int64_t>(sizeof(float)) ==
              PACKED_K_DIM,
              "Packed KV must contain 512 quant bytes, 64 FP16/BF16 RoPE values and 4 FP32 scales.");

struct TestCase {
    std::string name;
    uint32_t queryDtype;
    uint32_t keyDtype;
    int64_t batch;
    int64_t qSeq;
    int64_t heads;
    int64_t kvCapacity;
    int64_t sparseCount;
    int64_t sparseMode;
    std::string keyLayout = "BSND";
    int64_t blockSize = 0;
};

struct DeviceBuffer {
    void *ptr = nullptr;
    size_t bytes = 0;

    explicit DeviceBuffer(size_t size) : bytes(std::max<size_t>(size, 1))
    {
        MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    ~DeviceBuffer()
    {
        if (ptr != nullptr) {
            (void)aclrtFree(ptr);
        }
    }
};

struct HostInputs {
    std::vector<uint8_t> query;
    std::vector<uint8_t> packedKey;
    std::vector<int32_t> sparseIndices;
    std::vector<int32_t> actualSeqQ;
    std::vector<int32_t> actualSeqKv;
    std::vector<int32_t> blockTable;
};

uint32_t MixBits(uint32_t value)
{
    value ^= value >> 16;
    value *= 0x7FEB352DU;
    value ^= value >> 15;
    value *= 0x846CA68BU;
    return value ^ (value >> 16);
}

float SignedValue(uint32_t seed, float magnitude)
{
    const int32_t centered = static_cast<int32_t>(MixBits(seed) % 17U) - 8;
    return static_cast<float>(centered) * magnitude;
}

uint16_t FloatToBf16Bits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t roundBias = 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<uint16_t>((bits + roundBias) >> 16);
}

float Bf16BitsToFloat(uint16_t value)
{
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result = 0.0F;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

void StoreQueryType(uint8_t *dst, float value, uint32_t queryDtype)
{
    if (queryDtype == Mega::QSFA_DTYPE_BFLOAT16) {
        const uint16_t bits = FloatToBf16Bits(value);
        std::memcpy(dst, &bits, sizeof(bits));
    } else {
        const fp16_t encoded = static_cast<fp16_t>(value);
        std::memcpy(dst, &encoded, sizeof(encoded));
    }
}

float LoadQueryType(const uint8_t *src, uint32_t queryDtype)
{
    if (queryDtype == Mega::QSFA_DTYPE_BFLOAT16) {
        uint16_t bits = 0;
        std::memcpy(&bits, src, sizeof(bits));
        return Bf16BitsToFloat(bits);
    }
    fp16_t value;
    std::memcpy(&value, src, sizeof(value));
    return static_cast<float>(value);
}

float RoundToQueryType(float value, uint32_t queryDtype)
{
    uint8_t encoded[2];
    StoreQueryType(encoded, value, queryDtype);
    return LoadQueryType(encoded, queryDtype);
}

uint8_t EncodeKvValue(uint32_t keyDtype, uint32_t seed)
{
    if (keyDtype == Mega::QSFA_DTYPE_FLOAT8_E4M3FN) {
        return (MixBits(seed) & 1U) == 0U ? FP8_E4M3_NEG_ONE : FP8_E4M3_ONE;
    }
    if (keyDtype == Mega::QSFA_DTYPE_HIFLOAT8) {
        return (MixBits(seed) & 1U) == 0U ? HIFLOAT8_NEG_ONE : HIFLOAT8_ONE;
    }
    const int8_t value = static_cast<int8_t>(static_cast<int32_t>(MixBits(seed) % 7U) - 3);
    return static_cast<uint8_t>(value);
}

float DecodeKvValue(uint8_t bits, uint32_t keyDtype)
{
    if (keyDtype == Mega::QSFA_DTYPE_FLOAT8_E4M3FN) {
        return bits == FP8_E4M3_NEG_ONE ? -1.0F : 1.0F;
    }
    if (keyDtype == Mega::QSFA_DTYPE_HIFLOAT8) {
        return bits == HIFLOAT8_NEG_ONE ? -1.0F : 1.0F;
    }
    return static_cast<float>(static_cast<int8_t>(bits));
}

void CopyToDevice(DeviceBuffer &dst, const void *src, size_t bytes)
{
    MK_ASSERT(bytes <= dst.bytes);
    MK_ASSERT(ACL_ERROR_NONE ==
              aclrtMemcpy(dst.ptr, dst.bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}

uint32_t GetAiCoreNum()
{
    const char *env = std::getenv("QSFA_AICORE_NUM");
    if (env == nullptr) {
        return DEFAULT_AICORE_NUM;
    }
    const uint32_t value = static_cast<uint32_t>(std::stoul(env));
    if (value == 0) {
        throw std::runtime_error("QSFA_AICORE_NUM must be positive.");
    }
    return value;
}

size_t QueryOffset(const TestCase &testCase, int64_t batch, int64_t qToken,
                   int64_t head, int64_t dim)
{
    return static_cast<size_t>(
        (((batch * testCase.qSeq + qToken) * testCase.heads + head) * Q_DIM + dim)) * 2;
}

bool IsPa(const TestCase &testCase)
{
    return testCase.keyLayout == "PA_BSND";
}

int64_t MaxBlocksPerBatch(const TestCase &testCase)
{
    if (!IsPa(testCase)) {
        return 1;
    }
    if (testCase.blockSize <= 0 || testCase.kvCapacity % testCase.blockSize != 0) {
        throw std::runtime_error("PA_BSND test requires kvCapacity divisible by blockSize.");
    }
    return testCase.kvCapacity / testCase.blockSize;
}

size_t RawKeyRecordOffset(int64_t record)
{
    return static_cast<size_t>(record * PACKED_K_DIM);
}

size_t KeyRecordOffset(const TestCase &testCase, const HostInputs &inputs,
                       int64_t batch, int64_t token)
{
    if (!IsPa(testCase)) {
        return RawKeyRecordOffset(batch * testCase.kvCapacity + token);
    }

    const int64_t maxBlocks = MaxBlocksPerBatch(testCase);
    const int64_t logicalBlock = token / testCase.blockSize;
    const int64_t offsetInBlock = token % testCase.blockSize;
    const int64_t physicalBlock =
        inputs.blockTable[static_cast<size_t>(batch * maxBlocks + logicalBlock)];
    return RawKeyRecordOffset(physicalBlock * testCase.blockSize + offsetInBlock);
}

float ReadQuery(const TestCase &testCase, const HostInputs &inputs,
                int64_t batch, int64_t qToken, int64_t head, int64_t dim)
{
    return LoadQueryType(inputs.query.data() + QueryOffset(testCase, batch, qToken, head, dim),
                         testCase.queryDtype);
}

float ReadRope(const TestCase &testCase, const HostInputs &inputs,
               int64_t batch, int64_t token, int64_t dim)
{
    const size_t offset = KeyRecordOffset(testCase, inputs, batch, token) + LATENT_DIM +
                          static_cast<size_t>(dim) * 2;
    return LoadQueryType(inputs.packedKey.data() + offset, testCase.queryDtype);
}

float ReadScale(const TestCase &testCase, const HostInputs &inputs,
                int64_t batch, int64_t token, int64_t group)
{
    float value = 0.0F;
    const size_t offset = KeyRecordOffset(testCase, inputs, batch, token) + LATENT_DIM +
                          ROPE_DIM * 2 + static_cast<size_t>(group) * sizeof(float);
    std::memcpy(&value, inputs.packedKey.data() + offset, sizeof(value));
    return value;
}

float DequantToQueryType(const TestCase &testCase, const HostInputs &inputs,
                         int64_t batch, int64_t token, int64_t dim)
{
    const uint8_t bits =
        inputs.packedKey[KeyRecordOffset(testCase, inputs, batch, token) + dim];
    const float value = DecodeKvValue(bits, testCase.keyDtype) *
                        ReadScale(testCase, inputs, batch, token, dim / SCALE_GROUP);
    return RoundToQueryType(value, testCase.queryDtype);
}

HostInputs BuildHostInputs(const TestCase &testCase)
{
    HostInputs inputs;
    inputs.query.resize(static_cast<size_t>(testCase.batch * testCase.qSeq * testCase.heads * Q_DIM) * 2);
    inputs.packedKey.resize(
        static_cast<size_t>(testCase.batch * testCase.kvCapacity * KV_HEADS * PACKED_K_DIM), 0);
    inputs.sparseIndices.resize(
        static_cast<size_t>(testCase.batch * testCase.qSeq * KV_HEADS * testCase.sparseCount));
    inputs.actualSeqQ.assign(static_cast<size_t>(testCase.batch),
                             static_cast<int32_t>(testCase.qSeq));
    inputs.actualSeqKv.resize(static_cast<size_t>(testCase.batch));
    const int64_t maxBlocks = MaxBlocksPerBatch(testCase);
    if (IsPa(testCase)) {
        const int64_t physicalBlockCount = testCase.batch * maxBlocks;
        inputs.blockTable.resize(static_cast<size_t>(testCase.batch * maxBlocks));
        // A non-identity global physical-block permutation makes the test fail
        // if the device accidentally reads PA input as contiguous BSND.
        for (int64_t logicalBlock = 0; logicalBlock < physicalBlockCount; ++logicalBlock) {
            inputs.blockTable[static_cast<size_t>(logicalBlock)] =
                static_cast<int32_t>((logicalBlock * 5 + 3) % physicalBlockCount);
        }
    } else {
        inputs.blockTable.assign(static_cast<size_t>(testCase.batch), 0);
    }

    for (int64_t b = 0; b < testCase.batch; ++b) {
        inputs.actualSeqKv[static_cast<size_t>(b)] = static_cast<int32_t>(
            b == 0 ? testCase.kvCapacity : testCase.kvCapacity - 51);
        for (int64_t q = 0; q < testCase.qSeq; ++q) {
            for (int64_t h = 0; h < testCase.heads; ++h) {
                for (int64_t d = 0; d < Q_DIM; ++d) {
                    const uint32_t seed = static_cast<uint32_t>(
                        b * 100003 + q * 7919 + h * 1009 + d * 17 + 11);
                    StoreQueryType(inputs.query.data() + QueryOffset(testCase, b, q, h, d),
                                   SignedValue(seed, 0.03125F), testCase.queryDtype);
                }
            }
        }

        for (int64_t s = 0; s < testCase.kvCapacity; ++s) {
            // Fill physical storage order. PA golden reads these records through
            // blockTable, while BSND reads the same storage directly by batch.
            const size_t record = RawKeyRecordOffset(b * testCase.kvCapacity + s);
            for (int64_t d = 0; d < LATENT_DIM; ++d) {
                const uint32_t seed = static_cast<uint32_t>(b * 70001 + s * 257 + d * 13 + 23);
                inputs.packedKey[record + static_cast<size_t>(d)] =
                    EncodeKvValue(testCase.keyDtype, seed);
            }
            for (int64_t d = 0; d < ROPE_DIM; ++d) {
                const uint32_t seed = static_cast<uint32_t>(b * 90001 + s * 263 + d * 19 + 29);
                StoreQueryType(inputs.packedKey.data() + record + LATENT_DIM +
                                   static_cast<size_t>(d) * 2,
                               SignedValue(seed, 0.015625F), testCase.queryDtype);
            }
            for (int64_t g = 0; g < SCALE_COUNT; ++g) {
                const float scale = 0.03125F +
                    0.00390625F * static_cast<float>((s + g + b) % 4);
                std::memcpy(inputs.packedKey.data() + record + LATENT_DIM + ROPE_DIM * 2 +
                                static_cast<size_t>(g) * sizeof(float),
                            &scale, sizeof(scale));
            }
        }

        const int32_t validKv = inputs.actualSeqKv[static_cast<size_t>(b)];
        for (int64_t q = 0; q < testCase.qSeq; ++q) {
            for (int64_t i = 0; i < testCase.sparseCount; ++i) {
                const size_t sparseOffset = static_cast<size_t>(
                    (b * testCase.qSeq + q) * testCase.sparseCount + i);
                inputs.sparseIndices[sparseOffset] =
                    static_cast<int32_t>((i * 31 + q * 13 + b * 17) % validKv);
            }
        }
    }
    return inputs;
}

std::vector<float> BuildCpuGolden(const TestCase &testCase, const HostInputs &inputs)
{
    const size_t outputElements =
        static_cast<size_t>(testCase.batch * testCase.qSeq * testCase.heads * LATENT_DIM);
    std::vector<float> golden(outputElements, 0.0F);
    std::vector<float> scores(static_cast<size_t>(testCase.sparseCount));
    std::vector<float> probabilities(static_cast<size_t>(testCase.sparseCount));

    for (int64_t b = 0; b < testCase.batch; ++b) {
        for (int64_t q = 0; q < testCase.qSeq; ++q) {
          const int64_t effectiveSparseCount = testCase.sparseMode == 3
              ? std::max<int64_t>(0, std::min<int64_t>(
                    testCase.sparseCount,
                    inputs.actualSeqKv[static_cast<size_t>(b)] - testCase.qSeq + q + 1))
              : testCase.sparseCount;
          for (int64_t h = 0; h < testCase.heads; ++h) {
            float maxScore = -std::numeric_limits<float>::infinity();
            for (int64_t i = 0; i < effectiveSparseCount; ++i) {
                const int64_t token =
                    inputs.sparseIndices[static_cast<size_t>(
                        (b * testCase.qSeq + q) * testCase.sparseCount + i)];
                float dot = 0.0F;
                for (int64_t d = 0; d < LATENT_DIM; ++d) {
                    dot += ReadQuery(testCase, inputs, b, q, h, d) *
                           DequantToQueryType(testCase, inputs, b, token, d);
                }
                for (int64_t d = 0; d < ROPE_DIM; ++d) {
                    dot += ReadQuery(testCase, inputs, b, q, h, LATENT_DIM + d) *
                           ReadRope(testCase, inputs, b, token, d);
                }
                scores[static_cast<size_t>(i)] = dot * SOFTMAX_SCALE;
                maxScore = std::max(maxScore, scores[static_cast<size_t>(i)]);
            }

            float expSum = 0.0F;
            for (int64_t i = 0; i < effectiveSparseCount; ++i) {
                probabilities[static_cast<size_t>(i)] =
                    std::exp(scores[static_cast<size_t>(i)] - maxScore);
                expSum += probabilities[static_cast<size_t>(i)];
            }
            for (int64_t i = 0; i < effectiveSparseCount; ++i) {
                probabilities[static_cast<size_t>(i)] = RoundToQueryType(
                    probabilities[static_cast<size_t>(i)] / expSum, testCase.queryDtype);
            }

            for (int64_t d = 0; d < LATENT_DIM; ++d) {
                float value = 0.0F;
                for (int64_t i = 0; i < effectiveSparseCount; ++i) {
                    const int64_t token =
                        inputs.sparseIndices[static_cast<size_t>(
                            (b * testCase.qSeq + q) * testCase.sparseCount + i)];
                    value += probabilities[static_cast<size_t>(i)] *
                             DequantToQueryType(testCase, inputs, b, token, d);
                }
                const size_t out =
                    static_cast<size_t>(
                        (((b * testCase.qSeq + q) * testCase.heads + h) * LATENT_DIM + d));
                golden[out] = RoundToQueryType(value, testCase.queryDtype);
            }
          }
        }
    }
    return golden;
}

bool CheckOutput(const TestCase &testCase, const std::vector<uint8_t> &actual,
                 const std::vector<float> &expected)
{
    const float rtol = testCase.queryDtype == Mega::QSFA_DTYPE_BFLOAT16
        ? 0.0078125F : 0.005F;
    const float atol = testCase.queryDtype == Mega::QSFA_DTYPE_BFLOAT16
        ? 0.0001F : 0.000025F;
    constexpr double REQUIRED_PASS_RATE = 0.995;

    size_t mismatch = 0;
    size_t nonFinite = 0;
    float maxAbsError = 0.0F;
    float maxRelError = 0.0F;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float got = LoadQueryType(actual.data() + i * 2, testCase.queryDtype);
        const float want = expected[i];
        if (!std::isfinite(got)) {
            ++nonFinite;
            ++mismatch;
            continue;
        }
        const float absError = std::abs(got - want);
        const float relError = absError / std::max(std::abs(want), 1.0e-6F);
        maxAbsError = std::max(maxAbsError, absError);
        maxRelError = std::max(maxRelError, relError);
        if (absError > atol + rtol * std::abs(want)) {
            if (mismatch < 12) {
                const size_t d = i % static_cast<size_t>(LATENT_DIM);
                const size_t headLinear = i / static_cast<size_t>(LATENT_DIM);
                const size_t tokenLinear = headLinear / static_cast<size_t>(testCase.heads);
                std::cerr << "[" << testCase.name << "] mismatch b="
                          << tokenLinear / static_cast<size_t>(testCase.qSeq)
                          << ", q=" << tokenLinear % static_cast<size_t>(testCase.qSeq)
                          << ", h=" << headLinear % static_cast<size_t>(testCase.heads)
                          << ", d=" << d << ": actual=" << got
                          << ", expected=" << want << ", abs=" << absError
                          << ", rel=" << relError << std::endl;
            }
            ++mismatch;
        }
    }

    const double passRate = 1.0 - static_cast<double>(mismatch) / expected.size();
    std::cout << "[" << testCase.name << "] elements=" << expected.size()
              << ", mismatches=" << mismatch << ", non_finite=" << nonFinite
              << ", pass_rate=" << passRate * 100.0 << "%"
              << ", max_abs_error=" << maxAbsError << std::endl;
    return nonFinite == 0 && passRate >= REQUIRED_PASS_RATE;
}

mk::DType GetQueryGraphDtype(const TestCase &testCase)
{
    return testCase.queryDtype == Mega::QSFA_DTYPE_BFLOAT16
        ? mk::DType::BF16 : mk::DType::FP16;
}

bool RunDecodeArch35Case(const TestCase &testCase, aclrtStream stream, uint32_t aiCoreNum)
{
    using namespace mk;

    std::cout << "\n========== " << testCase.name << " ==========" << std::endl;
    HostInputs host = BuildHostInputs(testCase);
    const std::vector<float> golden = BuildCpuGolden(testCase, host);

    DeviceBuffer query(host.query.size());
    DeviceBuffer key(host.packedKey.size());
    DeviceBuffer sparse(host.sparseIndices.size() * sizeof(int32_t));
    DeviceBuffer actualQ(host.actualSeqQ.size() * sizeof(int32_t));
    DeviceBuffer actualKv(host.actualSeqKv.size() * sizeof(int32_t));
    DeviceBuffer blockTable(host.blockTable.size() * sizeof(int32_t));
    DeviceBuffer reservedScale(1);
    DeviceBuffer workspace(1);
    DeviceBuffer outputDimShape(static_cast<size_t>(LATENT_DIM));

    CopyToDevice(query, host.query.data(), host.query.size());
    CopyToDevice(key, host.packedKey.data(), host.packedKey.size());
    CopyToDevice(sparse, host.sparseIndices.data(), host.sparseIndices.size() * sizeof(int32_t));
    CopyToDevice(actualQ, host.actualSeqQ.data(), host.actualSeqQ.size() * sizeof(int32_t));
    CopyToDevice(actualKv, host.actualSeqKv.data(), host.actualSeqKv.size() * sizeof(int32_t));
    CopyToDevice(blockTable, host.blockTable.data(), host.blockTable.size() * sizeof(int32_t));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemset(reservedScale.ptr, 1, 0, 1));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemset(workspace.ptr, 1, 0, 1));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemset(outputDimShape.ptr, outputDimShape.bytes, 0,
                                            outputDimShape.bytes));

    GraphBuilder graphBuilder;
    GraphTensor queryTensor = graphBuilder
        .tensor("query", {testCase.batch, testCase.qSeq, testCase.heads, Q_DIM},
                GetQueryGraphDtype(testCase))
        .pool(MemoryPool::External).addr(query.ptr);
    const int64_t maxBlocks = MaxBlocksPerBatch(testCase);
    const int64_t physicalBlockCount = IsPa(testCase)
        ? testCase.batch * maxBlocks : testCase.batch;
    const std::vector<int64_t> keyShape = IsPa(testCase)
        ? std::vector<int64_t>{physicalBlockCount, testCase.blockSize, KV_HEADS, PACKED_K_DIM}
        : std::vector<int64_t>{testCase.batch, testCase.kvCapacity, KV_HEADS, PACKED_K_DIM};
    GraphTensor keyTensor = graphBuilder
        .tensor("key", keyShape, DType::I8)
        .pool(MemoryPool::External).addr(key.ptr);
    GraphTensor valueTensor = graphBuilder
        .tensor("value", keyShape, DType::I8)
        .pool(MemoryPool::External).addr(key.ptr);
    GraphTensor sparseTensor = graphBuilder
        .tensor("sparse_indices", {testCase.batch, testCase.qSeq, KV_HEADS, testCase.sparseCount}, DType::I32)
        .pool(MemoryPool::External).addr(sparse.ptr);
    GraphTensor blockTableTensor = graphBuilder.tensor(
        "block_table", {testCase.batch, maxBlocks}, DType::I32)
        .pool(MemoryPool::External).addr(blockTable.ptr);
    GraphTensor actualQTensor = graphBuilder.tensor("actual_seq_lengths_query", {testCase.batch}, DType::I32)
        .pool(MemoryPool::External).addr(actualQ.ptr);
    GraphTensor actualKvTensor = graphBuilder.tensor("actual_seq_lengths_kv", {testCase.batch}, DType::I32)
        .pool(MemoryPool::External).addr(actualKv.ptr);

    OpAttributes attrs;
    attrs.items["layout_query"] = std::string("BSND");
    attrs.items["layout_kv"] = testCase.keyLayout;
    attrs.items["scale_value"] = static_cast<double>(SOFTMAX_SCALE);
    attrs.items["sparse_mode"] = testCase.sparseMode;
    attrs.items["query_dtype"] = static_cast<int64_t>(testCase.queryDtype);
    attrs.items["key_dtype"] = static_cast<int64_t>(testCase.keyDtype);
    attrs.items["output_dtype"] = static_cast<int64_t>(testCase.queryDtype);
    attrs.items["is_ascend_950"] = static_cast<int64_t>(1);
    attrs.items["attention_mode"] = static_cast<int64_t>(2);
    attrs.items["key_quant_mode"] = static_cast<int64_t>(2);
    attrs.items["value_quant_mode"] = static_cast<int64_t>(2);
    attrs.items["quant_scale_repo_mode"] = static_cast<int64_t>(1);
    attrs.items["tile_size"] = static_cast<int64_t>(128);
    attrs.items["rope_head_dim"] = static_cast<int64_t>(64);
    attrs.items["sparse_block_size"] = static_cast<int64_t>(1);

    auto result = ops::kv_quant_sparse_flash_attention(
        attrs, queryTensor, keyTensor, valueTensor, sparseTensor, blockTableTensor,
        actualQTensor, actualKvTensor);

    OpGraph graph = graphBuilder.buildOpGraph();
    LaunchPlanner planner;
    CompileOptions options;
    const char *megaKernelHome = std::getenv("MEGA_KERNEL_HOME");
    options.mega_kernel_home = megaKernelHome == nullptr ? "" : megaKernelHome;
    auto plan = planner.buildLaunchPlan<callbacks::PrintCtx>(graph, options);

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.updateTensorAddress("query", query.ptr);
    bufferManager.updateTensorAddress("key", key.ptr);
    bufferManager.updateTensorAddress("value", key.ptr);
    bufferManager.updateTensorAddress("sparse_indices", sparse.ptr);
    bufferManager.updateTensorAddress("block_table", blockTable.ptr);
    bufferManager.updateTensorAddress("actual_seq_lengths_query", actualQ.ptr);
    bufferManager.updateTensorAddress("actual_seq_lengths_kv", actualKv.ptr);
    bufferManager.bindOpHandles();

    const std::string callbackPath = options.mega_kernel_home + "/libprint_callback.so";
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(), aiCoreNum, 1, stream,
        callbackPath.c_str(), plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stream));

    std::vector<uint8_t> actual(golden.size() * 2);
    bufferManager.copyFromTensor(actual.data(), result.id());
    return CheckOutput(testCase, actual, golden);
}

std::vector<TestCase> GetTestCases()
{
    return {
        //std::string name; queryDtype; keyDtype; 
        // batch; qSeq; heads; kvCapacity; sparseCount; sparseMode;  keyLayout =BNSD; blockSize = 0;

        // Preserve the original scheduling/addressing coverage.
        {"fp16_int8_schedule", Mega::QSFA_DTYPE_FLOAT16, Mega::QSFA_DTYPE_INT8,
         2, 1, 128, 384, 256, 0},
        // Target verification: S1 tiles have distinct Q/sparse addresses and causal limits.
        {"fp16_int8_target_verify_s1_3", Mega::QSFA_DTYPE_FLOAT16, Mega::QSFA_DTYPE_INT8,
         1, 3, 128, 256, 256, 3},
        // Small cases cover the remaining runtime dtype dispatch branches.
        {"bf16_int8", Mega::QSFA_DTYPE_BFLOAT16, Mega::QSFA_DTYPE_INT8,
         1, 1, 1, 256, 256, 0},
        {"fp16_fp8_e4m3fn", Mega::QSFA_DTYPE_FLOAT16, Mega::QSFA_DTYPE_FLOAT8_E4M3FN,
         1, 1, 1, 256, 256, 0},
        {"bf16_fp8_e4m3fn", Mega::QSFA_DTYPE_BFLOAT16, Mega::QSFA_DTYPE_FLOAT8_E4M3FN,
         1, 1, 1, 256, 256, 0},
        // Host tiling requires sparse_count == 2048 for HiFloat8.
        {"fp16_hifloat8", Mega::QSFA_DTYPE_FLOAT16, Mega::QSFA_DTYPE_HIFLOAT8,
         1, 1, 1, 2048, 2048, 0},
        {"bf16_hifloat8", Mega::QSFA_DTYPE_BFLOAT16, Mega::QSFA_DTYPE_HIFLOAT8,
         1, 1, 1, 2048, 2048, 0},
        // PA_BSND: non-contiguous global physical blocks cover batch-row,
        // S1-token and 64-head tile address mapping.
        {"fp16_int8_pa_bsnd", Mega::QSFA_DTYPE_FLOAT16, Mega::QSFA_DTYPE_FLOAT8_E4M3FN,
         16, 3, 128, 256, 128, 3, "PA_BSND", 32},
    };
}

} // namespace

int main(int argc, char *argv[])
{
    const std::vector<TestCase> testCases = GetTestCases();
    // caseIndex可选0-7，分别对应GetTestCases中的8种测试情况
    size_t caseIndex = 7;
    const char *deviceIdEnv = std::getenv("DEVICE_ID");
    const int32_t deviceId = deviceIdEnv == nullptr ? 0 : std::stoi(deviceIdEnv);

    aclrtStream stream = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stream));

    const uint32_t aiCoreNum = GetAiCoreNum();
    // Run exactly one dtype combination per process to avoid reusing a
    // specialization compiled for a different logical packed-K dtype.
    const TestCase &testCase = testCases[caseIndex];
    std::cout << "Selected test case [" << caseIndex << "]: "
              << testCase.name << std::endl;
    const bool pass = RunDecodeArch35Case(testCase, stream, aiCoreNum);

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stream));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    std::cout << "\nKvQuantSparseFlashAttention decode/arch35 dtype tests: "
              << (pass ? "PASS" : "FAIL") << std::endl;
    return pass ? 0 : 1;
}
