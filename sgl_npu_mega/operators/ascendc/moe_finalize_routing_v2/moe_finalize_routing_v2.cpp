#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

namespace mk::operators {

using namespace blade;
struct MoeFinalizeRoutingV2OpArgs;
}

#include "register_moe_finalize_routing_v2.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <random>

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

int main() {
    using namespace blade;
    static const int64_t WORKSPACE_SIZE_V2 = 16 * 1024 * 1024;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t numTokens = 8;
#ifdef ENABLE_PLATFORM_A5
    // Exercise the optimized GLM decode path: generic BF16 CutH, FP32 routing
    // weights, and fewer tokens than AI cores so N x H parallelism is enabled.
    int64_t k = 8;
    int64_t hiddenSize = 6144;
#else
    int64_t k = 2;
    int64_t hiddenSize = 128;
#endif
    int64_t numExperts = 4;
    int64_t expandedLen = numTokens * k;

#ifdef ENABLE_PLATFORM_A3
    GraphTensor expanded_x = gb.tensor("expanded_x", {numExperts, expandedLen, hiddenSize}, DType::BF16).pool(MemoryPool::Recyclable);
#else
    GraphTensor expanded_x = gb.tensor("expanded_x", {expandedLen, hiddenSize}, DType::BF16).pool(MemoryPool::Recyclable);
#endif
    GraphTensor expanded_rowx = gb.tensor("expanded_row_idx", {expandedLen}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor skip1 = gb.tensor("skip1", {numTokens, hiddenSize}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor skip2 = gb.tensor("skip2", {numTokens, hiddenSize}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor bias = gb.tensor("bias", {numExperts, hiddenSize}, DType::BF16).pool(MemoryPool::Recyclable);
#ifdef ENABLE_PLATFORM_A5
    GraphTensor scales = gb.tensor("scales", {numTokens, k}, DType::F32).pool(MemoryPool::Recyclable);
#else
    GraphTensor scales = gb.tensor("scales", {expandedLen}, DType::BF16).pool(MemoryPool::Recyclable);
#endif
    GraphTensor expertx = gb.tensor("expert_idx", {numTokens, k}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor userWS = gb.tensor("userWS", {WORKSPACE_SIZE_V2 / 4}, DType::I32).pool(MemoryPool::Recyclable);

    OpAttributes mfrv2Attrs;
#ifdef ENABLE_PLATFORM_A5
    mfrv2Attrs.items["skip2_is_null"] = static_cast<int64_t>(1);
    mfrv2Attrs.items["bias_is_null"] = static_cast<int64_t>(1);
#else
    mfrv2Attrs.items["skip2_is_null"] = static_cast<int64_t>(0);
    mfrv2Attrs.items["bias_is_null"] = static_cast<int64_t>(0);
#endif

    auto op_result = gb.addOpWithShapeInfer("moe_finalize_routing_v2", "mfrv2",
        {expanded_x.id(), expanded_rowx.id(), skip1.id(), skip2.id(), bias.id(), scales.id(), expertx.id(), userWS.id()}, mfrv2Attrs);
    // y_id comes from op_result.output(0)

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

#ifdef ENABLE_PLATFORM_A3
    std::vector<bfloat16> hostExpandedX(numExperts * expandedLen * hiddenSize);
#else
    std::vector<bfloat16> hostExpandedX(expandedLen * hiddenSize);
#endif
    std::vector<int32_t> hostExpandedRowIdx(expandedLen);
    std::vector<bfloat16> hostSkip1(numTokens * hiddenSize);
    std::vector<bfloat16> hostSkip2(numTokens * hiddenSize);
    std::vector<bfloat16> hostBias(numExperts * hiddenSize);
    std::vector<bfloat16> hostScalesBf16(expandedLen);
    std::vector<float> hostScalesF32(expandedLen);
    std::vector<int32_t> hostExpertIdx(expandedLen);
    std::vector<bfloat16> hostY(numTokens * hiddenSize);

    // void *workspacePtr;
    // PK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&workspacePtr, WORKSPACE_SIZE_V2, ACL_MEM_MALLOC_HUGE_FIRST));

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (size_t i = 0; i < hostExpandedX.size(); i++) {
        hostExpandedX[i] = bfloat16(dist(rng));
    }
    for (size_t i = 0; i < hostSkip1.size(); i++) {
        hostSkip1[i] = bfloat16(dist(rng));
    }
    for (size_t i = 0; i < hostSkip2.size(); i++) {
        hostSkip2[i] = bfloat16(dist(rng));
    }
    for (size_t i = 0; i < hostBias.size(); i++) {
        hostBias[i] = bfloat16(dist(rng));
    }

    std::vector<float> scalesF(expandedLen);
    std::vector<int32_t> expertIds(expandedLen);
    for (int64_t n = 0; n < numTokens; n++) {
        for (int64_t ki = 0; ki < k; ki++) {
            float sv = dist(rng) * 0.5f + 0.5f;
            int64_t idx = n * k + ki;
#ifdef ENABLE_PLATFORM_A5
            hostScalesF32[idx] = sv;
            scalesF[idx] = hostScalesF32[idx];
#else
            hostScalesBf16[idx] = bfloat16(sv);
            // The kernel consumes the quantized BF16 value, so the reference
            // must not use the pre-quantization FP32 random value.
            scalesF[idx] = static_cast<float>(hostScalesBf16[idx]);
#endif
            expertIds[idx] = static_cast<int32_t>(idx % numExperts);
            hostExpertIdx[idx] = expertIds[idx];
        }
    }

    // expandedSrcToDstRow layout: column-major [K, totalRowNum]
    // expandedSrcToDstRow[ki * numTokens + n] = expanded row index for token n, expert ki
    std::vector<int32_t> srcToDstRow(k * numTokens);
    for (int64_t n = 0; n < numTokens; n++) {
        for (int64_t ki = 0; ki < k; ki++) {
            srcToDstRow[ki * numTokens + n] = static_cast<int32_t>(n * k + ki);
        }
    }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("expanded_x", hostExpandedX.data());
    bufferManager.copyToTensor("expanded_row_idx", srcToDstRow.data());
    bufferManager.copyToTensor("skip1", hostSkip1.data());
    bufferManager.copyToTensor("skip2", hostSkip2.data());
    bufferManager.copyToTensor("bias", hostBias.data());
#ifdef ENABLE_PLATFORM_A5
    bufferManager.copyToTensor("scales", hostScalesF32.data());
#else
    bufferManager.copyToTensor("scales", hostScalesBf16.data());
#endif
    bufferManager.copyToTensor("expert_idx", hostExpertIdx.data());
    // bufferManager.updateTensorAddress("userWS", (void *)workspacePtr);
    bufferManager.bindOpHandles();

    PK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                                                24, 1, stm,
                                                compileOpts.mega_kernel_home + "/libprint_callback.so",
                                                plan.serializedCbCtx.data(), plan.serializedCbCtx.size()));

    PK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

    bufferManager.copyFromTensor(hostY.data(), op_result.output(0));

    std::vector<float> hostY_expected(numTokens * hiddenSize, 0.0f);

    for (int64_t token = 0; token < numTokens; token++) {
        for (int64_t h = 0; h < hiddenSize; h++) {
            hostY_expected[token * hiddenSize + h] = static_cast<float>(hostSkip1[token * hiddenSize + h]);
#ifndef ENABLE_PLATFORM_A5
            hostY_expected[token * hiddenSize + h] += static_cast<float>(hostSkip2[token * hiddenSize + h]);
#endif
        }
        for (int64_t ki = 0; ki < k; ki++) {
            int64_t expandedRow = srcToDstRow[ki * numTokens + token];
            int64_t srcIdx = token * k + ki;
            float scale = scalesF[srcIdx];
            int32_t expert_id = expertIds[srcIdx];
            for (int64_t h = 0; h < hiddenSize; h++) {
                // Kernel treats expanded_x as 2D [expandedLen, hiddenSize] in memory,
                // reading from the beginning of the buffer (expert 0's area).
                float expanded_val = static_cast<float>(hostExpandedX[expandedRow * hiddenSize + h]);
                float routed_val = expanded_val;
#ifndef ENABLE_PLATFORM_A5
                routed_val += static_cast<float>(hostBias[expert_id * hiddenSize + h]);
#endif
                hostY_expected[token * hiddenSize + h] += scale * routed_val;
            }
        }
    }

    int err_cnt = 0;
    int nan_inf_cnt = 0;
    float max_abs_err = 0.0f;
    float max_rel_err = 0.0f;
    double dot = 0.0;
    double actual_norm = 0.0;
    double expected_norm = 0.0;
    const float rtol = 1e-2f;
    const float atol = 1e-2f;

    for (int64_t i = 0; i < numTokens * hiddenSize; i++) {
        float actual = static_cast<float>(hostY[i]);
        // The kernel output is BF16. Round the FP32 golden result to the same
        // output dtype before measuring the kernel error.
        float expected = static_cast<float>(bfloat16(hostY_expected[i]));

        if (std::isnan(actual) || std::isinf(actual)) {
            if (nan_inf_cnt < 5) {
                std::cout << "At " << i << " Invalid value: " << actual << std::endl;
            }
            nan_inf_cnt++;
            if (nan_inf_cnt > 10) break;
            continue;
        }

        float abs_err = std::abs(actual - expected);
        float rel_err = (std::abs(expected) > 1e-6f) ? abs_err / std::abs(expected) : abs_err;
        max_abs_err = std::max(max_abs_err, abs_err);
        max_rel_err = std::max(max_rel_err, rel_err);
        dot += static_cast<double>(actual) * expected;
        actual_norm += static_cast<double>(actual) * actual;
        expected_norm += static_cast<double>(expected) * expected;

        if (abs_err > atol && rel_err > rtol) {
            if (err_cnt < 5) {
                std::cout << "At " << i << " expected=" << expected
                          << ", actual=" << actual
                          << ", abs_err=" << abs_err
                          << ", rel_err=" << rel_err << std::endl;
            }
            err_cnt++;
        }
    }

    std::cout << "=== MoeFinalizeRoutingV2 Test Results ===" << std::endl;
    std::cout << "Shape: numTokens=" << numTokens << ", k=" << k << ", hiddenSize=" << hiddenSize << std::endl;
    std::cout << "Max absolute error: " << max_abs_err << std::endl;
    std::cout << "Max relative error: " << max_rel_err << std::endl;
    double cosine_similarity = dot / (std::sqrt(actual_norm) * std::sqrt(expected_norm) + 1e-30);
    std::cout << "Cosine similarity: " << cosine_similarity << std::endl;
    if (!nan_inf_cnt && !err_cnt) {
        std::cout << "Accuracy verification passed!" << std::endl;
    } else if (nan_inf_cnt) {
        std::cout << "Failed: " << nan_inf_cnt << " NaN/Inf values" << std::endl;
    } else {
        std::cout << "Accuracy failed: " << err_cnt << " values out of tolerance" << std::endl;
    }

    // PK_ASSERT(ACL_ERROR_NONE == aclrtFree(workspacePtr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    PK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return (nan_inf_cnt || err_cnt) ? 1 : 0;
}
