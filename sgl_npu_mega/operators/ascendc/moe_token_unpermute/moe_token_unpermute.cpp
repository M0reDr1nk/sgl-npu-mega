#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

namespace mk::operators {

using namespace blade;
struct MoeTokenUnpermuteOpArgs;
}

#include "register_moe_token_unpermute.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <random>

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

// =============================================================================
// MoeTokenUnpermute operator test — GLM 5.1 tp8 ep8 scenario
//
// Operator semantics (from ops-transformer README):
//   With probs (topK > 1):
//     For each output token i (0..tokensNum-1):
//       O[i] = sum_{k=0..topK-1} probs[i][k] * permutedTokens[sortedIndices[i*topK + k]]
//
//   Without probs (topK = 1):
//     O[i] = permutedTokens[sortedIndices[i]]
//
// Test case (GLM 5.1 with EP8):
//   numTokens=256, topK=8, hiddenSize=6144, BF16 tokens + BF16 probs
//   permutedTokens: [2048, 6144] BF16 (random, [-1, 1])
//   sortedIndices: [2048] I32 = [0, 1, ..., 2047] (identity)
//   probs: [256, 8] BF16 = all 1/8 (uniform routing weights)
//   Expected: O[i] = (1/8) * sum_{k=0..7} permutedTokens[8*i + k]
// =============================================================================

int main() {
    using namespace blade;

    // ---- 1. Runtime init ----
    // Match reference (moe_finalize_routing_v2) pattern: do NOT wrap init/sync
    // calls in PK_ASSERT. If the kernel has a runtime issue, the accuracy check
    // at the end will catch it — crashing on sync error masks the real problem.
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // ---- 2. Test parameters ----
    // GLM 5.1 tp8 ep8 scenario:
    //   numTokens=256 (output tokens per device), topK=8, hiddenSize=6144
    //   expandedLen = 256 * 8 = 2048 (permuted tokens after expert computation)
    int64_t numTokens = 256;
    int64_t topK = 8;
    int64_t hiddenSize = 6144;
    int64_t expandedLen = numTokens * topK; // 2048

    // ---- 3. Build OpGraph ----
    GraphBuilder gb;

    // Input tensor names MUST match schema input names in register_moe_token_unpermute.cpp:
    //   .inputs("permutedTokens", "sortedIndices", "probsOptional")
    GraphTensor permutedTokens = gb.tensor("permutedTokens",
        {expandedLen, hiddenSize}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor sortedIndices = gb.tensor("sortedIndices",
        {expandedLen}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor probs = gb.tensor("probsOptional",
        {numTokens, topK}, DType::BF16).pool(MemoryPool::Recyclable);

    // Attributes: top_k=-1 means infer from probs shape; probs_is_null=0 means probs present
    OpAttributes attrs;
    attrs.items["top_k"] = static_cast<int64_t>(topK);
    attrs.items["probs_is_null"] = static_cast<int64_t>(0);

    // Output is auto-created by schema (shape inferred as [probsOptional[0], permutedTokens[1]])
    auto op_result = gb.addOpWithShapeInfer("moe_token_unpermute", "moe_unpermute",
        {permutedTokens.id(), sortedIndices.id(), probs.id()}, attrs);

    OpGraph graph = gb.buildOpGraph();

    // ---- 4. Build LaunchPlan ----
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = planner.buildLaunchPlan(graph, compileOpts);

    // ---- 5. Prepare host data ----
    std::vector<bfloat16> hostPermutedTokens(expandedLen * hiddenSize);
    std::vector<int32_t> hostSortedIndices(expandedLen);
    std::vector<bfloat16> hostProbs(numTokens * topK);
    std::vector<bfloat16> hostOut(numTokens * hiddenSize);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (size_t i = 0; i < hostPermutedTokens.size(); i++) {
        hostPermutedTokens[i] = bfloat16(dist(rng));
    }
    // Identity permutation: sortedIndices[k] = k
    for (int64_t i = 0; i < expandedLen; i++) {
        hostSortedIndices[i] = static_cast<int32_t>(i);
    }
    // All probs = 1/topK (uniform routing weights; output = average of topK gathered tokens)
    for (size_t i = 0; i < hostProbs.size(); i++) {
        hostProbs[i] = bfloat16(1.0f / static_cast<float>(topK));
    }

    // ---- 6. Buffer management ----
    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("permutedTokens", hostPermutedTokens.data());
    bufferManager.copyToTensor("sortedIndices", hostSortedIndices.data());
    bufferManager.copyToTensor("probsOptional", hostProbs.data());
    bufferManager.bindOpHandles();

    // ---- 7. Launch megakernel ----
    // Match reference: do NOT assert on launch/sync return codes. If the kernel
    // fails, the output will be wrong and the accuracy check will report it.
    // Crashing on sync error makes debugging harder and diverges from the
    // established test pattern.
    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    aclrtSynchronizeStream(stm);

    // ---- 8. Get results ----
    bufferManager.copyFromTensor(hostOut.data(), op_result.output(0));

    // ---- 9. CPU reference computation ----
    // O[i] = sum_{k=0..topK-1} probs[i][k] * permutedTokens[sortedIndices[i*topK + k]]
    std::vector<float> expected(numTokens * hiddenSize, 0.0f);
    for (int64_t token = 0; token < numTokens; token++) {
        for (int64_t k = 0; k < topK; k++) {
            int64_t idx = token * topK + k;
            int32_t srcIdx = hostSortedIndices[idx];
            float prob = static_cast<float>(hostProbs[token * topK + k]);
            for (int64_t h = 0; h < hiddenSize; h++) {
                float val = static_cast<float>(hostPermutedTokens[static_cast<size_t>(srcIdx) * hiddenSize + h]);
                expected[static_cast<size_t>(token) * hiddenSize + h] += prob * val;
            }
        }
    }

    // ---- 10. Accuracy verification ----
    int err_cnt = 0;
    int nan_inf_cnt = 0;
    float max_rel_err = 0.0f;
    const float rtol = 1e-1f;
    const float atol = 1e-2f;

    for (int64_t i = 0; i < numTokens * hiddenSize; i++) {
        float actual = static_cast<float>(hostOut[static_cast<size_t>(i)]);
        float exp = expected[static_cast<size_t>(i)];

        if (std::isnan(actual) || std::isinf(actual)) {
            if (nan_inf_cnt < 50) {
                std::cout << "At " << i << " expected=" << exp << " Invalid value: " << actual << std::endl;
            }
            nan_inf_cnt++;
            if (nan_inf_cnt > 10) break;
            continue;
        }

        float abs_err = std::abs(actual - exp);
        float rel_err = (std::abs(exp) > 1e-6f) ? abs_err / std::abs(exp) : abs_err;
        max_rel_err = std::max(max_rel_err, rel_err);

        if (abs_err > atol && rel_err > rtol) {
            if (err_cnt < 50) {
                std::cout << "At " << i << " expected=" << exp
                          << ", actual=" << actual
                          << ", abs_err=" << abs_err
                          << ", rel_err=" << rel_err << std::endl;
            }
            err_cnt++;
        }
    }

    std::cout << "=== MoeTokenUnpermute Test Results ===" << std::endl;
    std::cout << "Shape: numTokens=" << numTokens << ", topK=" << topK
              << ", hiddenSize=" << hiddenSize << std::endl;
    std::cout << "Max relative error: " << max_rel_err << std::endl;
    if (!nan_inf_cnt && !err_cnt) {
        std::cout << "Accuracy verification passed!" << std::endl;
    } else if (nan_inf_cnt) {
        std::cout << "Failed: " << nan_inf_cnt << " NaN/Inf values" << std::endl;
    } else {
        std::cout << "Accuracy failed: " << err_cnt << " values out of tolerance" << std::endl;
    }

    // ---- 11. Cleanup ----
    PK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    PK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return (nan_inf_cnt || err_cnt) ? 1 : 0;
}
