#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "register_moe_compute_expert_tokens.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

static int runMoeComputeExpertTokensTest(
    int64_t numTokens, int64_t numExperts, int64_t k,
    aclrtStream stream, int deviceId)
{
    using namespace blade;

    std::cout << "\n=== MoeComputeExpertTokens Test: numTokens=" << numTokens
              << " numExperts=" << numExperts << " k=" << k << " ===" << std::endl;

    int64_t sortedExpertLen = numTokens * k;

    GraphBuilder gb;

    GraphTensor sorted_experts = gb.tensor("sortedExperts", {sortedExpertLen}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor num_expert = gb.tensor("numExpert", {numExperts}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor workspace = gb.tensor("workspace", {16 * 1024 * 1024 / 4}, DType::I32).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["num_experts"] = std::vector<int64_t>{numExperts};
    attrs.items["k"] = std::vector<int64_t>{k};
    attrs.items["tile_count"] = std::vector<int64_t>{24};

    auto op_result = gb.addOpWithShapeInfer("moe_compute_expert_tokens", "moe_cet",
        {sorted_experts.id(), num_expert.id(), workspace.id()}, attrs);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    // Generate sortedExperts: tokens are sorted by expert assignment.
    // When sortedExpertLen >= numExperts, each expert gets sortedExpertLen/numExperts consecutive entries.
    // When sortedExpertLen < numExperts (e.g. batchSize=1), distribute entries round-robin so each
    // entry goes to a distinct expert, and remaining experts get 0 entries.
    std::vector<int32_t> hostSortedExperts(sortedExpertLen);
    if (sortedExpertLen >= numExperts) {
        for (int64_t i = 0; i < sortedExpertLen; i++) {
            hostSortedExperts[i] = static_cast<int32_t>(i / (sortedExpertLen / numExperts));
        }
    } else {
        for (int64_t i = 0; i < sortedExpertLen; i++) {
            hostSortedExperts[i] = static_cast<int32_t>(i);
        }
    }

    // Compute expected prefix sum output
    std::vector<int32_t> expectedOut(numExperts, 0);
    int32_t prefixSum = 0;
    for (int64_t e = 0; e < numExperts; e++) {
        int32_t count = 0;
        for (int64_t i = 0; i < sortedExpertLen; i++) {
            if (hostSortedExperts[i] == static_cast<int32_t>(e)) {
                count++;
            }
        }
        prefixSum += count;
        expectedOut[e] = prefixSum;
    }

    std::vector<int32_t> hostOut(numExperts, 0);
    std::vector<int32_t> hostNumExpert(numExperts, 0);
    std::vector<int32_t> hostWorkspace(16 * 1024 * 1024 / 4, 0);

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("sortedExperts", hostSortedExperts.data());
    bufferManager.copyToTensor("numExpert", hostNumExpert.data());
    bufferManager.copyToTensor("workspace", hostWorkspace.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stream,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true);

    aclrtSynchronizeStream(stream);

    bufferManager.copyFromTensor(hostOut.data(), op_result.output(0));

    std::cout << "Expected output (prefix sum):" << std::endl;
    for (int64_t e = 0; e < numExperts; e++) {
        std::cout << "  expert[" << e << "] = " << expectedOut[e] << std::endl;
    }

    std::cout << "Actual output:" << std::endl;
    for (int64_t e = 0; e < numExperts; e++) {
        std::cout << "  expert[" << e << "] = " << hostOut[e] << std::endl;
    }

    int err_cnt = 0;
    for (int64_t e = 0; e < numExperts; e++) {
        if (hostOut[e] != expectedOut[e]) {
            std::cout << "MISMATCH at expert " << e << ": expected=" << expectedOut[e]
                      << " actual=" << hostOut[e] << std::endl;
            err_cnt++;
        }
    }

    if (err_cnt == 0) {
        std::cout << "Accuracy verification passed!" << std::endl;
    } else {
        std::cout << "Accuracy failed: " << err_cnt << " experts out of tolerance" << std::endl;
    }

    return err_cnt;
}

int main() {
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    int totalErrors = 0;

    // Test 1: original small-scale case
    totalErrors += runMoeComputeExpertTokensTest(64, 8, 2, stm, deviceId);

    // Test 2: 128 experts, top-8 routing (keeps 8 active experts per token)
    totalErrors += runMoeComputeExpertTokensTest(64, 128, 8, stm, deviceId);

    // Test 3: batchSize=1 with 128 experts, top-8 routing
    totalErrors += runMoeComputeExpertTokensTest(1, 128, 8, stm, deviceId);

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return totalErrors ? 1 : 0;
}
