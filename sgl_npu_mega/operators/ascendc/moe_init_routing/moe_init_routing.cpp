#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

namespace mk::operators {

using namespace blade;
struct MoeInitRoutingOpArgs;
}

#include "register_moe_init_routing.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <random>

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t numTokens = 8;
    int64_t numExperts = 4;
    int64_t k = 2;
    int64_t hiddenSize = 128;
    int64_t activeRows = numTokens;
    int64_t expandedLen = numTokens * k;

    // Allocate device memory for workspace before adding tensor
    void *workspacePtr = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&workspacePtr, 32 * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST));


    GraphTensor x = gb.tensor("x", {numTokens, hiddenSize}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor rowx = gb.tensor("rowIdx", {numTokens, k}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor expertx = gb.tensor("expertIdx", {numTokens, k}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor workspace = gb.tensor("workspace", {8 * 1024 * 1024}, DType::I32).pool(MemoryPool::External).addr(workspacePtr);

    OpAttributes attrs;
    attrs.items["active_rows"] = std::vector<int64_t>{activeRows};

    auto op_result = gb.addOpWithShapeInfer("moe_init_routing", "moe_init_routing",
        {x.id(), rowx.id(), expertx.id(), workspace.id()}, attrs);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    std::vector<bfloat16> hostX(numTokens * hiddenSize);
    std::vector<int32_t> hostRowIdx(numTokens * k);
    std::vector<int32_t> hostExpertIdx(numTokens * k);
    std::vector<bfloat16> hostExpandedX(expandedLen * hiddenSize);
    std::vector<int32_t> hostExpandedRowIdx(expandedLen);
    std::vector<int32_t> hostExpandedExpertIdx(expandedLen);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (size_t i = 0; i < hostX.size(); i++) {
        hostX[i] = bfloat16(dist(rng));
    }
    for (int64_t i = 0; i < numTokens; i++) {
        for (int64_t j = 0; j < k; j++) {
            hostRowIdx[i * k + j] = static_cast<int32_t>(i);
            hostExpertIdx[i * k + j] = static_cast<int32_t>(j % numExperts);
        }
    }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.copyToTensor("rowIdx", hostRowIdx.data());
    bufferManager.copyToTensor("expertIdx", hostExpertIdx.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());

    aclrtSynchronizeStream(stm);

    int expanded_x_id = op_result.output(0);
    int expanded_row_idx_id = op_result.output(1);
    int expanded_expert_idx_id = op_result.output(2);

    bufferManager.copyFromTensor(hostExpandedX.data(), op_result.output(0));
    bufferManager.copyFromTensor(hostExpandedRowIdx.data(), op_result.output(1));
    bufferManager.copyFromTensor(hostExpandedExpertIdx.data(), op_result.output(2));

    std::cout << "=== MoeInitRouting Test Results ===" << std::endl;
    std::cout << "Shape: numTokens=" << numTokens << ", numExperts=" << numExperts
              << ", k=" << k << ", hiddenSize=" << hiddenSize << std::endl;

    std::cout << "First 10 expandedX values:" << std::endl;
    for (int i = 0; i < 10 && i < static_cast<int>(hostExpandedX.size()); i++) {
        std::cout << "  expandedX[" << i << "] = " << static_cast<float>(hostExpandedX[i]) << std::endl;
    }
    std::cout << "First 10 expandedRowIdx values:" << std::endl;
    for (int i = 0; i < 10 && i < static_cast<int>(hostExpandedRowIdx.size()); i++) {
        std::cout << "  expandedRowIdx[" << i << "] = " << hostExpandedRowIdx[i] << std::endl;
    }
    std::cout << "First 10 expandedExpertIdx values:" << std::endl;
    for (int i = 0; i < 10 && i < static_cast<int>(hostExpandedExpertIdx.size()); i++) {
        std::cout << "  expandedExpertIdx[" << i << "] = " << hostExpandedExpertIdx[i] << std::endl;
    }

    int nan_inf_cnt = 0;
    for (size_t i = 0; i < hostExpandedX.size(); i++) {
        float val = static_cast<float>(hostExpandedX[i]);
        if (std::isnan(val) || std::isinf(val)) nan_inf_cnt++;
    }

    if (nan_inf_cnt == 0) {
        std::cout << "No NaN/Inf values detected in expandedX output." << std::endl;
    } else {
        std::cout << "Found " << nan_inf_cnt << " NaN/Inf values in expandedX output." << std::endl;
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtFree(workspacePtr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return nan_inf_cnt ? 1 : 0;
}
