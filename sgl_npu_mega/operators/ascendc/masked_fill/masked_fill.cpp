/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MegaKernel masked_fill 测试程序
 * aclnnInplaceMaskedFillScalar_MaskedFillAiCore_MaskedFill:
 *   y[i][j] = mask[i] ? value : x[i][j]
 * 输入: x(BF16, [M, inner]) + mask(BOOL, [M,1]) + value(BF16 标量)
 * 输出: y(BF16, [M, inner])
 */

#include "blade.h"
#include "pk_launch.h"
#include "register_masked_fill.h"

#include <iostream>
#include <vector>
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

    int64_t M = 256;
    int64_t inner = 6144;
    float valueF = 3.5f;
    std::cout << "=== MaskedFill BF16 M=" << M << " inner=" << inner
              << " value=" << valueF << " ===" << std::endl;

    std::vector<bfloat16> hostX(M * inner);
    std::vector<uint8_t> hostMask(M, 0);
    for (int64_t i = 0; i < M * inner; i++) {
        hostX[i] = static_cast<bfloat16>(static_cast<float>(i % 7));  // 值 0..6
    }
    for (int64_t i = 0; i < M; i++) {
        hostMask[i] = (i % 3 == 0) ? 1 : 0;   // 每 3 行置 1
    }
    std::vector<bfloat16> hostValue(1, static_cast<bfloat16>(valueF));
    std::vector<bfloat16> hostY(M * inner, static_cast<bfloat16>(0.0f));

    GraphBuilder gb;
    GraphTensor x = gb.tensor("x", {M, inner}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor mask = gb.tensor("mask", {M, 1}, DType::U8).pool(MemoryPool::Recyclable);
    GraphTensor value = gb.tensor("value", {1}, DType::BF16).pool(MemoryPool::Recyclable);
    auto result = ops::masked_fill(x, mask, value);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        const auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.copyToTensor("mask", hostMask.data());
    bufferManager.copyToTensor("value", hostValue.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    aclrtSynchronizeStream(stm);

    bufferManager.copyFromTensor(hostY.data(), result.id());

    // 校验: y[i][j] = mask[i] ? value : x[i][j]
    int err = 0;
    for (int64_t i = 0; i < M && err < 5; i++) {
        for (int64_t j = 0; j < inner; j++) {
            float got = static_cast<float>(hostY[i * inner + j]);
            float exp = (hostMask[i] != 0)
                            ? valueF
                            : static_cast<float>(hostX[i * inner + j]);
            if (std::abs(got - exp) > 1e-3f) {
                if (err++ < 5) {
                    std::cout << "[" << i << "," << j << "] mask=" << (int)hostMask[i]
                              << " exp=" << exp << " got=" << got << std::endl;
                }
                break;  // 只在每行首错处打印一次
            }
        }
    }
    std::cout << "MaskedFill " << (err == 0 ? "PASS!" : "FAILED!") << std::endl;

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return err == 0 ? 0 : 1;
}
