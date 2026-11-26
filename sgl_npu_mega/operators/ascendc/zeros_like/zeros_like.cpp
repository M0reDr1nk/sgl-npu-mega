/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MegaKernel zeros_like 测试程序
 * aclnnInplaceZero_ZerosLikeAiCore_ZerosLike: out = zeros_like(x)
 * 输入: x(INT32, [M, N])   输出: y(INT32, [M, N])  全零
 */

#include "blade.h"
#include "pk_launch.h"
#include "register_zeros_like.h"

#include <iostream>
#include <vector>

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // case 1: 小行大 inner（跨多核 blockRows）
    int64_t M1 = 4, N1 = 2048;
    // case 2: 大行小 inner
    int64_t M2 = 543104, N2 = 4;

    for (int iter = 0; iter < 2; iter++) {
        int64_t M = (iter == 0) ? M1 : M2;
        int64_t N = (iter == 0) ? N1 : N2;
        int64_t total = M * N;
        std::cout << "=== ZerosLike INT32 M=" << M << " N=" << N << " ===" << std::endl;

        GraphBuilder gb;
        GraphTensor x = gb.tensor("x", {M, N}, DType::I32).pool(MemoryPool::Recyclable);
        auto result = ops::zeros_like(x);

        OpGraph graph = gb.buildOpGraph();
        LaunchPlanner compiler;
        blade::CompileOptions compileOpts;
        compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
        auto plan = compiler.buildLaunchPlan(graph, compileOpts);

        // 测试数据 (x 的内容不影响输出，填任意值)
        std::vector<int32_t> hostX(total);
        std::vector<int32_t> hostY(total, -1);  // 初始化为非零，验证确被写零
        for (int64_t i = 0; i < total; i++) hostX[i] = static_cast<int32_t>(i) + 1;

        BufferManager<> bufferManager(plan);
        bufferManager.allocate();
        bufferManager.copyToTensor("x", hostX.data());
        bufferManager.bindOpHandles();

        aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
            compileOpts.mega_kernel_home + "/libprint_callback.so",
            plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
        aclrtSynchronizeStream(stm);

        bufferManager.copyFromTensor(hostY.data(), result.id());

        // 校验: 全部应为 0
        int err = 0;
        for (int64_t i = 0; i < total; i++) {
            if (hostY[i] != 0) {
                if (err++ < 5) std::cout << "[" << (i / N) << "," << (i % N)
                                         << "] exp=0 got=" << hostY[i] << std::endl;
            }
        }
        std::cout << "ZerosLike M=" << M << " N=" << N << " "
                  << (err == 0 ? "PASS!" : "FAILED!") << std::endl;
        if (err != 0) {
            std::cout << "ZerosLike FAILED! total errors=" << err << std::endl;
        }
    }   // end for iter

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
