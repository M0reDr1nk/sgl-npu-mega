/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MegaKernel equal 测试程序
 * aclnnGeScalar (== 分支): out[i] = (x[i] == scalar) ? 1 : 0
 * 输入: x(INT32, [N]) + scalar_value(attr, INT32)   输出: y(BOOL/U8, [N])
 * scalar 作为 attribute 传入（非 [1] tensor 输入）。
 *
 * 测试: N=16, x[i]=i (0..15), scalar=3 -> 仅 i=3 为 1(true)，其余 0(false)，
 * 覆盖多核切分（16 核/24 上限）与"相等/不等"两分支，验证 y 与输入同维度 BOOL。
 */

#include "blade.h"
#include "pk_launch.h"
#include "register_equal.h"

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

    int64_t N = 16;
    int32_t scalarVal = 3;
    std::cout << "=== Equal (==) INT32 N=" << N
              << " scalar=" << scalarVal << " ===" << std::endl;

    GraphBuilder gb;
    GraphTensor x = gb.tensor("x", {N}, DType::I32).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["scalar_value"] = static_cast<int64_t>(scalarVal);
    // ops::equal 单输出，返回 GraphTensor（y 与 x 同维度 BOOL/U8，见 schema）
    auto result = ops::equal(attrs, x);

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

    // 测试数据: x[i]=i (0..15), scalar=3 -> y[3]=1 其余 0
    std::vector<int32_t> hostX(N);
    std::vector<uint8_t> hostY(N, 0);
    for (int64_t i = 0; i < N; i++) hostX[i] = static_cast<int32_t>(i);

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    aclrtSynchronizeStream(stm);

    bufferManager.copyFromTensor(hostY.data(), result.id());

    // 校验
    int err = 0;
    int ones = 0;
    for (int64_t i = 0; i < N; i++) {
        uint8_t expected = (hostX[i] == scalarVal) ? 1 : 0;
        ones += (expected != 0);
        if (hostY[i] != expected) {
            if (err++ < 5) std::cout << "[" << i << "] x=" << hostX[i]
                << " scalar=" << scalarVal << " exp=" << (int)expected
                << " got=" << (int)hostY[i] << std::endl;
        }
    }
    std::cout << "Equal (==) y size=" << hostY.size() << " (与输入同维度, BOOL/U8)"
              << " | expected " << ones << " true / " << (N - ones) << " false"
              << (err == 0 ? " -> PASS!" : " -> FAILED!") << std::endl;

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return err == 0 ? 0 : 1;
}
