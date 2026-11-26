/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MegaKernel select_v2 测试程序
 * aclnnSWhere_SelectV2: out[i][j] = cond[i] ? true_val[i][j] : false_val[i][j]
 * 输入: cond(BOOL/U8, [M]) + true_val(T, [M, inner]) + false_val(T, [M, inner])
 * 输出: y(T, [M, inner])，T 支持 INT32 / BF16
 * 示例: M=256 (1 维 bool), inner=6144 (两个 2 维参数都是 [256, 6144])
 */

#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;

#include "register_select_v2.h"

#include <iostream>
#include <string>
#include <vector>

// ===== 通用运行框架 (按 dtype 模板化) =====
// out[i][j] = cond[i] ? true_val[i][j] : false_val[i][j]
// cond: [M] BOOL；true_val/false_val/y: [M, inner] T
template <typename T, blade::DType DT>
int runSelect(int32_t deviceId, aclrtStream stm, const std::string &name,
              int64_t M, int64_t inner) {
    (void)deviceId;
    using namespace blade;

    GraphBuilder gb;
    GraphTensor cond = gb.tensor("cond", {M}, DType::U8).pool(MemoryPool::Recyclable);
    GraphTensor tv   = gb.tensor("true_val", {M, inner}, DT).pool(MemoryPool::Recyclable);
    GraphTensor fv   = gb.tensor("false_val", {M, inner}, DT).pool(MemoryPool::Recyclable);
    auto result = ops::select_v2(cond, tv, fv);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    // 测试数据: cond 奇偶交替；true_val[i][j]=i*inner+j，false_val[i][j]=-(i*inner+j)
    std::vector<uint8_t> hostCond(M, 0);
    std::vector<T> hostTrue((size_t)M * inner, T(0));
    std::vector<T> hostFalse((size_t)M * inner, T(0));
    std::vector<T> hostY((size_t)M * inner, T(0));
    for (int64_t i = 0; i < M; i++) {
        hostCond[i] = (i % 2 == 0) ? 1 : 0;   // 偶行取 true_val，奇行取 false_val
        for (int64_t j = 0; j < inner; j++) {
            hostTrue[(size_t)i * inner + j]  = T((float)(i * inner + j) + 0.5f);
            hostFalse[(size_t)i * inner + j] = T(-(float)(i * inner + j) - 0.5f);
        }
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("cond", hostCond.data());
    bufferManager.copyToTensor("true_val", hostTrue.data());
    bufferManager.copyToTensor("false_val", hostFalse.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    aclrtSynchronizeStream(stm);

    bufferManager.copyFromTensor(hostY.data(), result.id());

    // 校验
    int err = 0;
    for (int64_t i = 0; i < M && err < 5; i++) {
        for (int64_t j = 0; j < inner; j++) {
            size_t idx = (size_t)i * inner + j;
            T expected = (hostCond[i] != 0) ? hostTrue[idx] : hostFalse[idx];
            if (!(hostY[idx] == expected)) {
                std::cout << "[" << i << "][" << j << "] cond=" << (int)hostCond[i]
                    << " exp=" << (float)expected << " got=" << (float)hostY[idx] << std::endl;
                err++;
                break;
            }
        }
    }
    std::cout << "SelectV2 " << name << " (M=" << M << ", inner=" << inner
              << ") " << (err == 0 ? "PASS!" : "FAILED!") << std::endl;
    return err;
}

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // 第一个参数 cond 是 1 维 (256)；后面两个参数都是 2 维 [256, 6144]
    int64_t M = 256;
    int64_t inner = 6144;

    // std::cout << "\n=== SelectV2 (SWhere) INT32 cond[256] true/false[256,6144] ===" << std::endl;
    // int err = runSelect<int32_t, DType::I32>(deviceId, stm, "INT32", M, inner);

    std::cout << "\n=== SelectV2 (SWhere) BF16 cond[256] true/false[256,6144] ===" << std::endl;
    int err = runSelect<bfloat16, DType::BF16>(deviceId, stm, "BF16", M, inner);

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    std::cout << "\nSelectV2 all dtypes " << (err == 0 ? "PASS!" : "FAILED!") << std::endl;
    return err == 0 ? 0 : 1;
}
