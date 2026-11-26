/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MegaKernel index 测试程序
 * aclnnIndex_IndexAiCore_Index: y[m][...] = x[indices[m]][...] (对 x 第 0 维 index_select)
 * 输入: x(INT32/BF16, [D, inner]) + indices(INT32/INT64, [M])
 * 输出: y(与 x 同 dtype, [M, inner])
 */

#include "blade.h"
#include "pk_launch.h"
#include "register_index.h"

#include <iostream>
#include <vector>
#include "bfloat16.h"

using bfloat16 = op::bfloat16;

template <typename T>
int RunCase(int32_t deviceId, int64_t D, int64_t inner, const std::vector<int64_t>& indicesHost,
            aclrtStream stm, blade::CompileOptions& compileOpts, const char* tag)
{
    using namespace blade;
    int64_t M = static_cast<int64_t>(indicesHost.size());

    std::vector<T> hostX(D * inner);
    for (int64_t r = 0; r < D; r++)
        for (int64_t c = 0; c < inner; c++)
            hostX[r * inner + c] = static_cast<T>(r);   // 每一行值=行号

    GraphBuilder gb;
    DType dt = (sizeof(T) == 2) ? DType::BF16 : DType::I32;
    GraphTensor x     = gb.tensor("x", {D, inner}, dt).pool(MemoryPool::Recyclable);
    GraphTensor indices = gb.tensor("indices", {M}, DType::I64).pool(MemoryPool::Recyclable);

    // 只有两个输入: x + indices (indexed_sizes/strides 已去掉，由 x 的 static shape 推导)
    auto result = ops::index(x, indices);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    BufferManager<> buf(plan);
    buf.allocate();
    buf.copyToTensor("x", hostX.data());
    buf.copyToTensor("indices", indicesHost.data());
    buf.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    aclrtSynchronizeStream(stm);

    // 2 个输出: outputs[0]=y(INT32 上加 1 后的结果/BF16 纯拷贝),
    //            outputs[1]=yBefore(INT32 上原始结果; BF16 不写入)
    std::vector<T> hostY(M * inner);
    std::vector<T> hostYBefore(M * inner);
    buf.copyFromTensor(hostY.data(), result.outputs[0].id());
    buf.copyFromTensor(hostYBefore.data(), result.outputs[1].id());

    const bool isInt32 = (sizeof(T) == 4);
    // 校验: y[m][c] == x[indices[m]][c] + (isInt32 ? 1 : 0);
    //       yBefore[m][c] == x[indices[m]][c] (仅 INT32 有意义)
    int err = 0;
    for (int64_t m = 0; m < M; m++) {
        int64_t raw = indicesHost[m];
        int64_t expY = raw + (isInt32 ? 1 : 0);
        for (int64_t c = 0; c < inner; c++) {
            float gotY = static_cast<float>(hostY[m * inner + c]);
            float expYf = static_cast<float>(expY);
            if (std::abs(gotY - expYf) > 1e-3f) {
                if (err++ < 5)
                    std::cout << tag << " y[" << m << "," << c << "] exp=" << expYf
                              << " got=" << gotY << std::endl;
            }
            if (isInt32) {
                float gotB = static_cast<float>(hostYBefore[m * inner + c]);
                float expB = static_cast<float>(raw);
                if (std::abs(gotB - expB) > 1e-3f) {
                    if (err++ < 5)
                        std::cout << tag << " yBefore[" << m << "," << c
                                  << "] exp=" << expB << " got=" << gotB << std::endl;
                }
            }
        }
    }
    std::cout << tag << " " << (err == 0 ? "PASS!" : "FAILED!") << std::endl;
    return err;
}

// ── index_3d: 三维模式 x[D, H, W] + indices[M] → y/yBefore[M, H, W] ──
template <typename T>
int RunCase3d(int32_t deviceId, int64_t D, int64_t H, int64_t W,
              const std::vector<int64_t>& indicesHost, aclrtStream stm,
              blade::CompileOptions& compileOpts, const char* tag)
{
    using namespace blade;
    int64_t M = static_cast<int64_t>(indicesHost.size());
    int64_t inner = H * W;

    std::vector<T> hostX(D * inner);
    // 填充值 = 行号 (BF16/INT32 均精确表示; y[m] 应恒等于 indices[m][对应行], 足以检测行错位)
    for (int64_t r = 0; r < D; r++)
        for (int64_t c = 0; c < inner; c++)
            hostX[r * inner + c] = static_cast<T>(r);

    GraphBuilder gb;
    DType dt = (sizeof(T) == 2) ? DType::BF16 : DType::I32;
    GraphTensor x     = gb.tensor("x", {D, H, W}, dt).pool(MemoryPool::Recyclable);
    GraphTensor indices = gb.tensor("indices", {M}, DType::I64).pool(MemoryPool::Recyclable);

    // index_3d: x[D,H,W] + indices[M] → y/yBefore[M,H,W]
    auto result = ops::index_3d(x, indices);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    BufferManager<> buf(plan);
    buf.allocate();
    buf.copyToTensor("x", hostX.data());
    buf.copyToTensor("indices", indicesHost.data());
    buf.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    aclrtSynchronizeStream(stm);

    std::vector<T> hostY(M * inner);
    std::vector<T> hostYBefore(M * inner);
    buf.copyFromTensor(hostY.data(), result.outputs[0].id());
    buf.copyFromTensor(hostYBefore.data(), result.outputs[1].id());

    const bool isInt32 = (sizeof(T) == 4);
    int err = 0;
    for (int64_t m = 0; m < M; m++) {
        int64_t raw = indicesHost[m];
        int64_t expY = raw + (isInt32 ? 1 : 0);
        for (int64_t c = 0; c < inner; c++) {
            float gotY = static_cast<float>(hostY[m * inner + c]);
            float expYf = static_cast<float>(expY);
            if (std::abs(gotY - expYf) > 1e-3f) {
                if (err++ < 5)
                    std::cout << tag << " y[" << m << "," << (c / W) << "," << (c % W)
                              << "] exp=" << expYf << " got=" << gotY << std::endl;
            }
            if (isInt32) {
                float gotB = static_cast<float>(hostYBefore[m * inner + c]);
                float expB = static_cast<float>(raw);
                if (std::abs(gotB - expB) > 1e-3f) {
                    if (err++ < 5)
                        std::cout << tag << " yBefore[" << m << "," << (c / W) << "," << (c % W)
                                  << "] exp=" << expB << " got=" << gotB << std::endl;
                }
            }
        }
    }
    std::cout << tag << " " << (err == 0 ? "PASS!" : "FAILED!") << std::endl;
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

    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    // 三个case不能同时运行
    // case 1: INT32, x[256], indices=[2,0,3]  -> y[m] = indices[m]
    // {
    //     std::vector<int64_t> idx = {2, 0, 3};
    //     RunCase<int32_t>(deviceId, 256, 1, idx, stm, compileOpts, "[Index INT32 D=256 inner=1]");
    // }
    // case 2: INT32, x[256, 64], indices=[2,0,3] -> y[m][:] = indices[m]
    // {
    //     std::vector<int64_t> idx = {2, 0, 3};
    //     RunCase<int32_t>(deviceId, 256, 64, idx, stm, compileOpts, "[Index INT32 D=256 inner=64]");
    // }
    // case 3: BF16, x[256, 6144], indices=[5] -> y[0][:] = idx
    // {
    //     std::vector<int64_t> idx = {5};
    //     RunCase<bfloat16>(deviceId, 256, 6144, idx, stm, compileOpts, "[Index BF16 D=256 inner=6144]");
    // }
    // case 4: INT32 三维, x[16, 32, 64], indices 选 4 个块 -> y/yBefore[4, 32, 64]
    // 语义: y[m][i][j]     = x[indices[m]][i][j] + 1  (INT32 才有 +1)
    //       yBefore[m][i][j] = x[indices[m]][i][j]
    // {
    //     std::vector<int64_t> idx = {3, 0, 15, 7};
    //     RunCase3d<int32_t>(deviceId, 16, 32, 64, idx, stm, compileOpts,
    //                        "[Index3d INT32 D=16 H=32 W=64 M=4]");
    // }
    // case 5: BF16 三维, x[16, 32, 64], indices=[5] -> y[1, 32, 64] 纯拷贝
    {
        std::vector<int64_t> idx = {5};
        RunCase3d<bfloat16>(deviceId, 16, 32, 64, idx, stm, compileOpts,
                           "[Index3d BF16 D=16 H=32 W=64 M=1]");
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
