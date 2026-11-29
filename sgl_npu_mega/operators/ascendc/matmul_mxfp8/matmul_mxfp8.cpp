#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "register_matmul_mxfp8.h"
#include "print_callback/print_callback.h"

#include <iostream>
#include <vector>
#include <string>

#include "../operator_common/fp8_type.h"
#include "../operator_common/helper.h"
#include "cpu_simulator.h"

int main() {
    using namespace blade;

    // prepare the device
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;

    PK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    int64_t m = 1;
    int64_t n = 2048;
    int64_t k = 6144;
    int64_t blockSize = 32;
    cpuSimulator::MatmulMxfp8Cpu matmulMxfp8Cpu(m, n, k);
    auto hostA = matmulMxfp8Cpu.a();
    auto hostB = matmulMxfp8Cpu.bNz();
    auto dequantScaleA = matmulMxfp8Cpu.aScale();
    auto dequantScaleB = matmulMxfp8Cpu.bScale();
    auto benchmarkData = matmulMxfp8Cpu.c();

    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {m, k}, DType::FP8_E4M3).pool(MemoryPool::Recyclable);
    GraphTensor inputB = gb.tensor("B", {n / blockSize, k / 16, 16, blockSize}, DType::FP8_E4M3);
    GraphTensor inputDequantScaleA = gb.tensor("dequantScaleA", {m, k / blockSize}, DType::FP8_E8M0);
    GraphTensor inputDequantScaleB = gb.tensor("dequantScaleB", {n, k / blockSize}, DType::FP8_E8M0);

    auto mm = ops::matmul_mxfp8(inputA, inputB, inputDequantScaleA, inputDequantScaleB);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    // debug
    TileGraphDumpOptions opts;
    opts.maxEdges = 200;
    blade::dumpTileGraph(plan.tileGraph, std::cout, opts);

    // 显存管理
    BufferManager bufferManager(plan); // 创建管理器
    bufferManager.allocate(); // 分配显存

    for (int i = 0; i < 5; ++i) {
        bufferManager.copyToTensor("A", hostA.data()); // 提供输入
        bufferManager.copyToTensor("B", hostB.data()); // 提供输入
        bufferManager.copyToTensor("dequantScaleA", dequantScaleA.data()); // 提供输入
        bufferManager.copyToTensor("dequantScaleB", dequantScaleB.data()); // 提供输入
        bufferManager.bindOpHandles();
        PK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
                                        compileOpts.mega_kernel_home + "/libprint_callback.so",
                                        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true));
        PK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
    }

    std::vector<float> hostResult(m * n);
    bufferManager.copyFromTensor(hostResult.data(), mm.id()); // 获取输出
    int err_cnt = 0;
    for(uint32_t i = 0; i < hostResult.size(); ++i){
        if(!almostEqual(hostResult[i], benchmarkData[i], 0.15f, 0.15f)) {
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "Successed" << std::endl;
    }
    else{
        std::cout << "The value is " << (float)hostResult[0] << std::endl;
        std::cout << "Total error count is " << err_cnt << std::endl;
    }

    PK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    PK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return 0;
}
