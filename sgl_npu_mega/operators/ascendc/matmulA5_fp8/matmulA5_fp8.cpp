#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "register_matmulA5_fp8.h"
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

    int64_t m = 4;
    int64_t n = 2048;
    int64_t k = 2048;
    int64_t blockSize = 32;

    std::cout << "=== MatmulA5 FP8 M=" << m << ", N=" << n << ", K=" << k << " ===" << std::endl;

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

    auto mm = ops::matmulA5_fp8(inputA, inputB, inputDequantScaleA, inputDequantScaleB);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    
    std::cout << "Compiling plan..." << std::endl;
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    // 显存管理
    BufferManager bufferManager(plan);
    bufferManager.allocate();

    bufferManager.copyToTensor("A", hostA.data());
    bufferManager.copyToTensor("B", hostB.data());
    bufferManager.copyToTensor("dequantScaleA", dequantScaleA.data());
    bufferManager.copyToTensor("dequantScaleB", dequantScaleB.data());
    bufferManager.bindOpHandles();

    // 运行一次
    PK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
                                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

    std::vector<float> hostResult(m * n);
    bufferManager.copyFromTensor(hostResult.data(), mm.id());

    int err_cnt = 0;
    std::cout << "\n=== Error Details (First 10) ===" << std::endl;
    for(uint32_t i = 0; i < hostResult.size(); ++i){
        if(!almostEqual(hostResult[i], benchmarkData[i], 0.15f, 0.15f)) {
            if (err_cnt < 10) {
                std::cout << "  [" << i << "] NPU:" << hostResult[i] 
                          << " CPU:" << benchmarkData[i] << std::endl;
            }
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "\nSuccessed" << std::endl;
    }
    else{
        std::cout << "\nTotal error count is " << err_cnt << std::endl;
    }

    PK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    PK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return (err_cnt == 0) ? 0 : 1;
}