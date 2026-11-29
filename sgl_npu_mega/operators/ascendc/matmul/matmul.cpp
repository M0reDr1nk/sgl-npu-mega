#include <iostream>
#include <stdexcept>
#include <vector>
#include <runtime/runtime/kernel.h>

#include "blade.h"
#include "pk_launch.h"

#include "register_matmul.h"
#include "print_callback/print_callback.h"

#include "fp16_t.h"
#include "bfloat16.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

int main() {
    using namespace blade;

    // prepare the device
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;

    PK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    // build the graph
    // inputA * inputB * weight
    // malloc the cpu memory
    std::vector<bfloat16> hostA(128 * 256), hostB(256 * 128), hostWeight(128 * 256), hostResult(128 * 256), hostWeight1(128 * 256);
    for(int i = 0; i < 128 * 256; i++) {
        hostA[i] = (bfloat16)1;
        hostB[i] = (bfloat16)2;
        hostWeight[i] = (bfloat16)1;
        hostWeight1[i] = (bfloat16)0.5;
    }

    // malloc the external npu memory
    void *weightPtr;
    PK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&weightPtr, 256 * 128 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
    PK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(weightPtr, 256 * 128 * 2, hostWeight.data(), 256 * 128 * 2, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {128, 256}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor inputB = gb.tensor("B", {256, 128}, DType::BF16);
    GraphTensor weight = gb.tensor("weight", {128, 256}, DType::BF16).pool(MemoryPool::External).addr(weightPtr);

    auto mm1 = ops::Matmul(inputA, inputB);

    auto mm2 = ops::Matmul(mm1, weight);

    // gb.fuseOps({mm1.opId, mm2.opId}, {.numCores = 4});

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    // printf("MEGA_KERNEL_HOME = %s\n", compileOpts.mega_kernel_home.c_str());
    auto plan = planner.buildLaunchPlan<pk_runtime::callbacks::PrintCtx>(graph, compileOpts);

    // debug
    TileGraphDumpOptions opts;
    opts.maxEdges = 200;
    blade::dumpTileGraph(plan.tileGraph, std::cout, opts);

    // 自填充自定义信息
    plan.ctx.totalTiles = 0;

    void *weight1Ptr;
    PK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&weight1Ptr, 256 * 128 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
    PK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(weight1Ptr, 256 * 128 * 2, hostWeight1.data(), 256 * 128 * 2, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // 显存管理
    BufferManager bufferManager(plan); // 创建管理器
    bufferManager.allocate(); // 分配显存


    std::string result = compileOpts.mega_kernel_home + "/libprint_callback.so";
    for (int i = 0; i < 5; ++i) {
        bufferManager.copyToTensor("A", hostA.data()); // 提供输入
        bufferManager.copyToTensor("B", hostB.data()); // 提供输入
        bufferManager.updateTensorAddress("weight", weightPtr); // 提供外部指针
        bufferManager.bindOpHandles();
        PK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
            compileOpts.mega_kernel_home + "/libprint_callback.so", 
            plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true));
        // printf("result = %s\n", result.c_str());
        PK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
    }

    bufferManager.copyFromTensor(hostResult.data(), mm2.id()); // 获取输出
    int err_cnt = 0;
    for(int i = 0; i < 128 * 256; i++){
        if((float)hostResult[i] != 65536.0f) {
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

    for (int i = 0; i < 50; ++i) {
        // update the weight
        bufferManager.updateTensorAddress("weight", weight1Ptr);
        bufferManager.copyToTensor("A", hostA.data()); // 提供输入
        bufferManager.copyToTensor("B", hostB.data()); // 提供输入
        bufferManager.bindOpHandles();
        PK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
            compileOpts.mega_kernel_home + "/libprint_callback.so",
            plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true));

        PK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
    }

    bufferManager.copyFromTensor(hostResult.data(), mm2.id()); // 获取输出

    err_cnt = 0;
    for(int i = 0; i < 128 * 256; i++){
        if((float)hostResult[i] != 32768.0f) {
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
