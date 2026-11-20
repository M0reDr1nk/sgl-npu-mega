#include "blade.h"
#include "megakernel.h"
#include "logger.h"

#include "register_matmul_rope.h"
#include "print_callback/print_callback.h"

#include <iostream>
#include <vector>
#include <string>

#include "cpu_simulator.h"

int main() {
    using namespace mk;

    // prepare the device
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;

    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    int64_t batch = 1;
    int64_t seqLen = 1;
    // 32 heads forces tNumHead > 1 on both A3 and A5. This catches output
    // row-stride bugs that an 8-head, one-head-per-tile test cannot expose.
    int64_t numHead = 32;
    int64_t qcHeadSize = 192;
    int64_t qrHeadSize = 64;
    int64_t qnHeadSize = 512;
    cpuSimulator::MatmulRope matmulRope(batch, seqLen, numHead, qcHeadSize, qrHeadSize, qnHeadSize);
    auto hostX = matmulRope.a();
    auto hostW = matmulRope.b();
    auto hostSin = matmulRope.sin();
    auto hostCos = matmulRope.cos();
    auto hostY = matmulRope.c();

    GraphBuilder gb;
    GraphTensor inputX = gb.tensor("X", matmulRope.aShape(), DType::F32).pool(MemoryPool::Recyclable);
    GraphTensor inputW = gb.tensor("W", matmulRope.bShape(), DType::BF16);
    GraphTensor inputSin = gb.tensor("Sin", matmulRope.sinShape(), DType::BF16);
    GraphTensor inputCos = gb.tensor("Cos", matmulRope.cosShape(), DType::BF16);

    auto matmulRopeAscend = ops::matmul_rope(inputX, inputW, inputSin, inputCos);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    // debug
    TileGraphDumpOptions opts;
    opts.maxEdges = 200;
    mk::dumpTileGraph(plan.tileGraph, std::cout, opts);

    // 显存管理
    BufferManager bufferManager(plan); // 创建管理器
    bufferManager.allocate(); // 分配显存

    for (int i = 0; i < 5; ++i) {
        bufferManager.copyToTensor("X", hostX.data()); // 提供输入
        bufferManager.copyToTensor("W", hostW.data()); // 提供输入
        bufferManager.copyToTensor("Sin", hostSin.data()); // 提供输入
        bufferManager.copyToTensor("Cos", hostCos.data()); // 提供输入
        bufferManager.bindOpHandles();
        MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
                                        compileOpts.mega_kernel_home + "/libprint_callback.so",
                                        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0, true));
        MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
    }

    std::vector<bfloat16> hostResult(hostY.size());
    bufferManager.copyFromTensor(hostResult.data(), matmulRopeAscend.id()); // 获取输出
    int err_cnt = 0;
    for (int64_t i = 0; i < batch * seqLen * numHead; ++i) {
        for (int64_t j = 0; j < (qnHeadSize + qrHeadSize); ++j) {
            if (!almostEqual((float)hostResult[i * (qnHeadSize + qrHeadSize) + j], hostY[i * (qnHeadSize + qrHeadSize) + j], 0.15f, 0.15f)) {
                err_cnt++;
            }
        }
    }

    if(!err_cnt){
        std::cout << "Successed" << std::endl;
    }
    else{
        std::cout << "The value is " << (float)hostResult[0] << std::endl;
        std::cout << "Total error count is " << err_cnt << std::endl;
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return 0;
}
