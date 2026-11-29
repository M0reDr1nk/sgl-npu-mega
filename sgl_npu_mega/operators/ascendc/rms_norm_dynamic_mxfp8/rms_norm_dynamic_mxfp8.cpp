#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "register_rms_norm_dynamic_mxfp8.h"
#include "print_callback/print_callback.h"

#include <iostream>
#include <vector>
#include <string>

#include "../operator_common/fp8_type.h"
#include "../operator_common/helper.h"
#include "cpu_simulator.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
constexpr int64_t BLOCK_SIZE = 32;

std::vector<float> dequant(const std::vector<fp8_e4m3> &y, const std::vector<fp8_e8m0> &yScale) {
    std::vector<float> res(y.size());
    for (size_t i = 0; i < y.size(); i += BLOCK_SIZE) {
        auto scale = (float)yScale[i / BLOCK_SIZE];
        for (int32_t j = 0; j < BLOCK_SIZE; ++j) {
            res[i + j] = (float)y[i + j] * scale;
        }
    }
    return res;
}

int main() {
    using namespace blade;

    // prepare the device
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;

    PK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    int64_t row = 1;
    int64_t col = 2048;
    float epsilon = 1e-5f;
    cpuSimulator::RmsNormCpu rmsNormCpu(row, col, epsilon);
    auto hostX = rmsNormCpu.x();
    auto hostGamma = rmsNormCpu.gamma();
    auto benchmarkY = rmsNormCpu.y();

    GraphBuilder gb;
    GraphTensor inputX = gb.tensor("X", {row, col}, DType::F32).pool(MemoryPool::Recyclable);
    GraphTensor inputGamma = gb.tensor("Gamma", {col}, DType::BF16);
    OpAttributes attrs;
    attrs.items["epsilon"] = static_cast<double>(epsilon);
    auto rmsNormDynamicMxfp8 = ops::rms_norm_dynamic_mxfp8(attrs, inputX, inputGamma);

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
        bufferManager.copyToTensor("X", hostX.data()); // 提供输入
        bufferManager.copyToTensor("Gamma", hostGamma.data()); // 提供输入
        bufferManager.bindOpHandles();
        PK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
                                        compileOpts.mega_kernel_home + "/libprint_callback.so",
                                        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true));
        PK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
    }

    std::vector<fp8_e4m3> hostResultY(row * col);
    std::vector<fp8_e8m0> hostResultYScale(row * col / BLOCK_SIZE);
    bufferManager.copyFromTensor(hostResultY.data(), rmsNormDynamicMxfp8.outputs[0].id()); // 获取输出
    bufferManager.copyFromTensor(hostResultYScale.data(), rmsNormDynamicMxfp8.outputs[1].id()); // 获取输出
    auto dequantHostResult = dequant(hostResultY, hostResultYScale);
    int err_cnt = 0;
    for(uint32_t i = 0; i < dequantHostResult.size(); ++i){
        if(!almostEqual(dequantHostResult[i], benchmarkY[i], 0.15f, 0.15f)) {
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "Successed" << std::endl;
    }
    else{
        std::cout << "The value is " << (float)dequantHostResult[0] << std::endl;
        std::cout << "Total error count is " << err_cnt << std::endl;
    }

    PK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    PK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return 0;
}
