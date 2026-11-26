#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "register_rms_norm_rope_scatter.h"
#include "print_callback/print_callback.h"

#include <iostream>
#include <vector>
#include <string>

#include "../operator_common/fp8_type.h"
#include "../operator_common/helper.h"
#include "cpu_simulator.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
constexpr int64_t Tile_SIZE = 128;

std::vector<float> dequant(const std::vector<fp8_e4m3> &y, int64_t row, int64_t rmsNormHeadSize, int64_t ropeHeadSize, int64_t dTile) {
    std::vector<float> res(y.size());
    for (int64_t i = 0; i < row; ++i) {
        for (int64_t j = 0; j < rmsNormHeadSize; j += Tile_SIZE) {
            auto scale = *((float *)(y.data() + i * dTile + rmsNormHeadSize + ropeHeadSize * sizeof(bfloat16)) + j / Tile_SIZE);
            for (int64_t k = 0; k < Tile_SIZE; ++k) {
                res[i * dTile + j + k] = (float)y[i * dTile + j + k] * scale;
            }
        }
        for (int64_t j = 0; j < ropeHeadSize; ++j) {
            res[i * dTile + rmsNormHeadSize + j] = (float)(*((bfloat16 *)(y.data() + i * dTile + rmsNormHeadSize) + j));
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

    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    int64_t row = 1;
    int64_t rmsNormHeadSize = 512;
    int64_t ropeHeadSize = 64;
    int64_t dTile = 656;
    float epsilon = 1e-5f;
    cpuSimulator::RmsNormRopeScatterCpu rmsNormRopeScatterCpu(row, rmsNormHeadSize, ropeHeadSize, epsilon);
    auto hostX = rmsNormRopeScatterCpu.x();
    auto hostGamma = rmsNormRopeScatterCpu.gamma();
    auto hostSin = rmsNormRopeScatterCpu.sin();
    auto hostCos = rmsNormRopeScatterCpu.cos();
    auto hostKvKrCacheIn = rmsNormRopeScatterCpu.kvKrCacheIn();
    auto hostCacheIndex = rmsNormRopeScatterCpu.cacheIndex();
    auto hostKvKrCacheUpdate = rmsNormRopeScatterCpu.kvKrCacheUpdate();

    GraphBuilder gb;
    GraphTensor inputX = gb.tensor("X", rmsNormRopeScatterCpu.xShape(), DType::F32).pool(MemoryPool::Recyclable);
    GraphTensor inputGamma = gb.tensor("Gamma", rmsNormRopeScatterCpu.gammaShape(), DType::BF16);
    GraphTensor inputSin = gb.tensor("Sin", rmsNormRopeScatterCpu.sinShape(), DType::BF16);
    GraphTensor inputCos = gb.tensor("Cos", rmsNormRopeScatterCpu.cosShape(), DType::BF16);
    GraphTensor inputKvKrCache = gb.tensor("KvKrCache", rmsNormRopeScatterCpu.kvKrCacheInShape(), DType::FP8_E4M3);
    GraphTensor inputCacheIndex = gb.tensor("CacheIndex", rmsNormRopeScatterCpu.cacheIndexShape(), DType::I64);
    OpAttributes attrs;
    attrs.items["epsilon"] = static_cast<double>(epsilon);
    auto rmsNormRopeScatter = ops::rms_norm_rope_scatter(attrs, inputX, inputGamma, inputSin, inputCos, inputKvKrCache, inputCacheIndex);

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
        bufferManager.copyToTensor("Sin", hostSin.data()); // 提供输入
        bufferManager.copyToTensor("Cos", hostCos.data()); // 提供输入
        bufferManager.copyToTensor("KvKrCache", hostKvKrCacheIn.data()); // 提供输入
        bufferManager.copyToTensor("CacheIndex", hostCacheIndex.data()); // 提供输入
        bufferManager.bindOpHandles();
        MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
                                        compileOpts.mega_kernel_home + "/libprint_callback.so",
                                        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true));
        MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
    }

    std::vector<fp8_e4m3> hostResultKvKrCache(hostKvKrCacheUpdate.size());
    bufferManager.copyFromTensor(hostResultKvKrCache.data(), rmsNormRopeScatter.id()); // 获取输出
    auto dequantHostResult = dequant(hostResultKvKrCache, row, rmsNormHeadSize, ropeHeadSize, dTile);
    int err_cnt = 0;
    for(int64_t i = 0; i < row; ++i){
        for (int64_t j = 0; j < rmsNormHeadSize + ropeHeadSize; ++j) {
            if (!almostEqual(dequantHostResult[i * dTile + j], hostKvKrCacheUpdate[i * dTile + j], 0.15f, 0.15f)) {
                err_cnt++;
            }
        }
    }

    if(!err_cnt){
        std::cout << "Successed" << std::endl;
    }
    else{
        std::cout << "The value is " << (float)dequantHostResult[0] << std::endl;
        std::cout << "Total error count is " << err_cnt << std::endl;
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return 0;
}
