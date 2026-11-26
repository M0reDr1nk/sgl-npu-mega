#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;

#include "register_gather_v2.h"
#include "op_host/gather_v2_tiling.h"

#include <iostream>
#include <vector>
#include <cmath>

int main() {
    using namespace blade;

    // 1. 初始化设备
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // Op is auto-registered via MK_DEFINE_OP
    std::cout << "gather_v2 op auto-registered" << std::endl;

    // 3. 构建图
    GraphBuilder gb;

    // Test parameters
    int64_t seqLen = 8;        // indices 数量
    int64_t vocabSize = 154880;    // gather dimension (embedding table size)
    int64_t hiddenSize = 6144;  // inner size (embedding dimension)


    GraphTensor index = gb.tensor("index", {seqLen}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor data = gb.tensor("data", {vocabSize, hiddenSize}, DType::BF16).pool(MemoryPool::Recyclable);

    // 添加属性
    OpAttributes attrs;
    attrs.items["axis"] = std::vector<int64_t>{0};

    // 添加算子
    auto result = ops::gather_v2(attrs, data, index);
// 4. 编译
    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    // 5. 准备数据
    std::vector<int32_t> hostIndex(seqLen);
    std::vector<bfloat16> hostData(vocabSize * hiddenSize);
    std::vector<bfloat16> hostOutput(seqLen * hiddenSize);

    for (int64_t i = 0; i < seqLen; i++) {
        hostIndex[i] = static_cast<int32_t>(i % vocabSize);
    }

    for (int64_t v = 0; v < vocabSize; v++) {
        for (int64_t h = 0; h < hiddenSize; h++) {
            float val = static_cast<float>(v * hiddenSize + h) / 100.0f;
            hostData[v * hiddenSize + h] = bfloat16(val);
        }
    }

    // 6. 分配内存和传输数据
    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("index", hostIndex.data());
    bufferManager.copyToTensor("data", hostData.data());
    bufferManager.bindOpHandles();

    // 获取 tiling 参数
    auto* handle = &plan.opHandles[result.producerOpId()];
    auto* tiling = handle ? static_cast<TileOps::GatherV2TilingData*>(handle->tilingData) : nullptr;
    if (tiling) {
        std::cout << "=== GatherV2 Tiling parameters ===" << std::endl;
        std::cout << "batchSize: " << tiling->batchSize << std::endl;
        std::cout << "outerSize: " << tiling->outerSize << std::endl;
        std::cout << "gatherDimSize: " << tiling->gatherDimSize << std::endl;
        std::cout << "gatherSize: " << tiling->gatherSize << std::endl;
        std::cout << "innerSize: " << tiling->innerSize << std::endl;
        std::cout << "indicesSize: " << tiling->indicesSize << std::endl;
        std::cout << "ySize: " << tiling->ySize << std::endl;
        std::cout << "perCoreElements: " << tiling->perCoreElements << std::endl;
        std::cout << "lastCoreElements: " << tiling->lastCoreElements << std::endl;
        std::cout << "==================================" << std::endl;
    }

    // 7. 启动内核
    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());

    // 8. 等待完成
    aclrtSynchronizeStream(stm);

    // 9. 获取输出
    int output_id = result.id();
    bufferManager.copyFromTensor(hostOutput.data(), output_id);

    // 10. 验证结果
    int err_cnt = 0;
    const float rtol = 1e-2f;
    const float atol = 1e-3f;

    std::cout << "=== Verification ===" << std::endl;
    for (int64_t i = 0; i < seqLen; i++) {
        int32_t idx = hostIndex[i];
        for (int64_t h = 0; h < hiddenSize; h++) {
            float expected = static_cast<float>(hostData[idx * hiddenSize + h]);
            float actual = static_cast<float>(hostOutput[i * hiddenSize + h]);

            float abs_err = std::abs(actual - expected);
            float rel_err = (expected != 0) ? abs_err / std::abs(expected) : abs_err;

            if (abs_err > atol || rel_err > rtol) {
                if (err_cnt < 5) {
                    std::cout << "At [" << i << "," << h << "] "
                              << "index=" << idx
                              << " expected=" << expected
                              << " actual=" << actual
                              << " abs_err=" << abs_err << std::endl;
                }
                err_cnt++;
            }
        }
    }

    std::cout << "First 10 output values:" << std::endl;
    for (int i = 0; i < 10 && i < static_cast<int>(hostOutput.size()); i++) {
        std::cout << "  [" << i << "] = " << static_cast<float>(hostOutput[i]) << std::endl;
    }

    if (err_cnt == 0) {
        std::cout << "Accuracy verification passed!" << std::endl;
    } else {
        std::cout << "Accuracy failed: " << err_cnt << " values out of tolerance" << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
