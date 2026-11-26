#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;

#include "register_swiglu_forward.h"
#include "op_host/swiglu_forward_tiling.h"

#include <iostream>
#include <vector>
#include <cmath>

static inline float Sigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

template <typename T = int32_t>
std::vector<T> GenerateGroupList(uint32_t m, uint32_t expertNum)
{
    std::vector<T> groupList(expertNum);
    // std::srand(std::time(nullptr));
    for (int i = 0; i < expertNum - 1; ++i) {
        groupList[i] = rand() % (m + 1);
    }

    // make sure all rows are computed
    groupList[expertNum - 1] = m;
    std::sort(groupList.begin(), groupList.end());

    return groupList;
}

int main()
{
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t expertNum = 4;
    int64_t rowLen = 8;
    int64_t colLen = 64;

    GraphTensor x = gb.tensor("x", {expertNum, rowLen, colLen * 2}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor groupList = gb.tensor("groupList", {expertNum}, DType::I32).pool(MemoryPool::Recyclable);

    auto op_result = gb.addOpWithShapeInfer("swiglu_forward", "swiglu", {x.id(), groupList.id()});

    int y_id = op_result.output(0);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    size_t x_size = expertNum * rowLen * colLen * 2;
    size_t y_size = expertNum * rowLen * colLen;
    std::vector<bfloat16> hostX(x_size);
    std::vector<bfloat16> hostY(y_size);

    for (size_t i = 0; i < hostX.size(); i++) {
        float val = static_cast<float>((i % 20) + 1) / 2.0f;
        hostX[i] = bfloat16(val);
    }
    // For 3D input [expertNum, rowLen, cols], each expert has rowLen rows.
    // groupList must reflect cumulative row counts across the flattened 2D view.
    std::vector<int32_t> hostGroupList(expertNum);
    for (int64_t i = 0; i < expertNum; i++) {
        hostGroupList[i] = static_cast<int32_t>((i + 1) * rowLen);
    }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.copyToTensor("groupList", hostGroupList.data());
    bufferManager.bindOpHandles();

    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        const auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName << " object=" << h.objectPath << " type=" << h.kernel_type
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }

    std::cout << "Calling aclrtLaunchMega..." << std::endl;
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
                                   compileOpts.mega_kernel_home + "/libprint_callback.so", plan.serializedCbCtx.data(),
                                   plan.serializedCbCtx.size());
    std::cout << "aclrtLaunchMega returned " << mega_ret << std::endl;

    aclrtSynchronizeStream(stm);

    bufferManager.copyFromTensor(hostY.data(), op_result.output(0));

    std::vector<float> hostY_expected(y_size);
    for (int64_t e = 0; e < expertNum; e++) {
        for (int64_t r = 0; r < rowLen; r++) {
            for (int64_t c = 0; c < colLen; c++) {
                int64_t idx = (e * rowLen * colLen * 2) + (r * colLen * 2) + c;
                float x_a = static_cast<float>(hostX[idx]);  // gate
                float x_b = static_cast<float>(hostX[idx + colLen]);  // up
                hostY_expected[(e * rowLen * colLen) + (r * colLen) + c] = x_a * x_b * Sigmoid(x_a);
            }
        }
    }

    int err_cnt = 0;
    const float rtol = 1e-2f;
    const float atol = 1e-3f;

    std::cout << "=== Verification ===" << std::endl;
    for (int64_t i = 0; i < y_size; i++) {
        float expected = hostY_expected[i];
        float actual = static_cast<float>(hostY[i]);

        float abs_err = std::abs(actual - expected);
        float rel_err = (expected != 0) ? abs_err / std::abs(expected) : abs_err;

        if (abs_err > atol && rel_err > rtol) {
            if (err_cnt < 5) {
                std::cout << "At " << i << " expected=" << expected << " actual=" << actual << " abs_err=" << abs_err
                          << std::endl;
            }
            err_cnt++;
        }
    }

    std::cout << "First 10 output values:" << std::endl;
    for (int i = 0; i < 10 && i < static_cast<int>(hostY.size()); i++) {
        std::cout << "  [" << i << "] = " << static_cast<float>(hostY[i]) << " (expected " << hostY_expected[i] << ")"
                  << std::endl;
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