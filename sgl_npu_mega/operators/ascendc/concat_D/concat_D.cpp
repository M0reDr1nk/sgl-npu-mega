#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
// 包含最新的重命名头文件
#include "register_concat_D.h"

#include <iostream>
#include <vector>
#include <cmath>

// 【自动化测试场景切换宏】：
// 1 = 三维长尾场景： [189, 8, 512] + [189, 8, 64]   -> [189, 8, 576]   (Format: NCL)
// 2 = 二维大块场景： [256, 6144]   + [256, 6144]   -> [256, 12288]    (Format: ND)
// 3 = 二维长尾场景： [189, 6144]   + [189, 6144]   -> [189, 12288]    (Format: ND)
// 4 = 三维大块场景： [256, 8, 512] + [256, 8, 64]   -> [256, 8, 576]   (Format: NCL)
#define TEST_CASE_ID 1

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    std::vector<int64_t> x1Shape;
    std::vector<int64_t> x2Shape;

#if TEST_CASE_ID == 1
    std::cout << ">>> Running concat_D CASE 1: [189,8,512] + [189,8,64] " << std::endl;
    x1Shape = {189, 8, 512}; x2Shape = {189, 8, 64};
#elif TEST_CASE_ID == 2
    std::cout << ">>> Running concat_D CASE 2: [256,6144] + [256,6144] " << std::endl;
    x1Shape = {256, 6144}; x2Shape = {256, 6144};
#elif TEST_CASE_ID == 3
    std::cout << ">>> Running concat_D CASE 3: [189,6144] + [189,6144] " << std::endl;
    x1Shape = {189, 6144}; x2Shape = {189, 6144};
#else
    std::cout << ">>> Running concat_D CASE 4: [256,8,512] + [256,8,64] " << std::endl;
    x1Shape = {256, 8, 512}; x2Shape = {256, 8, 64};
#endif

    GraphBuilder gb;
    GraphTensor x1 = gb.tensor("X1", x1Shape, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor x2 = gb.tensor("X2", x2Shape, DType::BF16).pool(MemoryPool::Recyclable);

    // 核心接口调用重构为：ops::concat_D
    auto result = ops::concat_D_3d(x1, x2);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    size_t x1Size = 1; for(auto s : x1Shape) x1Size *= s;
    size_t x2Size = 1; for(auto s : x2Shape) x2Size *= s;
    
    uint32_t x1Col = x1Shape.back();
    uint32_t x2Col = x2Shape.back();
    uint32_t yCol  = x1Col + x2Col;
    
    size_t totalRows = x1Size / x1Col;
    size_t ySize = totalRows * yCol;

    std::vector<bfloat16> hostX1(x1Size);
    std::vector<bfloat16> hostX2(x2Size);
    std::vector<bfloat16> hostY(ySize);

    for (size_t i = 0; i < hostX1.size(); i++) hostX1[i] = (bfloat16)((float)(i % 10) + 1.0f);
    for (size_t i = 0; i < hostX2.size(); i++) hostX2[i] = (bfloat16)((float)(i % 5) + 50.0f);

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("X1", hostX1.data());
    bufferManager.copyToTensor("X2", hostX2.data());
    bufferManager.bindOpHandles();

    std::cout << "Calling aclrtLaunchMega..." << std::endl;
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    std::cout << "aclrtLaunchMega returned " << mega_ret << std::endl;

    aclError sync_ret = aclrtSynchronizeStream(stm);
    std::cout << "aclrtSynchronizeStream returned " << sync_ret << std::endl;

    bufferManager.copyFromTensor(hostY.data(), result.id());

    // CPU 端验证矩阵生成
    std::vector<float> hostY_expected(ySize);
    for (size_t r = 0; r < totalRows; r++) {
        for (size_t c = 0; c < x1Col; c++) {
            hostY_expected[r * yCol + c] = (float)hostX1[r * x1Col + c];
        }
        for (size_t c = 0; c < x2Col; c++) {
            hostY_expected[r * yCol + x1Col + c] = (float)hostX2[r * x2Col + c];
        }
    }

    int err_cnt = 0;
    std::cout << "=== Verifying concat_D Output (BF16) ===" << std::endl;
    for (size_t i = 0; i < ySize; i++) {
        float actual = (float)hostY[i];
        float expected = hostY_expected[i];

        if (std::abs(actual - expected) > 1e-3f) {
            if (err_cnt < 5) {
                std::cout << "Mismatch at index " << i 
                          << ": expected=" << expected 
                          << ", actual=" << actual << std::endl;
            }
            err_cnt++;
        }
    }

    if (!err_cnt) {
        std::cout << "Accuracy verification PASSED successfully!" << std::endl;
    } else {
        std::cout << "Accuracy FAILED! Total mismatched positions: " << err_cnt << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return err_cnt ? 1 : 0;
}
