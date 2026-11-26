#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;

#include "register_add.h"

#include <iostream>
#include <stdexcept>
#include <vector>
#include <cmath>
#include <algorithm>

#define TEST_DTYPE 3
#define TEST_SCENARIO 2  // 3=测试一维 x2 广播

#if TEST_DTYPE == 1
    using TestType = half;
    #define DTYPE_NAME "FP16"
    #define MK_DTYPE DType::FP16
    #define IS_INTEGRAL 0
    inline float toFloat(TestType v) { return (float)v; }
    inline TestType fromFloat(float v) { return (TestType)v; }
#elif TEST_DTYPE == 2
    using TestType = float;
    #define DTYPE_NAME "FP32"
    #define MK_DTYPE DType::F32
    #define IS_INTEGRAL 0
    inline float toFloat(TestType v) { return v; }
    inline TestType fromFloat(float v) { return v; }
#elif TEST_DTYPE == 3
    using TestType = bfloat16;
    #define DTYPE_NAME "BF16"
    #define MK_DTYPE DType::BF16
    #define IS_INTEGRAL 0
    inline float toFloat(TestType v) { return (float)v; }
    inline TestType fromFloat(float v) { return (TestType)v; }
#elif TEST_DTYPE == 4
    using TestType = int32_t;
    #define DTYPE_NAME "INT32"
    #define MK_DTYPE DType::I32
    #define IS_INTEGRAL 1
    inline double toDouble(TestType v) { return (double)v; }
    inline TestType fromInt(int64_t v) { return (TestType)v; }
#else
    using TestType = int64_t;
    #define DTYPE_NAME "INT64"
    #define MK_DTYPE DType::I64
    #define IS_INTEGRAL 1
    inline double toDouble(TestType v) { return (double)v; }
    inline TestType fromInt(int64_t v) { return (TestType)v; }
#endif

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t M = 256;
    int64_t N = 6144;

#if TEST_SCENARIO == 1
    int64_t M2 = 1;
    std::cout << ">>> Running SCENARIO 1: Broadcast Mode ([M, N] + [1, N]) | Type: " << DTYPE_NAME << " <<<" << std::endl;
    GraphTensor x1 = gb.tensor("X1", {M, N}, MK_DTYPE).pool(MemoryPool::Recyclable);
    GraphTensor x2 = gb.tensor("X2", {M2, N}, MK_DTYPE).pool(MemoryPool::Recyclable);
#elif TEST_SCENARIO == 2
    int64_t M2 = 256;
    std::cout << ">>> Running SCENARIO 2: Same Shape Mode ([M, N] + [M, N]) | Type: " << DTYPE_NAME << " <<<" << std::endl;
    GraphTensor x1 = gb.tensor("X1", {M, N}, MK_DTYPE).pool(MemoryPool::Recyclable);
    GraphTensor x2 = gb.tensor("X2", {M2, N}, MK_DTYPE).pool(MemoryPool::Recyclable);
#else
    // SCENARIO 3: 一维广播 [N]
    std::cout << ">>> Running SCENARIO 3: 1D Broadcast Mode ([M, N] + [N]) | Type: " << DTYPE_NAME << " <<<" << std::endl;
    GraphTensor x1 = gb.tensor("X1", {M, N}, MK_DTYPE).pool(MemoryPool::Recyclable);
    GraphTensor x2 = gb.tensor("X2", {N}, MK_DTYPE).pool(MemoryPool::Recyclable);  // 一维
#endif

    auto result = ops::add(x1, x2);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        const auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }
    std::cout << "TileGraph: nodes=" << plan.tileGraph.nodes.size()
              << " edges=" << plan.tileGraph.edges.size() << std::endl;

    // 生成测试数据
    std::vector<TestType> hostX1(M * N);
    std::vector<TestType> hostX2((TEST_SCENARIO == 3) ? N : (TEST_SCENARIO == 1 ? N : M * N));
    std::vector<TestType> hostY(M * N);

    for (size_t i = 0; i < hostX1.size(); i++) {
#if IS_INTEGRAL == 1
        hostX1[i] = fromInt((int64_t)(i % 50) + 1);
#else
        hostX1[i] = fromFloat((float)((i % 20)) / 2.0f + 0.5f);
#endif
    }
    for (size_t i = 0; i < hostX2.size(); i++) {
#if IS_INTEGRAL == 1
        hostX2[i] = fromInt((int64_t)(i % 30) + 5);
#else
        hostX2[i] = fromFloat((float)((i % 15)) / 3.0f + 0.2f);
#endif
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("X1", hostX1.data());
    bufferManager.copyToTensor("X2", hostX2.data());
    aclrtSynchronizeDevice();  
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

    // Golden 值计算
    std::vector<double> hostY_expected(M * N);
    bool is1DBroadcast = (TEST_SCENARIO == 3);
    bool is2DBroadcast = (TEST_SCENARIO == 1);

    for (int64_t row = 0; row < M; row++) {
        for (int64_t col = 0; col < N; col++) {
            int64_t x2RowIdx;
            if (is1DBroadcast) {
                x2RowIdx = 0;      // 一维直接取 col
            } else if (is2DBroadcast) {
                x2RowIdx = 0;
            } else {
                x2RowIdx = row;
            }

#if IS_INTEGRAL == 1
            double x1Val = toDouble(hostX1[row * N + col]);
            double x2Val = (is1DBroadcast) ? toDouble(hostX2[col]) : toDouble(hostX2[x2RowIdx * N + col]);
            hostY_expected[row * N + col] = x1Val + x2Val;
#else
            float x1Val = toFloat(hostX1[row * N + col]);
            float x2Val = (is1DBroadcast) ? toFloat(hostX2[col]) : toFloat(hostX2[x2RowIdx * N + col]);
            float raw_sum = x1Val + x2Val;
            hostY_expected[row * N + col] = (double)toFloat(fromFloat(raw_sum));
#endif
        }
    }

    // 验证
    int err_cnt = 0;
    int nan_inf_cnt = 0;

#if IS_INTEGRAL == 1
    const double rtol = 0.0;
    const double atol = 0.0;
#else
    const double rtol = 1e-3;
    const double atol = 1e-3;
#endif

    std::cout << "=== Verifying Y output (" << DTYPE_NAME << ") ===" << std::endl;
    for (int64_t i = 0; i < M * N; i++) {
        
#if IS_INTEGRAL == 1
        double actual = toDouble(hostY[i]);
#else
        double actual = (double)toFloat(hostY[i]);
        if (std::isnan(actual) || std::isinf(actual)) {
            if (nan_inf_cnt < 5) {
                std::cout << "At " << i << " Invalid value: " << actual << std::endl;
            }
            nan_inf_cnt++;
            if (nan_inf_cnt > 10) break;
            continue;
        }
#endif
        double expected = hostY_expected[i];
        double abs_err = std::abs(actual - expected);
        double rel_err = (expected != 0) ? abs_err / std::abs(expected) : abs_err;

        if (abs_err > atol && rel_err > rtol) {
            if (err_cnt < 5) {
                std::cout << "At " << i << " expected=" << expected
                          << ", actual=" << actual
                          << ", abs_err=" << abs_err
                          << ", rel_err=" << rel_err << std::endl;
            }
            err_cnt++;
        }
    }

    if (!nan_inf_cnt && !err_cnt) {
        std::cout << "Accuracy verification passed for " << DTYPE_NAME << "!" << std::endl;
    } else if (nan_inf_cnt) {
        std::cout << "Failed: " << nan_inf_cnt << " NaN/Inf values" << std::endl;
    } else {
        std::cout << "Accuracy failed: " << err_cnt << " values out of tolerance" << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (nan_inf_cnt || err_cnt) ? 1 : 0;
}