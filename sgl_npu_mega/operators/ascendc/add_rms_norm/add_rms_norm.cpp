#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
#include "register_add_rms_norm.h"

#include <iostream>
#include <vector>
#include <cmath>

// ============ 测试配置 ============
#define TEST_DTYPE_FP16 0
#define TEST_DTYPE_FP32 1
#define TEST_DTYPE_BF16 2

#define TEST_DTYPE TEST_DTYPE_BF16  // 改这里切换类型

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;
    int64_t M = 189, N = 6144;

#if TEST_DTYPE == TEST_DTYPE_FP16
    using TestType = half;
    DType dtype = DType::FP16;
    const char* dtypeName = "FP16";
    float rtol = 1e-2f;
#elif TEST_DTYPE == TEST_DTYPE_FP32
    using TestType = float;
    DType dtype = DType::F32;
    const char* dtypeName = "FP32";
    float rtol = 1e-5f;
#else
    using TestType = bfloat16;
    DType dtype = DType::BF16;
    const char* dtypeName = "BF16";
    float rtol = 1e-2f;
#endif

    std::cout << "=== AddRmsNorm " << dtypeName << " M=" << M << " N=" << N << " ===" << std::endl;

    GraphTensor x1 = gb.tensor("X1", {M, N}, dtype).pool(MemoryPool::Recyclable);
    GraphTensor x2 = gb.tensor("X2", {M, N}, dtype).pool(MemoryPool::Recyclable);
    GraphTensor gamma = gb.tensor("gamma", {N}, dtype).pool(MemoryPool::Recyclable);

    auto result = ops::add_rms_norm(x1, x2, gamma);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    std::vector<TestType> hostX1(M * N), hostX2(M * N), hostGamma(N), hostY(M * N), hostX(M * N);
    std::vector<float> hostRstd(M);

    for (size_t i = 0; i < hostX1.size(); i++) {
        hostX1[i] = TestType((float)((i % 20)) / 2.0f + 0.5f);
        hostX2[i] = TestType((float)((i % 15)) / 3.0f + 0.5f);
    }
    for (size_t i = 0; i < hostGamma.size(); i++) {
        hostGamma[i] = TestType(1.0f);
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("X1", hostX1.data());
    bufferManager.copyToTensor("X2", hostX2.data());
    bufferManager.copyToTensor("gamma", hostGamma.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    aclrtSynchronizeStream(stm);

    bufferManager.copyFromTensor(hostY.data(), result.outputs[0].id());
    bufferManager.copyFromTensor(hostX.data(), result.outputs[1].id());
    bufferManager.copyFromTensor(hostRstd.data(), result.outputs[2].id());

    // Golden
    const float epsilon = 1e-6f;
    std::vector<float> hostY_expected(M * N), hostX_expected(M * N), hostRstd_expected(M);
    for (int64_t row = 0; row < M; row++) {
        float sum_sq = 0.0f;
        for (int64_t col = 0; col < N; col++) {
            float add_val = (float)hostX1[row * N + col] + (float)hostX2[row * N + col];
            sum_sq += add_val * add_val;
        }
        float rstd = 1.0f / std::sqrt(sum_sq / N + epsilon);
        hostRstd_expected[row] = rstd;
        for (int64_t col = 0; col < N; col++) {
            float add_val = (float)hostX1[row * N + col] + (float)hostX2[row * N + col];
            float gamma_val = (float)hostGamma[col];
            hostX_expected[row * N + col] = add_val;
            hostY_expected[row * N + col] = add_val * gamma_val * rstd;
        }
    }

    auto verify = [&](const std::string& name, const std::vector<TestType>& actualVec,
                      const std::vector<float>& expectedVec, int64_t size) {
        int err = 0, nan_cnt = 0;
        std::cout << "=== Verifying " << name << " ===" << std::endl;
        for (int64_t i = 0; i < size; i++) {
            float actual = (float)actualVec[i];
            float expected = expectedVec[i];
            if (std::isnan(actual) || std::isinf(actual)) {
                if (nan_cnt++ < 5) std::cout << "[" << i << "] nan/inf: " << actual << std::endl;
                continue;
            }
            float abs_err = std::abs(actual - expected);
            float rel_err = (expected != 0) ? abs_err / std::abs(expected) : abs_err;
            if (abs_err > 1e-3f && rel_err > rtol) {
                if (err++ < 5) std::cout << "[" << i << "] exp=" << expected << " got=" << actual << std::endl;
            }
        }
        std::cout << name << " " << (err == 0 && nan_cnt == 0 ? "PASS!" : "FAILED!") << " errors=" << err << " nan=" << nan_cnt << std::endl;
    };

    verify("Y", hostY, hostY_expected, M * N);
    verify("X", hostX, hostX_expected, M * N);

    std::cout << "=== Verifying Rstd ===" << std::endl;
    int rstd_err = 0;
    for (int64_t row = 0; row < M; row++) {
        if (std::abs(hostRstd[row] - hostRstd_expected[row]) / hostRstd_expected[row] > rtol) {
            std::cout << "Row " << row << " exp=" << hostRstd_expected[row] << " got=" << hostRstd[row] << std::endl;
            rstd_err++;
        }
    }
    std::cout << "Rstd " << (rstd_err == 0 ? "PASS!" : "FAILED!") << std::endl;

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}