#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "register_layer_norm_v4.h"

#include <iostream>
#include <vector>
#include <cmath>

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    // ===== 混合精度：x=BF16, gamma=F32, beta=F32 =====
    int64_t M = 256;
    int64_t N = 6144;
    float epsilon = 1e-6f;

    GraphTensor x = gb.tensor("X", {M, N}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor normalizedShape = gb.tensor("normalized_shape", {1}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor gamma = gb.tensor("gamma", {N}, DType::F32).pool(MemoryPool::Recyclable);   // F32
    GraphTensor beta = gb.tensor("beta", {N}, DType::F32).pool(MemoryPool::Recyclable);      // F32

    OpAttributes attrs;
    attrs.items["epsilon"] = static_cast<double>(epsilon);

    auto result = ops::layer_norm_v4(attrs, x, normalizedShape, gamma, beta);
    int y_id = result.outputs[0].id();
    int mean_id = result.outputs[1].id();
    int rstd_id = result.outputs[2].id();

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    // ===== 准备数据：x=BF16, gamma/beta=F32 =====
    std::vector<bfloat16> hostX(M * N);
    std::vector<int32_t> hostNormalizedShape = {static_cast<int32_t>(N)};
    std::vector<float> hostGamma(N);     // F32
    std::vector<float> hostBeta(N);      // F32
    std::vector<bfloat16> hostY(M * N);  // 输出 y 是 BF16
    std::vector<float> hostMean(M);      // mean 始终 F32
    std::vector<float> hostRstd(M);      // rstd 始终 F32

    // 初始化 x (BF16)
    for (size_t i = 0; i < hostX.size(); i++) {
        hostX[i] = bfloat16((float)((i % 20)) / 2.0f + 0.5f);
    }
    // 初始化 gamma (F32)
    for (size_t i = 0; i < hostGamma.size(); i++) {
        hostGamma[i] = 1.0f;
    }
    // 初始化 beta (F32)
    for (size_t i = 0; i < hostBeta.size(); i++) {
        hostBeta[i] = 0.0f;
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("X", hostX.data());
    bufferManager.copyToTensor("normalized_shape", hostNormalizedShape.data());
    bufferManager.copyToTensor("gamma", hostGamma.data());
    bufferManager.copyToTensor("beta", hostBeta.data());
    bufferManager.bindOpHandles();

    int64_t numBlocks = std::min<int64_t>(M, 24);

    std::cout << "=== LayerNormV4 Mixed Precision Test ===" << std::endl;
    std::cout << "x: BF16, gamma: F32, beta: F32" << std::endl;
    std::cout << "Shape: M=" << M << ", N=" << N << std::endl;
    std::cout << "normalized_shape: [" << hostNormalizedShape[0] << "]" << std::endl;

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    static_cast<uint32_t>(numBlocks), 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());

    aclrtSynchronizeStream(stm);

    bufferManager.copyFromTensor(hostY.data(), y_id);
    bufferManager.copyFromTensor(hostMean.data(), mean_id);
    bufferManager.copyFromTensor(hostRstd.data(), rstd_id);

    // ===== Golden：全 F32 计算，y 模拟 BF16 截断 =====
    std::vector<float> hostY_expected(M * N);
    std::vector<float> hostMean_expected(M);
    std::vector<float> hostRstd_expected(M);
    for (int64_t row = 0; row < M; row++) {
        // 计算 mean
        float sum = 0.0f;
        for (int64_t col = 0; col < N; col++) {
            float val = static_cast<float>(hostX[row * N + col]);
            sum += val;
        }
        float mean = sum / N;
        hostMean_expected[row] = mean;

        // 计算 rstd
        float sum_sq = 0.0f;
        for (int64_t col = 0; col < N; col++) {
            float val = static_cast<float>(hostX[row * N + col]);
            float diff = val - mean;
            sum_sq += diff * diff;
        }
        float var = sum_sq / N;
        if (var < 0.0f) {
            var = 0.0f;
        }
        float rstd = 1.0f / std::sqrt(var + epsilon);
        hostRstd_expected[row] = rstd;

        // 计算 y = (x - mean) * rstd * gamma + beta
        // gamma/beta 是 F32，结果转 BF16 模拟精度损失
        for (int64_t col = 0; col < N; col++) {
            float val = static_cast<float>(hostX[row * N + col]);
            float gamma_val = hostGamma[col];   // F32
            float beta_val = hostBeta[col];      // F32
            float y_val = (val - mean) * rstd * gamma_val + beta_val;
            // 模拟 BF16 精度损失
            hostY_expected[row * N + col] = static_cast<float>(bfloat16(y_val));
        }
    }

    auto check = [&](const char* name, const std::vector<float>& actual,
                     const std::vector<float>& expected, size_t count) {
        int err_cnt = 0;
        int nan_inf_cnt = 0;
        float max_rel_err = 0.0f;
        // ===== y 的容差放宽，因为 BF16 精度较低 =====
        float rtol = (name[0] == 'y') ? 1e-1f : 1e-2f;
        float atol = (name[0] == 'y') ? 1e-2f : 1e-3f;

        for (size_t i = 0; i < count; i++) {
            float a = actual[i];
            float e = expected[i];

            if (std::isnan(a) || std::isinf(a)) {
                if (nan_inf_cnt < 5) {
                    std::cout << "[" << name << "] At " << i << " Invalid value: " << a << std::endl;
                }
                nan_inf_cnt++;
                continue;
            }

            float abs_err = std::abs(a - e);
            float rel_err = (e != 0) ? abs_err / std::abs(e) : abs_err;
            max_rel_err = std::max(max_rel_err, rel_err);

            if (abs_err > atol && rel_err > rtol) {
                if (err_cnt < 5) {
                    std::cout << "[" << name << "] At " << i << " expected=" << e
                              << ", actual=" << a
                              << ", abs_err=" << abs_err
                              << ", rel_err=" << rel_err << std::endl;
                }
                err_cnt++;
            }
        }

        std::cout << "[" << name << "] Max relative error: " << max_rel_err << std::endl;
        if (!nan_inf_cnt && !err_cnt) {
            std::cout << "[" << name << "] Accuracy verification passed!" << std::endl;
            return 0;
        } else if (nan_inf_cnt) {
            std::cout << "[" << name << "] Failed: " << nan_inf_cnt << " NaN/Inf values" << std::endl;
            return nan_inf_cnt;
        } else {
            std::cout << "[" << name << "] Accuracy failed: " << err_cnt << " values out of tolerance" << std::endl;
            return err_cnt;
        }
    };

    std::vector<float> hostY_float(M * N);
    for (size_t i = 0; i < hostY.size(); i++) {
        hostY_float[i] = static_cast<float>(hostY[i]);
    }

    std::cout << "=== LayerNormV4 Mixed Precision Test Results ===" << std::endl;

    int total_err = 0;
    total_err += check("y", hostY_float, hostY_expected, hostY_float.size());
    total_err += check("mean", hostMean, hostMean_expected, hostMean.size());
    total_err += check("rstd", hostRstd, hostRstd_expected, hostRstd.size());

    PK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    PK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return total_err > 0 ? 1 : 0;
}