#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "register_layer_norm_v4_a5.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <string>

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

// 解析数据类型
blade::DType ParseDType(const char* str) {
    if (strcmp(str, "f32") == 0 || strcmp(str, "float") == 0) {
        return blade::DType::F32;
    } else if (strcmp(str, "fp16") == 0 || strcmp(str, "half") == 0) {
        return blade::DType::FP16;
    } else if (strcmp(str, "bf16") == 0) {
        return blade::DType::BF16;
    } else {
        std::cerr << "Invalid dtype: " << str << ", using bf16" << std::endl;
        return blade::DType::BF16;
    }
}

const char* DTypeToString(blade::DType dtype) {
    switch (dtype) {
        case blade::DType::F32: return "F32";
        case blade::DType::FP16: return "FP16";
        case blade::DType::BF16: return "BF16";
        default: return "Unknown";
    }
}

int main(int argc, char* argv[]) {
    using namespace blade;

    // 默认配置
    DType xDtype = DType::BF16;
    DType gammaDtype = DType::F32;
    DType betaDtype = DType::F32;
    int64_t M = 256;
    int64_t N = 6144;
    float epsilon = 1e-6f;

    // 解析命令行参数
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            xDtype = ParseDType(argv[++i]);
        } else if (strcmp(argv[i], "-g") == 0 && i + 1 < argc) {
            gammaDtype = ParseDType(argv[++i]);
        } else if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            betaDtype = ParseDType(argv[++i]);
        } else if (strcmp(argv[i], "-M") == 0 && i + 1 < argc) {
            M = std::stoll(argv[++i]);
        } else if (strcmp(argv[i], "-N") == 0 && i + 1 < argc) {
            N = std::stoll(argv[++i]);
        } else if (strcmp(argv[i], "-e") == 0 && i + 1 < argc) {
            epsilon = std::stof(argv[++i]);
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            std::cout << "Usage: " << argv[0] << " [options]" << std::endl;
            std::cout << "  -x <f32|fp16|bf16>  Input x dtype (default: bf16)" << std::endl;
            std::cout << "  -g <f32|fp16|bf16>  Gamma weight dtype (default: f32)" << std::endl;
            std::cout << "  -b <f32|fp16|bf16>  Beta weight dtype (default: f32)" << std::endl;
            std::cout << "  -M <rows>            Number of rows (default: 256)" << std::endl;
            std::cout << "  -N <cols>            Number of cols (default: 6144)" << std::endl;
            std::cout << "  -e <epsilon>         Epsilon (default: 1e-6)" << std::endl;
            std::cout << "  -h, --help           Show this help" << std::endl;
            return 0;
        }
    }

    std::cout << "=== LayerNormV4 A5 Test ===" << std::endl;
    std::cout << "x: " << DTypeToString(xDtype) 
              << ", gamma: " << DTypeToString(gammaDtype)
              << ", beta: " << DTypeToString(betaDtype) << std::endl;
    std::cout << "Shape: M=" << M << ", N=" << N << std::endl;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    GraphTensor x = gb.tensor("X", {M, N}, xDtype).pool(MemoryPool::Recyclable);
    GraphTensor normalizedShape = gb.tensor("normalized_shape", {1}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor gamma = gb.tensor("gamma", {N}, gammaDtype).pool(MemoryPool::Recyclable);
    GraphTensor beta = gb.tensor("beta", {N}, betaDtype).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["epsilon"] = static_cast<double>(epsilon);

    auto result = ops::layer_norm_v4_a5(attrs, x, normalizedShape, gamma, beta);
    int y_id = result.outputs[0].id();
    int mean_id = result.outputs[1].id();
    int rstd_id = result.outputs[2].id();

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    // 准备数据 - 根据类型分配
    std::vector<int32_t> hostNormalizedShape = {static_cast<int32_t>(N)};
    std::vector<float> hostMean(M);
    std::vector<float> hostRstd(M);

    // 输入 x
    std::vector<float> hostX_f32;
    std::vector<half> hostX_fp16;
    std::vector<bfloat16> hostX_bf16;

    // gamma
    std::vector<float> hostGamma_f32;
    std::vector<half> hostGamma_fp16;
    std::vector<bfloat16> hostGamma_bf16;

    // beta
    std::vector<float> hostBeta_f32;
    std::vector<half> hostBeta_fp16;
    std::vector<bfloat16> hostBeta_bf16;

    // 输出 y
    std::vector<float> hostY_f32;
    std::vector<half> hostY_fp16;
    std::vector<bfloat16> hostY_bf16;

    // 分配内存
    if (xDtype == DType::F32) {
        hostX_f32.resize(M * N);
        hostY_f32.resize(M * N);
    } else if (xDtype == DType::FP16) {
        hostX_fp16.resize(M * N);
        hostY_fp16.resize(M * N);
    } else {
        hostX_bf16.resize(M * N);
        hostY_bf16.resize(M * N);
    }

    if (gammaDtype == DType::F32) {
        hostGamma_f32.resize(N);
    } else if (gammaDtype == DType::FP16) {
        hostGamma_fp16.resize(N);
    } else {
        hostGamma_bf16.resize(N);
    }

    if (betaDtype == DType::F32) {
        hostBeta_f32.resize(N);
    } else if (betaDtype == DType::FP16) {
        hostBeta_fp16.resize(N);
    } else {
        hostBeta_bf16.resize(N);
    }

    // 初始化数据
    for (size_t i = 0; i < M * N; i++) {
        float val = (float)((i % 20)) / 2.0f + 0.5f;
        if (xDtype == DType::F32) {
            hostX_f32[i] = val;
        } else if (xDtype == DType::FP16) {
            hostX_fp16[i] = half(val);
        } else {
            hostX_bf16[i] = bfloat16(val);
        }
    }

    for (size_t i = 0; i < N; i++) {
        if (gammaDtype == DType::F32) {
            hostGamma_f32[i] = 1.0f;
        } else if (gammaDtype == DType::FP16) {
            hostGamma_fp16[i] = half(1.0f);
        } else {
            hostGamma_bf16[i] = bfloat16(1.0f);
        }

        if (betaDtype == DType::F32) {
            hostBeta_f32[i] = 0.0f;
        } else if (betaDtype == DType::FP16) {
            hostBeta_fp16[i] = half(0.0f);
        } else {
            hostBeta_bf16[i] = bfloat16(0.0f);
        }
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();

    // 拷贝输入
    if (xDtype == DType::F32) {
        bufferManager.copyToTensor("X", hostX_f32.data());
    } else if (xDtype == DType::FP16) {
        bufferManager.copyToTensor("X", hostX_fp16.data());
    } else {
        bufferManager.copyToTensor("X", hostX_bf16.data());
    }

    bufferManager.copyToTensor("normalized_shape", hostNormalizedShape.data());

    if (gammaDtype == DType::F32) {
        bufferManager.copyToTensor("gamma", hostGamma_f32.data());
    } else if (gammaDtype == DType::FP16) {
        bufferManager.copyToTensor("gamma", hostGamma_fp16.data());
    } else {
        bufferManager.copyToTensor("gamma", hostGamma_bf16.data());
    }

    if (betaDtype == DType::F32) {
        bufferManager.copyToTensor("beta", hostBeta_f32.data());
    } else if (betaDtype == DType::FP16) {
        bufferManager.copyToTensor("beta", hostBeta_fp16.data());
    } else {
        bufferManager.copyToTensor("beta", hostBeta_bf16.data());
    }

    bufferManager.bindOpHandles();

    int64_t numBlocks = std::min<int64_t>(M, 24);

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    static_cast<uint32_t>(numBlocks), 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());

    aclrtSynchronizeStream(stm);

    // 拷贝输出
    if (xDtype == DType::F32) {
        bufferManager.copyFromTensor(hostY_f32.data(), y_id);
    } else if (xDtype == DType::FP16) {
        bufferManager.copyFromTensor(hostY_fp16.data(), y_id);
    } else {
        bufferManager.copyFromTensor(hostY_bf16.data(), y_id);
    }

    bufferManager.copyFromTensor(hostMean.data(), mean_id);
    bufferManager.copyFromTensor(hostRstd.data(), rstd_id);

    // 计算期望值
    std::vector<float> hostY_expected(M * N);
    std::vector<float> hostMean_expected(M);
    std::vector<float> hostRstd_expected(M);

    for (int64_t row = 0; row < M; row++) {
        float sum = 0.0f;
        for (int64_t col = 0; col < N; col++) {
            float val;
            if (xDtype == DType::F32) {
                val = hostX_f32[row * N + col];
            } else if (xDtype == DType::FP16) {
                val = static_cast<float>(hostX_fp16[row * N + col]);
            } else {
                val = static_cast<float>(hostX_bf16[row * N + col]);
            }
            sum += val;
        }
        float mean = sum / N;
        hostMean_expected[row] = mean;

        float sum_sq = 0.0f;
        for (int64_t col = 0; col < N; col++) {
            float val;
            if (xDtype == DType::F32) {
                val = hostX_f32[row * N + col];
            } else if (xDtype == DType::FP16) {
                val = static_cast<float>(hostX_fp16[row * N + col]);
            } else {
                val = static_cast<float>(hostX_bf16[row * N + col]);
            }
            float diff = val - mean;
            sum_sq += diff * diff;
        }
        float var = sum_sq / N;
        float rstd = 1.0f / std::sqrt(var + epsilon);
        hostRstd_expected[row] = rstd;

        for (int64_t col = 0; col < N; col++) {
            float val;
            if (xDtype == DType::F32) {
                val = hostX_f32[row * N + col];
            } else if (xDtype == DType::FP16) {
                val = static_cast<float>(hostX_fp16[row * N + col]);
            } else {
                val = static_cast<float>(hostX_bf16[row * N + col]);
            }

            float gamma_val, beta_val;
            if (gammaDtype == DType::F32) {
                gamma_val = hostGamma_f32[col];
            } else if (gammaDtype == DType::FP16) {
                gamma_val = static_cast<float>(hostGamma_fp16[col]);
            } else {
                gamma_val = static_cast<float>(hostGamma_bf16[col]);
            }

            if (betaDtype == DType::F32) {
                beta_val = hostBeta_f32[col];
            } else if (betaDtype == DType::FP16) {
                beta_val = static_cast<float>(hostBeta_fp16[col]);
            } else {
                beta_val = static_cast<float>(hostBeta_bf16[col]);
            }

            float y_val = (val - mean) * rstd * gamma_val + beta_val;

            // 根据输出类型截断
            if (xDtype == DType::F32) {
                hostY_expected[row * N + col] = y_val;
            } else if (xDtype == DType::FP16) {
                hostY_expected[row * N + col] = static_cast<float>(half(y_val));
            } else {
                hostY_expected[row * N + col] = static_cast<float>(bfloat16(y_val));
            }
        }
    }

    // 验证
    auto check = [&](const char* name, const std::vector<float>& actual,
                     const std::vector<float>& expected, size_t count) {
        int err_cnt = 0;
        int nan_inf_cnt = 0;
        float max_rel_err = 0.0f;
        float rtol = (name[0] == 'y') ? 1e-1f : 1e-2f;
        float atol = (name[0] == 'y') ? 1e-2f : 1e-3f;

        for (size_t i = 0; i < count; i++) {
            float a = actual[i];
            float e = expected[i];

            if (std::isnan(a) || std::isinf(a)) {
                nan_inf_cnt++;
                continue;
            }

            float abs_err = std::abs(a - e);
            float rel_err = (std::abs(e) > 1e-6f) ? abs_err / std::abs(e) : abs_err;
            max_rel_err = std::max(max_rel_err, rel_err);

            // 修复：使用 OR 而不是 AND
            if (abs_err > atol || rel_err > rtol) {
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
        } else {
            std::cout << "[" << name << "] Accuracy failed: " 
                      << nan_inf_cnt << " NaN/Inf, " << err_cnt << " out of tolerance" << std::endl;
            return nan_inf_cnt + err_cnt;
        }
    };

    // 转换输出为 float
    std::vector<float> hostY_float(M * N);
    if (xDtype == DType::F32) {
        hostY_float = hostY_f32;
    } else if (xDtype == DType::FP16) {
        for (size_t i = 0; i < hostY_float.size(); i++) {
            hostY_float[i] = static_cast<float>(hostY_fp16[i]);
        }
    } else {
        for (size_t i = 0; i < hostY_float.size(); i++) {
            hostY_float[i] = static_cast<float>(hostY_bf16[i]);
        }
    }

    std::cout << "=== Test Results ===" << std::endl;

    int total_err = 0;
    total_err += check("y", hostY_float, hostY_expected, hostY_float.size());
    total_err += check("mean", hostMean, hostMean_expected, hostMean.size());
    total_err += check("rstd", hostRstd, hostRstd_expected, hostRstd.size());

    PK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    PK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return total_err > 0 ? 1 : 0;
}