#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>

#include "blade.h"
#include "megakernel.h"
#include "bfloat16.h"
#include "fp16_t.h"

#include "register_matmulA5_fp8_2d.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

#define ACL_CHECK(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
            fprintf(stderr, "%s:%d aclError: %d\n", __FILE__, __LINE__, __ret);             \
        }                                                                                   \
    } while (0)

// ============================================================================
// FP8 E4M3 解码
// ============================================================================
static float fp8_e4m3_to_float(uint8_t v) {
    if (v == 0x00) return 0.0f;
    if (v == 0x80) return -0.0f;
    int sign = (v & 0x80) ? -1 : 1;
    int exp = (v >> 3) & 0x0F;
    int mant = v & 0x07;
    float value;
    if (exp == 0) {
        value = (mant / 8.0f) * std::pow(2.0f, -6.0f);
    } else if (exp == 15) {
        value = (mant == 0) ? INFINITY : NAN;
    } else {
        value = (1.0f + mant / 8.0f) * std::pow(2.0f, exp - 7.0f);
    }
    return sign * value;
}

// ============================================================================
// E8M0 解码
// ============================================================================
static float e8m0_to_float(uint8_t v) {
    if (v == 0) return 1.0f;
    int exp = static_cast<int>(v) - 127;
    float scale = std::pow(2.0f, exp);
    if (std::isnan(scale) || std::isinf(scale) || scale < 1e-20f) {
        scale = 1.0f;
    }
    return scale;
}

// ============================================================================
// 量化函数
// ============================================================================
static uint8_t quantize_to_fp8_e4m3(float value) {
    float best_dist = INFINITY;
    uint8_t best_code = 0;
    for (int i = 0; i < 256; i++) {
        if ((i & 0x7F) == 0x7F) continue;
        float fp8_val = fp8_e4m3_to_float(i);
        float dist = std::fabs(value - fp8_val);
        if (dist < best_dist) {
            best_dist = dist;
            best_code = i;
        }
    }
    return best_code;
}

static uint8_t encode_e8m0_scale(int exp_val) {
    int biased = exp_val + 127;
    if (biased < 0) biased = 0;
    if (biased > 255) biased = 255;
    return (uint8_t)biased;
}

// ============================================================================
// 反量化函数
// ============================================================================
static float dequantize_fp8_e4m3(uint8_t code, float scale) {
    if (std::isnan(scale) || std::isinf(scale) || scale < 1e-20f) scale = 1.0f;
    return fp8_e4m3_to_float(code) * scale;
}

// ============================================================================
// Golden 计算: C = A × B^T
// A: [M, K], B: [N, K] (二维 N×K 布局)
// ============================================================================
static std::vector<float> computeGolden(
    const std::vector<uint8_t>& a_quant,
    const std::vector<uint8_t>& a_scale,
    const std::vector<uint8_t>& b_quant,
    const std::vector<uint8_t>& b_scale,
    int M, int K, int N, int K_blk, int K_blocks)
{
    std::vector<float> golden(M * N, 0.0f);
    
    // 反量化 A: [M, K]
    std::vector<float> a_dequant(M * K);
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) {
            int k_blk_idx = k / K_blk;
            float scale = e8m0_to_float(a_scale[m * K_blocks + k_blk_idx]);
            a_dequant[m * K + k] = dequantize_fp8_e4m3(a_quant[m * K + k], scale);
        }
    }
    
    // 反量化 B: [N, K]
    std::vector<float> b_dequant(N * K);
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            int k_blk_idx = k / K_blk;
            float scale = e8m0_to_float(b_scale[n * K_blocks + k_blk_idx]);
            b_dequant[n * K + k] = dequantize_fp8_e4m3(b_quant[n * K + k], scale);
        }
    }
    
    // 矩阵乘法: C[m][n] = sum_k(A[m][k] * B[n][k])
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += a_dequant[m * K + k] * b_dequant[n * K + k];
        }
            golden[m * N + n] = sum;
        }
    }
    
    return golden;
}

// ============================================================================
// 测试数据结构
// ============================================================================
struct TestData {
    std::vector<uint8_t> a_quant, b_quant, a_scale, b_scale;
    std::vector<float> golden;
    int M, K, N, K_blk, K_blocks;
};

static TestData generateTestData(int M, int K, int N) {
    TestData data;
    data.M = M;
    data.K = K;
    data.N = N;
    data.K_blk = 32;
    data.K_blocks = K / data.K_blk;
    
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    
    // 生成 A: [M, K]
    std::vector<float> a_fp32(M * K);
    for (size_t i = 0; i < a_fp32.size(); i++) a_fp32[i] = dist(rng);
    
    // 生成 B: [N, K]（二维 N×K 布局）
    std::vector<float> b_fp32(N * K);
    for (size_t i = 0; i < b_fp32.size(); i++) b_fp32[i] = dist(rng);
    
    // 量化 A: [M, K]
    data.a_quant.resize(M * K);
    data.a_scale.resize(M * data.K_blocks);
    for (int m = 0; m < M; m++) {
        for (int k_blk = 0; k_blk < data.K_blocks; k_blk++) {
            float max_abs = 0.0f;
            for (int kk = 0; kk < data.K_blk; kk++) {
                max_abs = std::max(max_abs, std::fabs(a_fp32[m * K + k_blk * data.K_blk + kk]));
            }
            int exp = (max_abs > 1e-12f) ? (int)std::floor(std::log2(max_abs)) - 8 : 0;
            exp = std::max(-127, std::min(127, exp));
            data.a_scale[m * data.K_blocks + k_blk] = encode_e8m0_scale(exp);
            
            float scale = std::pow(2.0f, exp);
            if (scale < 1e-20f) scale = 1.0f;
            for (int kk = 0; kk < data.K_blk; kk++) {
                data.a_quant[m * K + k_blk * data.K_blk + kk] = 
                    quantize_to_fp8_e4m3(a_fp32[m * K + k_blk * data.K_blk + kk] / scale);
            }
        }
    }
    
    // 量化 B: [N, K]
    data.b_quant.resize(N * K);
    data.b_scale.resize(N * data.K_blocks);
    for (int n = 0; n < N; n++) {
        for (int k_blk = 0; k_blk < data.K_blocks; k_blk++) {
            float max_abs = 0.0f;
            for (int kk = 0; kk < data.K_blk; kk++) {
                max_abs = std::max(max_abs, std::fabs(b_fp32[n * K + k_blk * data.K_blk + kk]));
            }
            int exp = (max_abs > 1e-12f) ? (int)std::floor(std::log2(max_abs)) - 8 : 0;
            exp = std::max(-127, std::min(127, exp));
            data.b_scale[n * data.K_blocks + k_blk] = encode_e8m0_scale(exp);
            
            float scale = std::pow(2.0f, exp);
            if (scale < 1e-20f) scale = 1.0f;
            for (int kk = 0; kk < data.K_blk; kk++) {
                data.b_quant[n * K + k_blk * data.K_blk + kk] = 
                    quantize_to_fp8_e4m3(b_fp32[n * K + k_blk * data.K_blk + kk] / scale);
    }
        }
    }
    
    // Golden
    data.golden = computeGolden(data.a_quant, data.a_scale, data.b_quant, data.b_scale,
                                 M, K, N, data.K_blk, data.K_blocks);
    
    return data;
}

// ============================================================================
// 比较函数
// ============================================================================
template <class T1, class T2>
std::vector<uint64_t> CompareData(const std::vector<T1>& result, const std::vector<T2>& expect, uint32_t K) {
    const float rtol = (K < 2048) ? (1.0f / 256) : (1.0f / 128);
    std::vector<uint64_t> errors;
    for (uint64_t i = 0; i < result.size(); ++i) {
        float diff = std::fabs((float)result[i] - (float)expect[i]);
        if (diff > rtol * std::max(1.0f, std::fabs((float)expect[i]))) {
            errors.push_back(i);
    }
    }
    return errors;
}

// ============================================================================
// Main
// ============================================================================
int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    const int M = 4, K = 2048, N = 4096;
    const int K_blk = 32;
    const int K_blocks = K / K_blk;

    std::cout << "=== MatmulA5 FP8 2D M=" << M << ", N=" << N << ", K=" << K << " ===" << std::endl;

    auto testData = generateTestData(M, K, N);

    // 数据大小
    size_t sizeA = M * K;
    size_t sizeB = N * K;  // B 是 [N, K] 二维布局
    size_t sizeScaleA = M * K_blocks;
    size_t sizeScaleB = N * K_blocks;
    size_t sizeC = M * N * sizeof(bfloat16);

    std::cout << "Data sizes: A=" << sizeA << " B=" << sizeB
              << " sA=" << sizeScaleA << " sB=" << sizeScaleB << " C=" << sizeC << std::endl;

    // Device 内存
    uint8_t *dA, *dB, *dScaleA, *dScaleB, *dC;
    ACL_CHECK(aclrtMalloc((void**)&dA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dB, sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dScaleA, sizeScaleA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dScaleB, sizeScaleB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST));

    ACL_CHECK(aclrtMemcpy(dA, sizeA, testData.a_quant.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dB, sizeB, testData.b_quant.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleA, sizeScaleA, testData.a_scale.data(), sizeScaleA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleB, sizeScaleB, testData.b_scale.data(), sizeScaleB, ACL_MEMCPY_HOST_TO_DEVICE));

    // 构建 Graph
    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {M, K}, DType::FP8_E4M3).pool(MemoryPool::External).addr(dA);
    GraphTensor inputB = gb.tensor("B", {N, K}, DType::FP8_E4M3).pool(MemoryPool::External).addr(dB);
    GraphTensor scaleATensor = gb.tensor("scaleA", {M, K_blocks}, DType::FP8_E8M0).pool(MemoryPool::External).addr(dScaleA);
    GraphTensor scaleBTensor = gb.tensor("scaleB", {N, K_blocks}, DType::FP8_E8M0).pool(MemoryPool::External).addr(dScaleB);

    auto mm = ops::matmulA5_fp8_transB(inputA, inputB, scaleATensor, scaleBTensor);
    mm.pool(MemoryPool::External).addr(dC);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    
    std::cout << "Compiling plan..." << std::endl;
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.updateTensorAddress("A", dA);
    bufferManager.updateTensorAddress("B", dB);
    bufferManager.updateTensorAddress("scaleA", dScaleA);
    bufferManager.updateTensorAddress("scaleB", dScaleB);
    bufferManager.bindOpHandles();

    aclError launchErr = aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0, true);

    if (launchErr != ACL_SUCCESS) {
        std::cerr << "aclrtLaunchMega failed: " << launchErr << std::endl;
        return 1;
    }

    ACL_CHECK(aclrtSynchronizeStream(stm));

    std::vector<bfloat16> hostC(M * N);
    ACL_CHECK(aclrtMemcpy(hostC.data(), sizeC, dC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));

    auto errors = CompareData(hostC, testData.golden, K);

    std::cout << "\n=== NPU vs CPU (First 10) ===" << std::endl;
    for (int i = 0; i < 10; i++) {
        std::cout << "  [" << i << "] NPU:" << (float)hostC[i] << " CPU:" << testData.golden[i] << std::endl;
    }

    if (errors.empty()) {
        std::cout << "\nCompare success !!!!!" << std::endl;
    } else {
        std::cerr << "\nCompare failed. Error count: " << errors.size() << std::endl;
        for (size_t i = 0; i < std::min(errors.size(), (size_t)10); i++) {
            std::cout << "  [" << errors[i] << "] NPU:" << (float)hostC[errors[i]]
                      << " CPU:" << testData.golden[errors[i]] << std::endl;
        }
    }

    ACL_CHECK(aclrtFree(dA)); ACL_CHECK(aclrtFree(dB));
    ACL_CHECK(aclrtFree(dScaleA)); ACL_CHECK(aclrtFree(dScaleB));
    ACL_CHECK(aclrtFree(dC));
    ACL_CHECK(aclrtDestroyStream(stm));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
    return errors.empty() ? 0 : 1;
}
