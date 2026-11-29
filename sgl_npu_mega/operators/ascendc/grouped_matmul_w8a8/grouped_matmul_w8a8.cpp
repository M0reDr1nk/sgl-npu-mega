#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>
#include <thread>
#include <atomic>
#include <algorithm>

#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"
#include "fp16_t.h"

#include "register_grouped_matmul_w8a8.h"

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
// Golden 计算
// ============================================================================
template <typename Fn>
static void parallelForGroups(int numGroups, Fn&& fn) {
    unsigned hw = std::thread::hardware_concurrency();
    int numThreads = std::min(numGroups, static_cast<int>(hw > 0 ? hw : 8));
    if (numThreads <= 1) {
        fn(0, numGroups);
        return;
    }
    std::atomic<int> nextGroup{0};
    std::vector<std::thread> workers;
    workers.reserve(numThreads);
    for (int t = 0; t < numThreads; t++) {
        workers.emplace_back([&]() {
            while (true) {
                int g = nextGroup.fetch_add(1, std::memory_order_relaxed);
                if (g >= numGroups) break;
                fn(g, g + 1);
            }
        });
    }
    for (auto& w : workers) w.join();
}

static std::vector<float> computeGolden(
    const std::vector<uint8_t>& a_quant,
    const std::vector<uint8_t>& a_scale,
    const std::vector<uint8_t>& b_quant,
    const std::vector<uint8_t>& b_scale,
    const std::vector<int32_t>& groupListCumsum,
    int M, int K, int N, int numGroups,
    int K_blocks, int N_blocks)
{
    std::vector<float> golden(M * N, 0.0f);
    
    const int K_blk = 32;
    const int N_blk = 16;
    
    // 反量化 A: [M, K]
    std::vector<float> a_dequant(M * K);
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) {
            int k_blk_idx = k / K_blk;
            float scale = e8m0_to_float(a_scale[m * K_blocks + k_blk_idx]);
            a_dequant[m * K + k] = dequantize_fp8_e4m3(a_quant[m * K + k], scale);
        }
    }
    
    // 按 group 并行反量化 B（局部 [N, K] 布局以保证内层 kk 连续访存）并计算矩阵乘法
    parallelForGroups(numGroups, [&](int g_begin, int g_end) {
        std::vector<float> b_group(static_cast<size_t>(N) * K);
        for (int g = g_begin; g < g_end; g++) {
            for (int n = 0; n < N; n++) {
                int n_blk = n / N_blk;
                int n_inner = n % N_blk;
                float* b_row = &b_group[static_cast<size_t>(n) * K];
                for (int k = 0; k < K; k++) {
                    int k_blk = k / K_blk;
                    int k_inner = k % K_blk;
                    int global_row = g * K_blocks * N_blocks * N_blk +
                                     k_blk * N_blocks * N_blk +
                                     n_blk * N_blk +
                                     n_inner;
                    int offset = global_row * K_blk + k_inner;
                    float scale = e8m0_to_float(b_scale[g * N * K_blocks + n * K_blocks + k_blk]);
                    b_row[k] = dequantize_fp8_e4m3(b_quant[offset], scale);
                }
            }

            int prev = (g == 0) ? 0 : groupListCumsum[g - 1];
            int current_m = groupListCumsum[g] - prev;
            for (int i = 0; i < current_m; i++) {
                const float* a_row = &a_dequant[static_cast<size_t>(prev + i) * K];
                float* c_row = &golden[static_cast<size_t>(prev + i) * N];
                for (int j = 0; j < N; j++) {
                    const float* b_row = &b_group[static_cast<size_t>(j) * K];
                    float sum = 0.0f;
                    for (int kk = 0; kk < K; kk++) {
                        sum += a_row[kk] * b_row[kk];
                    }
                    c_row[j] = sum;
                }
            }
        }
    });
    
    return golden;
}

// ============================================================================
// 测试数据结构
// ============================================================================
struct TestData {
    std::vector<uint8_t> a_quant, b_quant, a_scale, b_scale;
    std::vector<float> golden;
    int M, K, N, numGroups;
    int K_blk, N_blk, K_blocks, N_blocks;
};

static TestData generateTestData(int M, int K, int N, int numGroups,
                                  const std::vector<int64_t>& groupListSizes) {
    TestData data;
    data.M = M;
    data.K = K;
    data.N = N;
    data.numGroups = numGroups;
    
    // ✅ 和 w4a8 一致
    data.K_blk = 32;
    data.N_blk = 16;
    data.K_blocks = K / data.K_blk;  // K/32
    data.N_blocks = (N + data.N_blk - 1) / data.N_blk;  // N/16
    
    int N_pad = data.N_blocks * data.N_blk;
    
    std::vector<int32_t> groupListCumsum(numGroups);
    for (int i = 0; i < numGroups; i++) {
        groupListCumsum[i] = (int)groupListSizes[i];
    }
    
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    
    std::vector<float> a_fp32(M * K);
    for (size_t i = 0; i < a_fp32.size(); i++) a_fp32[i] = dist(rng);
    
    // ========================================================================
    // 量化 A: [M, K]，scale 是 [M, K/32]
    // ========================================================================
    data.a_quant.resize(M * K);
    data.a_scale.resize(M * data.K_blocks);
    
    for (int m = 0; m < M; m++) {
        for (int k_blk = 0; k_blk < data.K_blocks; k_blk++) {
            float max_abs = 0.0f;
            for (int kk = 0; kk < data.K_blk; kk++) {
                int k = k_blk * data.K_blk + kk;
                if (k < K) {
                    max_abs = std::max(max_abs, std::fabs(a_fp32[m * K + k]));
                }
            }
            int exp = (max_abs > 1e-12f) ? (int)std::floor(std::log2(max_abs)) - 8 : 0;
            exp = std::max(-127, std::min(127, exp));
            data.a_scale[m * data.K_blocks + k_blk] = encode_e8m0_scale(exp);
            
            float scale = std::pow(2.0f, exp);
            if (scale < 1e-20f) scale = 1.0f;
            
            for (int kk = 0; kk < data.K_blk; kk++) {
                int k = k_blk * data.K_blk + kk;
                if (k < K) {
                    data.a_quant[m * K + k] = quantize_to_fp8_e4m3(a_fp32[m * K + k] / scale);
                } else {
                    data.a_quant[m * K + k] = 0;
                }
            }
        }
    }
    
    // ========================================================================
    // 按 group 并行生成并量化 B: [numGroups, K, N]
    // scale 是 [numGroups, N_pad, K/32]
    // NZ 布局: K_blk=32, N_blk=16
    // ========================================================================
    data.b_quant.resize(numGroups * data.K_blocks * data.N_blocks * data.N_blk * data.K_blk, 0);
    data.b_scale.resize(numGroups * N_pad * data.K_blocks);
    
    parallelForGroups(numGroups, [&](int g_begin, int g_end) {
        std::vector<float> b_group(static_cast<size_t>(N) * K);
        for (int g = g_begin; g < g_end; g++) {
            std::mt19937 g_rng(42 + static_cast<uint32_t>(g));
            std::normal_distribution<float> g_dist(0.0f, 0.3f);
            for (size_t i = 0; i < b_group.size(); i++) b_group[i] = g_dist(g_rng);

            for (int n_idx = 0; n_idx < N; n_idx++) {
                int n_blk = n_idx / data.N_blk;
                int n_inner = n_idx % data.N_blk;
                const float* b_row = &b_group[static_cast<size_t>(n_idx) * K];
                
                for (int k_blk = 0; k_blk < data.K_blocks; k_blk++) {
                    float max_abs = 0.0f;
                    for (int kk = 0; kk < data.K_blk; kk++) {
                        int k_idx = k_blk * data.K_blk + kk;
                        if (k_idx < K) {
                            max_abs = std::max(max_abs, std::fabs(b_row[k_idx]));
                        }
                    }
                    int exp = (max_abs > 1e-12f) ? (int)std::floor(std::log2(max_abs)) - 8 : 0;
                    exp = std::max(-127, std::min(127, exp));
                    data.b_scale[g * N_pad * data.K_blocks + n_idx * data.K_blocks + k_blk] = 
                        encode_e8m0_scale(exp);
                    
                    float scale = std::pow(2.0f, exp);
                    if (scale < 1e-20f) scale = 1.0f;
                    
                    int global_row = g * data.K_blocks * data.N_blocks * data.N_blk + 
                                     k_blk * data.N_blocks * data.N_blk + 
                                     n_blk * data.N_blk + 
                                     n_inner;
                    int row_offset = global_row * data.K_blk;
                    for (int kk = 0; kk < data.K_blk; kk++) {
                        int k_idx = k_blk * data.K_blk + kk;
                        float val = (k_idx < K) ? (b_row[k_idx] / scale) : 0.0f;
                        data.b_quant[row_offset + kk] = quantize_to_fp8_e4m3(val);
                    }
                }
            }
            
            // Padding N 的 scale
            for (int n_idx = N; n_idx < N_pad; n_idx++) {
                for (int k_blk = 0; k_blk < data.K_blocks; k_blk++) {
                    data.b_scale[g * N_pad * data.K_blocks + n_idx * data.K_blocks + k_blk] = 0;
                }
            }
        }
    });
    
    // Golden
    data.golden = computeGolden(data.a_quant, data.a_scale, data.b_quant, data.b_scale,
                                 groupListCumsum, M, K, N, numGroups,
                                 data.K_blocks, data.N_blocks);
    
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
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;
    PK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    const int M = 2048, K = 256, N = 6144, numGroups = 256;
    int perGroupM = 8; 
    std::vector<int64_t> groupList(numGroups);
    for (int i = 0; i < numGroups; i++) {
        groupList[i] = (i + 1) * perGroupM;
    }
    std::cout << "=== Grouped Matmul W8A8 M=" << M << ", N=" << N << ", K=" << K
              << ", numGroups=" << numGroups << " ===" << std::endl;

    auto testData = generateTestData(M, K, N, numGroups, groupList);

    int K_blocks = testData.K_blocks;
    int N_blocks = testData.N_blocks;
    int N_pad = N_blocks * testData.N_blk;

    // 数据大小
    size_t sizeA = M * K;
    size_t sizeB = numGroups * K_blocks * N_blocks * testData.N_blk * testData.K_blk;
    size_t sizeScaleA = M * K_blocks;
    size_t sizeScaleB = numGroups * N_pad * K_blocks;
    size_t sizeC = M * N * sizeof(bfloat16);
    size_t sizeGroupList = numGroups * sizeof(int64_t);

    std::cout << "Data sizes: A=" << sizeA << " B=" << sizeB
              << " sA=" << sizeScaleA << " sB=" << sizeScaleB 
              << " C=" << sizeC << std::endl;

    // Device 内存
    uint8_t *dA, *dB, *dScaleA, *dScaleB, *dC, *dGroupList;
    ACL_CHECK(aclrtMalloc((void**)&dA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dB, sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dScaleA, sizeScaleA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dScaleB, sizeScaleB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dGroupList, sizeGroupList, ACL_MEM_MALLOC_HUGE_FIRST));

    ACL_CHECK(aclrtMemcpy(dA, sizeA, testData.a_quant.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dB, sizeB, testData.b_quant.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleA, sizeScaleA, testData.a_scale.data(), sizeScaleA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleB, sizeScaleB, testData.b_scale.data(), sizeScaleB, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dGroupList, sizeGroupList, groupList.data(), sizeGroupList, ACL_MEMCPY_HOST_TO_DEVICE));

    // 构建 Graph
    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {M, K}, DType::FP8_E4M3).pool(MemoryPool::External).addr(dA);
    GraphTensor inputB = gb.tensor("B", {numGroups, K_blocks, N_blocks, testData.N_blk, testData.K_blk}, 
                                    DType::FP8_E4M3).pool(MemoryPool::External).addr(dB);
    GraphTensor groupListTensor = gb.tensor("groupList", {numGroups}, DType::I64)
        .pool(MemoryPool::External).addr(dGroupList);
    GraphTensor scaleATensor = gb.tensor("scaleA", {M, K_blocks}, DType::FP8_E8M0)
        .pool(MemoryPool::External).addr(dScaleA);
    GraphTensor scaleBTensor = gb.tensor("scaleB", {numGroups, N_pad, K_blocks}, DType::FP8_E8M0)
        .pool(MemoryPool::External).addr(dScaleB);

    OpAttributes gmmAttrs;
    gmmAttrs.items["num_experts"] = static_cast<int64_t>(numGroups);

    auto grouped_mm = blade::ops::tiled_grouped_matmul_w8a8(
        gmmAttrs, inputA, inputB, groupListTensor, scaleATensor, scaleBTensor);
    grouped_mm.pool(MemoryPool::External).addr(dC);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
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
    bufferManager.updateTensorAddress("groupList", dGroupList);
    bufferManager.updateTensorAddress("scaleA", dScaleA);
    bufferManager.updateTensorAddress("scaleB", dScaleB);
    bufferManager.bindOpHandles();

    aclError launchErr = aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true);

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
    ACL_CHECK(aclrtFree(dC)); ACL_CHECK(aclrtFree(dGroupList));
    ACL_CHECK(aclrtDestroyStream(stm));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
    return errors.empty() ? 0 : 1;
}