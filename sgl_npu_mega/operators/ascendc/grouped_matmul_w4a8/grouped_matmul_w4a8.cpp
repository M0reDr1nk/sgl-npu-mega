#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

#include "register_grouped_matmul_w4a8.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <cstdio>
#include <random>
#include <thread>
#include <atomic>
#include <algorithm>

#define ACL_CHECK(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
            fprintf(stderr, "%s:%d aclError: %d\n", __FILE__, __LINE__, __ret);             \
        }                                                                                   \
    } while (0)

// ============================================================================
// FP4 E2M1 查找表 (16个值)
// ============================================================================
static float fp4_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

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
// E8M0 解码 (用于 scale 反量化)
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
static uint8_t quantize_to_fp4(float value) {
    float best_dist = INFINITY;
    uint8_t best_idx = 0;
    for (uint8_t i = 0; i < 16; i++) {
        float dist = std::fabs(value - fp4_e2m1_lut[i]);
        if (dist < best_dist) {
            best_dist = dist;
            best_idx = i;
        }
    }
    return best_idx;
}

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
// 反量化函数 (用于 CPU 端 Golden 计算)
// ============================================================================
static float dequantize_fp8_e4m3(uint8_t code, float scale) {
    if (std::isnan(scale) || std::isinf(scale) || scale < 1e-20f) {
        scale = 1.0f;
    }
    float fp8_val = fp8_e4m3_to_float(code);
    return fp8_val * scale;
}

static float dequantize_fp4(uint8_t idx, float scale) {
    if (std::isnan(scale) || std::isinf(scale) || scale < 1e-20f) {
        scale = 1.0f;
    }
    return fp4_e2m1_lut[idx] * scale;
}

// ============================================================================
// 生成量化后的 Golden (在 CPU 上模拟量化矩阵乘法)
// ScaleB 布局: [numGroups, N_pad, K_blocks/2, 2]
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

static std::vector<float> computeQuantizedGolden(
    const std::vector<uint8_t>& a_quant,
    const std::vector<uint8_t>& a_scale,
    const std::vector<uint8_t>& b_quant,
    const std::vector<uint8_t>& b_scale,
    const std::vector<int32_t>& groupListCumsum,
    int M, int K, int N, int numGroups,
    int K_blocks, int N_blocks, int K_blk, int N_blk)
{
    std::vector<float> golden(M * N, 0.0f);
    
    // 1. 反量化 A: a_quant (FP8_E4M3) × a_scale → FP32
    std::vector<float> a_dequant(M * K);
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) {
            int k_blk_idx = k / K_blk;
            float scale = e8m0_to_float(a_scale[m * K_blocks + k_blk_idx]);
            a_dequant[m * K + k] = dequantize_fp8_e4m3(a_quant[m * K + k], scale);
        }
    }
    
    // 2. 按 group 并行反量化 B (FP4 → 局部 [N, K]) 并计算矩阵乘法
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
                    int byte_col = k_inner / 2;
                    int nibble_pos = k_inner % 2;

                    int global_row = g * K_blocks * N_blocks * N_blk +
                                     k_blk * N_blocks * N_blk +
                                     n_blk * N_blk +
                                     n_inner;
                    uint8_t byte_val = b_quant[global_row * 16 + byte_col];
                    uint8_t fp4_idx = (nibble_pos == 0) ? (byte_val & 0x0F) : ((byte_val >> 4) & 0x0F);

                    float scale = e8m0_to_float(b_scale[g * N * K_blocks + n * K_blocks + k_blk]);
                    b_row[k] = dequantize_fp4(fp4_idx, scale);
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
    std::vector<float> a_fp32;
    std::vector<float> b_fp32;
    
    std::vector<uint8_t> a_quant;
    std::vector<uint8_t> b_quant;
    std::vector<uint8_t> a_scale;
    std::vector<uint8_t> b_scale;
    
    std::vector<float> golden;
    
    int M, K, N, numGroups;
    int K_pad, N_pad;
    int K_blk, N_blk;
    int K_blocks, N_blocks;
};

static TestData generateTestData(int M, int K, int N, int numGroups, 
                                  const std::vector<int64_t>& groupListSizes) {
    TestData data;
    data.M = M;
    data.K = K;
    data.N = N;
    data.numGroups = numGroups;
    
    data.K_blk = 32;
    data.N_blk = 16;
    data.K_pad = ((K + data.K_blk - 1) / data.K_blk) * data.K_blk;
    data.N_pad = ((N + data.N_blk - 1) / data.N_blk) * data.N_blk;
    data.K_blocks = data.K_pad / data.K_blk;
    data.N_blocks = data.N_pad / data.N_blk;
    
    // ✅ 构建累积值用于 CPU 计算
    std::vector<int32_t> groupListCumsum;
    groupListCumsum.reserve(numGroups);
    int cumsum = 0;
    for (int i = 0; i < numGroups; i++) {
        cumsum = (int)groupListSizes[i];
        groupListCumsum.push_back(cumsum);
    }
    
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    
    // ========================================================================
    // 1. 生成 FP32 原始数据
    // ========================================================================
    data.a_fp32.resize(M * K);
    for (size_t i = 0; i < data.a_fp32.size(); i++) {
        data.a_fp32[i] = dist(rng);
    }
    
    data.b_fp32.resize(numGroups * K * N);
    for (int g = 0; g < numGroups; g++) {
        for (int n_idx = 0; n_idx < N; n_idx++) {
            for (int k_idx = 0; k_idx < K; k_idx++) {
                data.b_fp32[g * K * N + n_idx * K + k_idx] = dist(rng);
            }
        }
    }
    
    // ========================================================================
    // 2. 量化 A: FP8_E4M3, per-row/per-block scale
    // ScaleA 布局: [M, K_blocks/2, 2]
    // ========================================================================
    data.a_quant.resize(M * K);
    data.a_scale.resize(M * data.K_blocks);
    
    for (int m = 0; m < M; m++) {
        for (int k_blk = 0; k_blk < data.K_blocks; k_blk++) {
            float max_abs = 0.0f;
            for (int kk = 0; kk < data.K_blk; kk++) {
                int k_idx = k_blk * data.K_blk + kk;
                if (k_idx < K) {
                    float val = std::fabs(data.a_fp32[m * K + k_idx]);
                    if (val > max_abs) max_abs = val;
                }
            }
            
            int exp = 0;
            if (max_abs > 1e-12f) {
                exp = (int)std::floor(std::log2(max_abs)) - 8;
                exp = std::max(-127, std::min(127, exp));
            }
            float scale = std::pow(2.0f, exp);
            if (std::isnan(scale) || std::isinf(scale) || scale < 1e-20f) {
                scale = 1.0f;
                exp = 0;
            }
            data.a_scale[m * data.K_blocks + k_blk] = encode_e8m0_scale(exp);
            
            for (int kk = 0; kk < data.K_blk; kk++) {
                int k_idx = k_blk * data.K_blk + kk;
                if (k_idx < K) {
                    float scaled = data.a_fp32[m * K + k_idx] / scale;
                    data.a_quant[m * K + k_idx] = quantize_to_fp8_e4m3(scaled);
                } else {
                    data.a_quant[m * K + k_idx] = 0;
                }
            }
        }
    }
    
    // ========================================================================
    // 3. 量化 B: FP4_E2M1, per-column/per-block scale, Weight4BitnZ 布局
    // ScaleB 布局: [numGroups, N_pad, K_blocks/2, 2]
    // ========================================================================
    int nz_flat_rows = numGroups * data.K_blocks * data.N_blocks * 16;
    int nz_flat_cols = 16;
    data.b_quant.resize(nz_flat_rows * nz_flat_cols, 0);
    
    data.b_scale.resize(numGroups * data.N_pad * data.K_blocks);
    
    for (int g = 0; g < numGroups; g++) {
        for (int n_idx = 0; n_idx < N; n_idx++) {
            int n_blk = n_idx / data.N_blk;
            int n_inner = n_idx % data.N_blk;
            
            for (int k_blk = 0; k_blk < data.K_blocks; k_blk++) {
                float max_abs = 0.0f;
                for (int kk = 0; kk < data.K_blk; kk++) {
                    int k_idx = k_blk * data.K_blk + kk;
                    if (k_idx < K) {
                        float val = std::fabs(data.b_fp32[g * K * N + n_idx * K + k_idx]);
                        if (val > max_abs) max_abs = val;
                    }
                }
                
                int exp = 0;
                if (max_abs > 1e-12f) {
                    exp = (int)std::floor(std::log2(max_abs)) - 2;
                    exp = std::max(-127, std::min(127, exp));
                }
                float scale = std::pow(2.0f, exp);
                if (std::isnan(scale) || std::isinf(scale) || scale < 1e-20f) {
                    scale = 1.0f;
                    exp = 0;
                }
                // ✅ ScaleB 布局: [numGroups, N_pad, K_blocks/2, 2]
                data.b_scale[g * data.N_pad * data.K_blocks + n_idx * data.K_blocks + k_blk] = 
                    encode_e8m0_scale(exp);
                
                for (int kk = 0; kk < data.K_blk; kk++) {
                    int k_idx = k_blk * data.K_blk + kk;
                    int k_inner = kk;
                    
                    float val = 0.0f;
                    if (k_idx < K) {
                        val = data.b_fp32[g * K * N + n_idx * K + k_idx] / scale;
                    }
                    uint8_t fp4_idx = quantize_to_fp4(val);
                    
                    int row_in_block = n_inner;
                    int col_in_block = k_inner;
                    
                    int global_row = g * data.K_blocks * data.N_blocks * 16 + 
                                    k_blk * data.N_blocks * 16 + 
                                    n_blk * 16 + 
                                    row_in_block;
                    int global_col = col_in_block;
                    
                    int byte_col = global_col / 2;
                    int nibble_pos = global_col % 2;
                    
                    uint8_t& byte_val = data.b_quant[global_row * nz_flat_cols + byte_col];
                    if (nibble_pos == 0) {
                        byte_val = (byte_val & 0xF0) | (fp4_idx & 0x0F);
                    } else {
                        byte_val = (byte_val & 0x0F) | ((fp4_idx & 0x0F) << 4);
                    }
                }
            }
        }
        
        // Padding N 的 scale
        for (int n_idx = N; n_idx < data.N_pad; n_idx++) {
            for (int k_blk = 0; k_blk < data.K_blocks; k_blk++) {
                data.b_scale[g * data.N_pad * data.K_blocks + n_idx * data.K_blocks + k_blk] = 0;
            }
        }
    }
    
    // ========================================================================
    // 4. 计算量化后的 Golden
    // ========================================================================
    data.golden = computeQuantizedGolden(
        data.a_quant,
        data.a_scale,
        data.b_quant,
        data.b_scale,
        groupListCumsum,
        M, K, N, numGroups,
        data.K_blocks, data.N_blocks,
        data.K_blk, data.N_blk
    );
    
    return data;
}

// ============================================================================
// 比较函数
// ============================================================================
template <class ElementResult, class ElementCompare>
std::vector<uint64_t> CompareData(
    const std::vector<ElementResult>& result, 
    const std::vector<ElementCompare>& expect, 
    uint32_t computeNum)
{
    const float rtolGeneral = 1.0f / 32;
    const float rtolOverThreshold = 1.0f / 16;
    float rtol = computeNum < 2048 ? rtolGeneral : rtolOverThreshold;
    
    std::vector<uint64_t> errorIndices;
    for (uint64_t i = 0; i < result.size(); ++i) {
        float actualValue = static_cast<float>(result[i]);
        float expectValue = expect[i];
        
        if (std::isnan(actualValue) || std::isinf(actualValue) ||
            std::isnan(expectValue) || std::isinf(expectValue)) {
            errorIndices.push_back(i);
            continue;
        }
        
        float diff = std::fabs(actualValue - expectValue);
        if (diff > rtol * std::max(1.0f, std::fabs(expectValue))) {
            errorIndices.push_back(i);
        }
    }
    return errorIndices;
}

// ============================================================================
// 运行测试
// ============================================================================
static int runGroupedMatmulTest(
    int M, int K, int N, int numGroups,
    const std::vector<int64_t>& groupListSizes,
    aclrtStream stream, int deviceId)
{
    using namespace blade;

    std::cout << "\n=== Test: M=" << M << " K=" << K << " N=" << N
              << " numGroups=" << numGroups << " ===" << std::endl;

    std::cout << "groupList: ";
    for (size_t i = 0; i < groupListSizes.size(); i++) 
        std::cout << groupListSizes[i] << " ";
    std::cout << std::endl;

    auto testData = generateTestData(M, K, N, numGroups, groupListSizes);
    
    int K_blocks = testData.K_blocks;
    int N_blocks = testData.N_blocks;

    size_t sizeA = M * K;
    size_t sizeB = numGroups * K_blocks * N_blocks * 16 * 16;
    size_t sizeMxScaleA = M * K_blocks;
    size_t sizeMxScaleB = numGroups * testData.N_pad * K_blocks;
    size_t sizeC = M * N * 2;  // BF16 输出
    size_t sizeGroupList = numGroups * sizeof(int64_t);
    size_t sizeExpertDepend = numGroups * sizeof(int64_t);  // 新增
    
    std::cout << "Data sizes: A=" << sizeA << " B=" << sizeB 
              << " sA=" << sizeMxScaleA << " sB=" << sizeMxScaleB 
              << " C=" << sizeC << std::endl;

    uint8_t *dGroupList, *dA, *dB, *dScaleA, *dScaleB, *dC, *dExpertDepend;
    ACL_CHECK(aclrtMalloc((void**)&dGroupList, sizeGroupList, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dB, sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dScaleA, sizeMxScaleA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dScaleB, sizeMxScaleB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dExpertDepend, sizeExpertDepend, ACL_MEM_MALLOC_HUGE_FIRST));

    ACL_CHECK(aclrtMemcpy(dA, sizeA, testData.a_quant.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dB, sizeB, testData.b_quant.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleA, sizeMxScaleA, testData.a_scale.data(), sizeMxScaleA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleB, sizeMxScaleB, testData.b_scale.data(), sizeMxScaleB, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dGroupList, sizeGroupList, groupListSizes.data(), sizeGroupList, ACL_MEMCPY_HOST_TO_DEVICE));
    
    // 初始化 expert_depend
    std::vector<int64_t> expertDepend(numGroups);
    for (int i = 0; i < numGroups; i++) {
        expertDepend[i] = i;  // 或者其他合适的值
    }
    ACL_CHECK(aclrtMemcpy(dExpertDepend, sizeExpertDepend, expertDepend.data(), sizeExpertDepend, ACL_MEMCPY_HOST_TO_DEVICE));

    GraphBuilder gb;
    
    // 输入 A: [M, K] FP8_E4M3
    GraphTensor inputA = gb.tensor("A", {M, K}, DType::FP8_E4M3)
        .pool(MemoryPool::Recyclable);
    
    // 输入 B: [numGroups, K_blocks, N_blocks, 16, 32] U8
    GraphTensor inputB = gb.tensor("B", {numGroups, K_blocks, N_blocks, 16, 32}, DType::U8)
        .pool(MemoryPool::External).addr(dB);
    
    // groupList: [numGroups] I64
    GraphTensor groupListTensor = gb.tensor("groupList", {numGroups}, DType::I64)
        .pool(MemoryPool::External).addr(dGroupList);
    
    // scaleA: [M, K_blocks/2, 2] FP8_E8M0
    GraphTensor scaleATensor = gb.tensor("scaleA", {M, K_blocks/2, 2}, DType::FP8_E8M0)
        .pool(MemoryPool::External).addr(dScaleA);
    
    // scaleB: [numGroups, N_pad, K_blocks/2, 2] FP8_E8M0
    GraphTensor scaleBTensor = gb.tensor("scaleB", {numGroups, testData.N_pad, K_blocks/2, 2}, DType::FP8_E8M0)
        .pool(MemoryPool::External).addr(dScaleB);
    
    // expert_depend: [numGroups] I64
    GraphTensor expertDependTensor = gb.tensor("expert_depend", {numGroups}, DType::I64)
        .pool(MemoryPool::External).addr(dExpertDepend);

    OpAttributes gmmAttrs;
    gmmAttrs.items["num_experts"] = static_cast<int64_t>(numGroups);

    // 传入 7 个输入：X, W, groupList, scaleA, scaleB, active_experts, expert_depend
    auto grouped_mm = blade::ops::tiled_grouped_matmul_gateup_w4a8(
        gmmAttrs, inputA, inputB, groupListTensor, scaleATensor, scaleBTensor, expertDependTensor, expertDependTensor);
    grouped_mm.output(0).pool(MemoryPool::External).addr(dC);
    grouped_mm.output(1).pool(MemoryPool::External);  // expert 输出

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize;
        if (h.tilingDataSize > 0) {
            auto* args = h.tilingDataAs<mk::operators::GroupedMatmulOpArgs>();
            std::cout << " M=" << args->M << " N=" << args->N << " K=" << args->K
                      << " numGroups=" << args->numGroups;
        }
        std::cout << std::endl;
    }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("A", testData.a_quant.data());
    bufferManager.updateTensorAddress("B", dB);
    bufferManager.updateTensorAddress("groupList", dGroupList);
    bufferManager.updateTensorAddress("scaleA", dScaleA);
    bufferManager.updateTensorAddress("scaleB", dScaleB);
    bufferManager.updateTensorAddress("expert_depend", dExpertDepend);
    bufferManager.bindOpHandles();

    aclError launchErr = aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(), 24, 2, stream,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true);

    if (launchErr != ACL_SUCCESS) {
        std::cerr << "aclrtLaunchMega failed: " << launchErr << std::endl;
        ACL_CHECK(aclrtFree(dA));
        ACL_CHECK(aclrtFree(dB));
        ACL_CHECK(aclrtFree(dC));
        ACL_CHECK(aclrtFree(dScaleA));
        ACL_CHECK(aclrtFree(dScaleB));
        ACL_CHECK(aclrtFree(dGroupList));
        ACL_CHECK(aclrtFree(dExpertDepend));
        return 1;
    }

    ACL_CHECK(aclrtSynchronizeStream(stream));

    std::vector<op::bfloat16> hostC(M * N);
    ACL_CHECK(aclrtMemcpy(hostC.data(), sizeC, dC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));

    std::vector<uint64_t> errorIndices = CompareData(hostC, testData.golden, K);
    
    std::cout << "\n=== NPU vs CPU (First 10 values) ===" << std::endl;
    int print_count = std::min(10, (int)hostC.size());
    for (int i = 0; i < print_count; ++i) {
        float npu_val = (float)hostC[i];
        float cpu_val = testData.golden[i];
        std::cout << "  [" << i << "] NPU: " << npu_val << " | CPU: " << cpu_val << std::endl;
    }
    
    std::cout << "\n=== NPU vs CPU (Last 10 values) ===" << std::endl;
    int total_elements = (int)hostC.size();
    int last_start = std::max(0, total_elements - 10);
    for (int i = last_start; i < total_elements; ++i) {
        float npu_val = (float)hostC[i];
        float cpu_val = testData.golden[i];
        int m_idx = i / N;
        int n_idx = i % N;
        std::cout << "  [" << i << "] (M=" << m_idx << ", N=" << n_idx 
                  << ") NPU: " << npu_val << " | CPU: " << cpu_val 
                  << " | diff: " << std::fabs(npu_val - cpu_val) << std::endl;
    }
    
    if (errorIndices.empty()) {
        std::cout << "Compare success !!!!!" << std::endl;
    } else {
        std::cerr << "Compare failed. Error count: " << errorIndices.size() << std::endl;
        size_t show = std::min(errorIndices.size(), (size_t)10);
        for (size_t i = 0; i < show; ++i) {
            std::cout << "Index: " << errorIndices[i] 
                      << " npu:" << (float)hostC[errorIndices[i]]
                      << " cpu:" << testData.golden[errorIndices[i]] << std::endl;
        }
    }

    ACL_CHECK(aclrtFree(dA));
    ACL_CHECK(aclrtFree(dB));
    ACL_CHECK(aclrtFree(dC));
    ACL_CHECK(aclrtFree(dScaleA));
    ACL_CHECK(aclrtFree(dScaleB));
    ACL_CHECK(aclrtFree(dGroupList));
    ACL_CHECK(aclrtFree(dExpertDepend));
    
    return errorIndices.empty() ? 0 : 1;
}

// ============================================================================
// Main
// ============================================================================
int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    PK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    PK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    int failures = 0;

    {
        const int M = 2048, K = 256, N = 6144, numGroups = 256;
        int perGroupM = 8; 
        std::vector<int64_t> groupList(numGroups);
        for (int i = 0; i < numGroups; i++) {
            groupList[i] = (i + 1) * perGroupM;
        }
        failures += runGroupedMatmulTest(M, K, N, numGroups, groupList, stm, deviceId);
    }

    std::cout << "\n============================================" << std::endl;
    if (failures == 0) {
        std::cout << "ALL TESTS PASSED" << std::endl;
    } else {
        std::cout << failures << " TEST(S) FAILED" << std::endl;
    }
    std::cout << "============================================" << std::endl;

    PK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    PK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return failures;
}