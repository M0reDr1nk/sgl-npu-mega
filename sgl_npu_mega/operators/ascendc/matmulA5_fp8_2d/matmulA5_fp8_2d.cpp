#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <random>

#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"
#include "fp16_t.h"

#include "register_matmulA5_fp8_2d.h"

// [Bug-B repro] all_reduce op declaration for the optional matmul -> AR path.
// The all_reduce/register include dir is added in mk_add_example_with_shmem.
#include "register_all_reduce.h"

// [Bug-B repro] quant producer for the dynamic_mx_quant -> matmul -> AR path.
#include "register_dynamic_mx_quant.h"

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
    // e4m3fn semantics (matches the device quantizer and the catlass MMA):
    // only 0x7F / 0xFF are NaN, there is no infinity, and the exp==15
    // codes 0x78..0x7E / 0xF8..0xFE are large finite values (256..448).
    // The device quantizer saturates group maxima into this range.
    if (v == 0x7F || v == 0xFF) return NAN;
    int sign = (v & 0x80) ? -1 : 1;
    int exp = (v >> 3) & 0x0F;
    int mant = v & 0x07;
    float value;
    if (exp == 0) {
        value = (mant / 8.0f) * std::pow(2.0f, -6.0f);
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
    data.K_blocks = (K + data.K_blk - 1) / data.K_blk;
    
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

#ifdef ENABLE_PLATFORM_A5
// [Bug-B repro] shmem init for the optional matmul -> all_reduce path.
// Mirrors InitShmem() from all_reduce/all_reduce.cpp.
#include "host/data_plane/shmem_host_cc.h"
#include "host/shmem_host_def.h"
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"

static void *g_shmemPtr = nullptr;

static bool arShmemInit() {
    shmem_init_attr_t attrs;
    memset(&attrs, 0, sizeof(attrs));
    attrs.my_pe = 0;
    attrs.n_pes = 1;
    strncpy(attrs.ip_port, "tcp://127.0.0.1:8789", sizeof(attrs.ip_port) - 1);
    attrs.local_mem_size = 1024UL * 1024UL * 1024UL;
    int attrVersion = (1 << 16) + sizeof(aclshmemx_init_attr_t);
    attrs.option_attr = {attrVersion, ACLSHMEM_DATA_OP_MTE, 10000, 10000, 10000};
    if (aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attrs) != ACLSHMEM_SUCCESS) {
        std::cerr << "aclshmemx_init_attr failed" << std::endl;
        return false;
    }
    constexpr size_t kBlockMbSize = 100UL * 1024UL * 1024UL;
    g_shmemPtr = aclshmem_malloc((attrs.local_mem_size / kBlockMbSize) * kBlockMbSize);
    return g_shmemPtr != nullptr;
}
#endif

// ============================================================================
// Main
// ============================================================================
int main(int argc, char* argv[]) {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;
    PK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    // Usage: matmulA5_fp8_2d_exe [M] [N] [K] [tile_count] [use_all_reduce] [ar_force_tiles] [use_quant]
    // Defaults reproduce the historical M=4, N=4096, K=2048 case.
    const int M = (argc > 1) ? std::stoi(argv[1]) : 4;
    const int N = (argc > 2) ? std::stoi(argv[2]) : 4096;
    const int K = (argc > 3) ? std::stoi(argv[3]) : 2048;
    const int64_t totalTilesHint = (argc > 4) ? std::stoi(argv[4]) : -1;
    // [Bug-B repro] ar_force_tiles: split the all_reduce output into this many
    // tiles (rank_size stays 1). With >=2 AR tiles the star reducer inserts a
    // tileId=1 virtual node (unconditional bring) on the matmul->AR edge,
    // matching the full-network graph shape that the 1-tile AR never hits.
    const int arForceTiles = (argc > 6) ? std::stoi(argv[6]) : 0;
    // [Bug-B repro] quant producer mode: X(bf16) -> dynamic_mx_quant -> (y, scale)
    // -> matmul -> AR, mirroring the network's o_proj producer chain. The matmul
    // then reads its A/scaleA from on-device quant outputs instead of host
    // buffers, exercising the quant->matmul scheduling path.
    const bool useQuant = (argc > 7) ? (std::stoi(argv[7]) != 0) : false;
#ifdef ENABLE_PLATFORM_A5
    const bool useAllReduce = (argc > 5) ? (std::stoi(argv[5]) != 0) : false;
    if (useAllReduce && !arShmemInit()) {
        std::cerr << "shmem init failed" << std::endl;
        return 1;
    }
#else
    const bool useAllReduce = false;
#endif
    // MX scale group size: MX_SCALE_GROUP_NUM=32 in catlass_a5
    // (catlass.hpp) - one e8m0 scale per 32 K-elements. The kernel-side
    // README's "(m, ceil(k/64), 2)" notation flattens to the same [m, k/32]
    // compact layout (2 scales packed per C0).
    const int K_blk = 32;
    const int K_blocks = (K + K_blk - 1) / K_blk;

    std::cout << "=== MatmulA5 FP8 2D M=" << M << ", N=" << N << ", K=" << K
              << (useQuant ? " [+quant]" : "")
              << (useAllReduce ? " [+all_reduce]" : "")
              << (useAllReduce && arForceTiles > 0
                      ? " [ar_tiles=" + std::to_string(arForceTiles) + "]"
                      : "")
              << " ===" << std::endl;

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
    uint8_t *dAR = nullptr;
    if (useAllReduce) {
        ACL_CHECK(aclrtMalloc((void**)&dAR, sizeC, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // [Bug-B repro] quant-mode buffers: bf16 input X plus the on-device
    // quantizer's fp8/scale outputs (bound as External so we can read them
    // back and recompute the golden from what the device actually produced).
    uint8_t *dX = nullptr, *dYq = nullptr, *dYscale = nullptr;
    if (useQuant) {
        ACL_CHECK(aclrtMalloc((void**)&dX, sizeA * sizeof(bfloat16), ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc((void**)&dYq, sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc((void**)&dYscale, sizeScaleA, ACL_MEM_MALLOC_HUGE_FIRST));
        std::vector<bfloat16> hostX(static_cast<size_t>(M) * K);
        {
            std::mt19937 rng(42);
            std::normal_distribution<float> dist(0.0f, 0.3f);
            for (size_t i = 0; i < hostX.size(); i++) {
                hostX[i] = bfloat16(dist(rng));
            }
        }
        ACL_CHECK(aclrtMemcpy(dX, sizeA * sizeof(bfloat16), hostX.data(),
                              sizeA * sizeof(bfloat16), ACL_MEMCPY_HOST_TO_DEVICE));
    }

    ACL_CHECK(aclrtMemcpy(dA, sizeA, testData.a_quant.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dB, sizeB, testData.b_quant.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleA, sizeScaleA, testData.a_scale.data(), sizeScaleA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleB, sizeScaleB, testData.b_scale.data(), sizeScaleB, ACL_MEMCPY_HOST_TO_DEVICE));

    // 构建 Graph
    GraphBuilder gb;
    GraphTensor inputB = gb.tensor("B", {N, K}, DType::FP8_E4M3).pool(MemoryPool::External).addr(dB);
    GraphTensor scaleBTensor = gb.tensor("scaleB", {N, K_blocks}, DType::FP8_E8M0).pool(MemoryPool::External).addr(dScaleB);

    GraphTensor inputA, scaleATensor;
    int quantYId = -1;
    int quantScaleId = -1;
    if (useQuant) {
        GraphTensor inputX = gb.tensor("X", {M, K}, DType::BF16).pool(MemoryPool::External).addr(dX);
        auto quant = ops::dynamic_mx_quant(inputX);
        inputA = quant[0].pool(MemoryPool::External).addr(dYq);
        scaleATensor = quant[1].pool(MemoryPool::External).addr(dYscale);
        quantYId = inputA.id();
        quantScaleId = scaleATensor.id();
    } else {
        inputA = gb.tensor("A", {M, K}, DType::FP8_E4M3).pool(MemoryPool::External).addr(dA);
        scaleATensor = gb.tensor("scaleA", {M, K_blocks}, DType::FP8_E8M0).pool(MemoryPool::External).addr(dScaleA);
    }

    if (totalTilesHint >= 1) {
        blade::OpAttributes attrs;
        attrs.items["tile_count"] = totalTilesHint;
        auto result = ops::matmulA5_fp8_transB(attrs, inputA, inputB, scaleATensor, scaleBTensor);
        std::cout << "[fp8_2d-exe] tile_count=" << totalTilesHint << std::endl;
        if (useAllReduce) {
            blade::OpAttributes arAttrs;
            arAttrs.items["rank"] = static_cast<int64_t>(0);
            arAttrs.items["rank_size"] = static_cast<int64_t>(1);
            if (arForceTiles > 0) {
                arAttrs.items["force_tiles"] = static_cast<int64_t>(arForceTiles);
            }
            ops::all_reduce(arAttrs, result).pool(MemoryPool::External).addr(dAR);
        } else {
            result.pool(MemoryPool::External).addr(dC);
        }
    } else {
        auto mm = ops::matmulA5_fp8_transB(inputA, inputB, scaleATensor, scaleBTensor);
        if (useAllReduce) {
            blade::OpAttributes arAttrs;
            arAttrs.items["rank"] = static_cast<int64_t>(0);
            arAttrs.items["rank_size"] = static_cast<int64_t>(1);
            if (arForceTiles > 0) {
                arAttrs.items["force_tiles"] = static_cast<int64_t>(arForceTiles);
            }
            ops::all_reduce(arAttrs, mm).pool(MemoryPool::External).addr(dAR);
        } else {
            mm.pool(MemoryPool::External).addr(dC);
        }
    }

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
#ifdef ENABLE_PLATFORM_A5
    if (useAllReduce && g_shmemPtr) {
        // AR workspaces: stage_shmem in ShmemRecyclable, sync_shmem in ShmemPersistent.
        constexpr size_t kBlockMbSize = 100UL * 1024UL * 1024UL;
        bufferManager.setShmemMemory(g_shmemPtr, static_cast<int>(1024UL * 1024UL * 1024UL / kBlockMbSize * kBlockMbSize));
    }
#endif
    bufferManager.allocate();
    if (!useQuant) {
        bufferManager.updateTensorAddress("A", dA);
        bufferManager.updateTensorAddress("scaleA", dScaleA);
    }
    bufferManager.updateTensorAddress("B", dB);
    bufferManager.updateTensorAddress("scaleB", dScaleB);
    bufferManager.bindOpHandles();

    if (useQuant) {
        std::cout << "[quant-bind] y resolved=" << bufferManager.devicePtr(quantYId)
                  << " (expect " << (void*)dYq << "), scale resolved="
                  << bufferManager.devicePtr(quantScaleId)
                  << " (expect " << (void*)dYscale << ")" << std::endl;
    }

    aclError launchErr = aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true);

    if (launchErr != ACL_SUCCESS) {
        std::cerr << "aclrtLaunchMega failed: " << launchErr << std::endl;
        return 1;
    }

    ACL_CHECK(aclrtSynchronizeStream(stm));

    uint8_t *resultBuf = useAllReduce ? dAR : dC;
    std::vector<bfloat16> hostC(M * N);
    ACL_CHECK(aclrtMemcpy(hostC.data(), sizeC, resultBuf, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));

    // In quant mode the golden must be computed from what the DEVICE
    // quantizer actually produced, not from the host quantization.
    // Read back through the BufferManager so the source address matches
    // whatever buffer the quantizer actually wrote (External or pool).
    std::vector<float> golden = testData.golden;
    if (useQuant) {
        std::vector<uint8_t> devAQ(sizeA), devAScale(sizeScaleA);
        const void *yPtr = bufferManager.devicePtr(quantYId);
        const void *sPtr = bufferManager.devicePtr(quantScaleId);
        ACL_CHECK(aclrtMemcpy(devAQ.data(), sizeA, yPtr, sizeA, ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(devAScale.data(), sizeScaleA, sPtr, sizeScaleA, ACL_MEMCPY_DEVICE_TO_HOST));
        size_t trueNan = 0;
        size_t largeFinite = 0;
        for (uint8_t c : devAQ) {
            if (c == 0x7F || c == 0xFF) {
                trueNan++;
            } else if (((c >> 3) & 0x0F) == 0x0F) {
                largeFinite++;
            }
        }
        std::cout << "[quant-readback] decoder=e4m3fn v2 y from " << yPtr << ":";
        for (size_t i = 0; i < 16 && i < devAQ.size(); ++i) {
            std::cout << ' ' << std::hex << std::setw(2) << std::setfill('0')
                      << static_cast<int>(devAQ[i]);
        }
        std::cout << std::dec << " (trueNan=" << trueNan << " largeFinite=" << largeFinite
                  << "/" << devAQ.size() << ")" << std::endl;
        std::cout << "[quant-readback] scale from " << sPtr << ":";
        for (size_t i = 0; i < 16 && i < devAScale.size(); ++i) {
            std::cout << ' ' << std::hex << std::setw(2) << std::setfill('0')
                      << static_cast<int>(devAScale[i]);
        }
        std::cout << std::dec << std::endl;
        golden = computeGolden(devAQ, devAScale, testData.b_quant, testData.b_scale,
                               M, K, N, K_blk, K_blocks);
    }

    bool goldenHasNan = false;
    for (float v : golden) {
        if (std::isnan(v)) {
            goldenHasNan = true;
            break;
        }
    }

    auto errors = CompareData(hostC, golden, K);

    std::cout << "\n=== NPU vs CPU (First 10) ===" << std::endl;
    for (int i = 0; i < 10; i++) {
        std::cout << "  [" << i << "] NPU:" << (float)hostC[i] << " CPU:" << golden[i] << std::endl;
    }

    if (goldenHasNan) {
        std::cerr << "\n!!! GOLDEN CONTAINS NaN - comparison INVALID" << std::endl;
    } else if (errors.empty()) {
        std::cout << "\nCompare success !!!!!" << std::endl;
    } else {
        std::cerr << "\nCompare failed. Error count: " << errors.size() << std::endl;
        for (size_t i = 0; i < std::min(errors.size(), (size_t)10); i++) {
            std::cout << "  [" << errors[i] << "] NPU:" << (float)hostC[errors[i]]
                      << " CPU:" << golden[errors[i]] << std::endl;
        }
    }

    ACL_CHECK(aclrtFree(dA)); ACL_CHECK(aclrtFree(dB));
    ACL_CHECK(aclrtFree(dScaleA)); ACL_CHECK(aclrtFree(dScaleB));
    ACL_CHECK(aclrtFree(dC));
    if (dAR) {
        ACL_CHECK(aclrtFree(dAR));
    }
    if (dX) {
        ACL_CHECK(aclrtFree(dX));
        ACL_CHECK(aclrtFree(dYq));
        ACL_CHECK(aclrtFree(dYscale));
    }
#ifdef ENABLE_PLATFORM_A5
    if (useAllReduce) {
        shmem_finalize();
    }
#endif
    ACL_CHECK(aclrtDestroyStream(stm));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
    return (errors.empty() && !goldenHasNan) ? 0 : 1;
}
