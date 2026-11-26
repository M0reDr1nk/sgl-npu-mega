#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

#include "register_matmul_transpose.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <cstdio>
#include <random>

#define ACL_CHECK(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
            fprintf(stderr, "%s:%d aclError: %d\n", __FILE__, __LINE__, __ret);             \
        }                                                                                   \
    } while (0)

template <class ElementResult, class ElementCompare>
std::vector<uint64_t> CompareData(
    const std::vector<ElementResult>& result, const std::vector<ElementCompare>& expect, uint32_t computeNum)
{
    const uint32_t computeNumThreshold = 256;
    const float rtolGeneral = 1.0f / 256;
    const float rtolOverThreshold = 1.0f / 128;

    float rtol = computeNum < computeNumThreshold ? rtolGeneral : rtolOverThreshold;
    std::vector<uint64_t> errorIndices;
    for (uint64_t i = 0; i < result.size(); ++i) {
        float actualValue = static_cast<float>(result[i]);
        float expectValue = expect[i];
        float diff = std::fabs(actualValue - expectValue);
        if (diff > rtol * std::max(1.0f, std::fabs(expectValue))) {
            errorIndices.push_back(i);
        }
    }
    return errorIndices;
}

// ============================================================================
// Golden 计算: C[batch, M, N] = A[M, batch, K] × B[batch, N, K]^T
// ============================================================================
static std::vector<float> computeGolden(
    const std::vector<float>& a_fp32,
    const std::vector<float>& b_fp32,
    int M, int K, int N, int batchCount)
{
    // 1. 输入转 BF16
    std::vector<bfloat16> a_bf16(a_fp32.size());
    std::vector<bfloat16> b_bf16(b_fp32.size());
    for (size_t i = 0; i < a_fp32.size(); i++) a_bf16[i] = (bfloat16)a_fp32[i];
    for (size_t i = 0; i < b_fp32.size(); i++) b_bf16[i] = (bfloat16)b_fp32[i];

    std::vector<float> golden(batchCount * M * N, 0.0f);
    
    for (int b = 0; b < batchCount; b++) {
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    sum += (float)a_bf16[m * batchCount * K + b * K + k] * 
                           (float)b_bf16[b * K * N + k * N + n];
                }
                // ✅ C 布局: [M, batchCount, N]
                golden[m * batchCount * N + b * N + n] = (float)(bfloat16)sum;
            }
        }
    }
    
    return golden;
}

// ============================================================================
// Run test
// ============================================================================
static int runMatmulTransposeTest(
    int M, int K, int N, int batchCount,
    aclrtStream stream, int deviceId)
{
    using namespace blade;

    std::cout << "\n=== Test: M=" << M << " K=" << K << " N=" << N
              << " batchCount=" << batchCount << " ===" << std::endl;

    // 数据大小（BF16 = 2 bytes）
    size_t sizeA = (size_t)batchCount * M * K * 2;
    size_t sizeB = (size_t)batchCount * K * N * 2;
    size_t sizeC = (size_t)batchCount * M * N * 2;

    // 生成随机 FP32 数据
    std::mt19937 rng(23);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> a_fp32((size_t)batchCount * M * K);
    std::vector<float> b_fp32((size_t)batchCount * K * N);
    for (size_t i = 0; i < a_fp32.size(); i++) a_fp32[i] = dist(rng);
    for (size_t i = 0; i < b_fp32.size(); i++) b_fp32[i] = dist(rng);

    // Golden
    std::vector<float> golden = computeGolden(a_fp32, b_fp32, M, K, N, batchCount);

    // 转换为 BF16 存储
    std::vector<bfloat16> hostA(a_fp32.size());
    std::vector<bfloat16> hostB(b_fp32.size());
    for (size_t i = 0; i < a_fp32.size(); i++) hostA[i] = (bfloat16)a_fp32[i];
    for (size_t i = 0; i < b_fp32.size(); i++) hostB[i] = (bfloat16)b_fp32[i];

    std::vector<bfloat16> hostC((size_t)batchCount * M * N);

    // Device 内存
    uint8_t* deviceA{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceA), sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceA, sizeA, hostA.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* deviceB{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceB), sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceB, sizeB, hostB.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* deviceC{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceC), sizeC, ACL_MEM_MALLOC_HUGE_FIRST));

    printf("deviceA ptr =%p\n", deviceA);
    printf("deviceB ptr =%p\n", deviceB);
    printf("deviceC ptr =%p\n", deviceC);

    // 构建 Graph
    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {M, (int)batchCount, K}, DType::BF16)
        .pool(MemoryPool::Recyclable);
    GraphTensor inputB = gb.tensor("B", {(int)batchCount, K, N}, DType::BF16)
        .pool(MemoryPool::External).addr(deviceB);

    OpAttributes gmmAttrs;
    auto mm = blade::ops::matmul_transpose(gmmAttrs, inputA, inputB);
    mm.pool(MemoryPool::External).addr(deviceC);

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
            auto* args = h.tilingDataAs<mk::operators::MatmulTransposeOpArgs>();
            std::cout << " M=" << args->M << " N=" << args->N << " K=" << args->K
                      << " numBatchs=" << args->numBatchs;
        }
        std::cout << std::endl;
    }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("A", hostA.data());
    bufferManager.updateTensorAddress("B", deviceB);
    bufferManager.bindOpHandles();

    aclError launchErr = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stream,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true);

    if (launchErr != ACL_SUCCESS) {
        std::cerr << "aclrtLaunchMega failed: " << launchErr << std::endl;
        aclrtFree(deviceA);
        aclrtFree(deviceB);
        aclrtFree(deviceC);
        return 1;
    }

    ACL_CHECK(aclrtSynchronizeStream(stream));

    ACL_CHECK(aclrtMemcpy(hostC.data(), sizeC, deviceC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));

    std::vector<uint64_t> errorIndices = CompareData(hostC, golden, K);

    std::cout << "\n=== NPU vs CPU (First 10) ===" << std::endl;
    for (int i = 0; i < 10; i++) {
        std::cout << "  [" << i << "] NPU:" << (float)hostC[i] << " CPU:" << golden[i] << std::endl;
    }

    std::cout << "\n=== NPU vs CPU (Last 10) ===" << std::endl;
    for (int i = (int)hostC.size() - 10; i < (int)hostC.size(); i++) {
        std::cout << "  [" << i << "] NPU:" << (float)hostC[i] << " CPU:" << golden[i] << std::endl;
    }

    if (errorIndices.empty()) {
        std::cout << "\nCompare success !!!!!" << std::endl;
    } else {
        std::cerr << "\nCompare failed. Error count: " << errorIndices.size() << std::endl;
        for (size_t i = 0; i < std::min(errorIndices.size(), (size_t)10); i++) {
            std::cout << "  [" << errorIndices[i] << "] NPU:" << (float)hostC[errorIndices[i]]
                      << " CPU:" << golden[errorIndices[i]] << std::endl;
        }
    }

    ACL_CHECK(aclrtFree(deviceA));
    ACL_CHECK(aclrtFree(deviceB));
    ACL_CHECK(aclrtFree(deviceC));
    
    return errorIndices.empty() ? 0 : 1;
}

// ============================================================================
// Main
// ============================================================================
int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 3;
    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    int failures = 0;

    const int M = 256, K = 512, N = 256, batchCount = 8;
    failures += runMatmulTransposeTest(M, K, N, batchCount, stm, deviceId);

    std::cout << "\n============================================" << std::endl;
    if (failures == 0) {
        std::cout << "ALL TESTS PASSED" << std::endl;
    } else {
        std::cout << failures << " TEST(S) FAILED" << std::endl;
    }
    std::cout << "============================================" << std::endl;

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return failures;
}