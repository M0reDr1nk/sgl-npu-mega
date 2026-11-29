#include <iostream>
#include <stdexcept>
#include <vector>
#include <cmath>
#include <random>
#include <cstdlib>
#include <runtime/runtime/kernel.h>

#include "blade.h"
#include "pk_launch.h"

#include "register_matmulA5.h"
#include "print_callback/print_callback.h"

#include "fp16_t.h"
#include "bfloat16.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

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
    const float rtol = (computeNum < 2048) ? (1.0f / 256) : (1.0f / 128);
    const float atol = 1.0f / 16;
    std::vector<uint64_t> errorIndices;
    for (uint64_t i = 0; i < result.size(); ++i) {
        float actualValue = static_cast<float>(result[i]);
        float expectValue = expect[i];
        float diff = std::fabs(actualValue - expectValue);
        if (diff > rtol * std::max(1.0f, std::fabs(expectValue)) + atol) {
            errorIndices.push_back(i);
        }
    }
    return errorIndices;
}

int main(int argc, char* argv[]) {
    using namespace blade;

    // ✅ 命令行参数：M N K
    int M = 256;
    int N = 128;
    int K = 128;
    if (argc >= 4) {
        M = std::stoi(argv[1]);
        N = std::stoi(argv[2]);
        K = std::stoi(argv[3]);
    } else if (argc > 1) {
        std::cout << "Usage: " << argv[0] << " [M N K]" << std::endl;
        std::cout << "Default: M=" << M << " N=" << N << " K=" << K << std::endl;
    }
    std::cout << "M=" << M << " N=" << N << " K=" << K << std::endl;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;

    PK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    // 随机生成 FP32 数据
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> a_fp32((size_t)M * K);
    std::vector<float> b_fp32((size_t)N * K);
    for (size_t i = 0; i < a_fp32.size(); i++) a_fp32[i] = dist(rng);
    for (size_t i = 0; i < b_fp32.size(); i++) b_fp32[i] = dist(rng);

    // 转 BF16
    std::vector<bfloat16> hostA(a_fp32.size());
    std::vector<bfloat16> hostB(b_fp32.size());
    for (size_t i = 0; i < a_fp32.size(); i++) hostA[i] = (bfloat16)a_fp32[i];
    for (size_t i = 0; i < b_fp32.size(); i++) hostB[i] = (bfloat16)b_fp32[i];

    // Golden
    std::vector<float> hostGolden((size_t)M * N, 0.0f);
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += (float)hostA[m * K + k] * (float)hostB[n * K + k];
            }
            hostGolden[m * N + n] = (float)(bfloat16)sum;
        }
    }

    // Device 内存
    size_t sizeA = (size_t)M * K * sizeof(bfloat16);
    size_t sizeB = (size_t)N * K * sizeof(bfloat16);
    size_t sizeC = (size_t)M * N * sizeof(bfloat16);

    void* deviceA = nullptr;
    ACL_CHECK(aclrtMalloc(&deviceA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceA, sizeA, hostA.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));

    void* deviceB = nullptr;
    ACL_CHECK(aclrtMalloc(&deviceB, sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceB, sizeB, hostB.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));

    void* deviceC = nullptr;
    ACL_CHECK(aclrtMalloc(&deviceC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST));

    printf("deviceA ptr = %p\n", deviceA);
    printf("deviceB ptr = %p\n", deviceB);
    printf("deviceC ptr = %p\n", deviceC);

    // Graph
    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {M, K}, DType::BF16).pool(MemoryPool::External).addr(deviceA);
    GraphTensor inputB = gb.tensor("B", {N, K}, DType::BF16).pool(MemoryPool::External).addr(deviceB);

    auto mm = ops::matmul_lmheadA5(inputA, inputB);
    mm.pool(MemoryPool::External).addr(deviceC);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan<pk_runtime::callbacks::PrintCtx>(graph, compileOpts);

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.updateTensorAddress("A", deviceA);
    bufferManager.updateTensorAddress("B", deviceB);
    bufferManager.bindOpHandles();

    for(int i = 0; i < 10; i++){
        PK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(), 24, 4, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true));
        PK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
    }

    std::vector<bfloat16> hostC((size_t)M * N);
    ACL_CHECK(aclrtMemcpy(hostC.data(), sizeC, deviceC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));

    auto errors = CompareData(hostC, hostGolden, K);

    std::cout << "\n=== NPU vs CPU (First 10) ===" << std::endl;
    for (int i = 0; i < 10 && i < (int)hostC.size(); i++) {
        std::cout << "  [" << i << "] NPU:" << (float)hostC[i] << " CPU:" << hostGolden[i] << std::endl;
    }

    std::cout << "\n=== NPU vs CPU (Last 10) ===" << std::endl;
    for (int i = std::max(0, (int)hostC.size() - 10); i < (int)hostC.size(); i++) {
        std::cout << "  [" << i << "] NPU:" << (float)hostC[i] << " CPU:" << hostGolden[i] << std::endl;
    }

    if (errors.empty()) {
        std::cout << "\nCompare success !!!!!" << std::endl;
    } else {
        std::cerr << "\nCompare failed. Error count: " << errors.size() << std::endl;
        for (size_t i = 0; i < std::min(errors.size(), (size_t)10); i++) {
            std::cout << "  [" << errors[i] << "] NPU:" << (float)hostC[errors[i]]
                      << " CPU:" << hostGolden[errors[i]] << std::endl;
        }
    }

    ACL_CHECK(aclrtFree(deviceA));
    ACL_CHECK(aclrtFree(deviceB));
    ACL_CHECK(aclrtFree(deviceC));
    PK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    PK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return errors.empty() ? 0 : 1;
}
