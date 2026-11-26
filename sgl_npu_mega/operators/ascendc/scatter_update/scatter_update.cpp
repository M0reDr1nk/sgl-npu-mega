#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
#include "register_scatter_update.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <cstring>
#include <chrono>
#include <algorithm>

// ===== 测试配置 =====
#define TEST_DTYPE 2 // 0=float32, 1=bf16, 2=fp8
#define TEST_N     128
#define TEST_K     8
#define NUM_CORES  24

// FP8 辅助函数
inline uint8_t float_to_fp8(float val) {
    int32_t intVal = static_cast<int32_t>(std::round(val));
    intVal = std::max(-128, std::min(127, intVal));
    return static_cast<uint8_t>(intVal & 0xFF);
}

inline float fp8_to_float(uint8_t val) {
    int8_t signedVal = static_cast<int8_t>(val);
    return static_cast<float>(signedVal);
}

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    const int64_t M = 543104;
    const int64_t N = TEST_N;
    const int64_t K = TEST_K;

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    // ===== 确定数据类型 =====
    DType dtype;
    std::string typeName;
    size_t elemSize;
    bool isFp8 = false;
    float tol;
    
#if TEST_DTYPE == 0
    dtype = DType::F32;
    typeName = "FLOAT32";
    elemSize = sizeof(float);
    tol = 1e-5f;
    using DataType = float;
#elif TEST_DTYPE == 1
    dtype = DType::BF16;
    typeName = "BF16";
    elemSize = sizeof(bfloat16);
    tol = 1e-5f;
    using DataType = bfloat16;
#else
    dtype = DType::FP8_E4M3;  // 使用主分支的 FP8_E4M3
    typeName = "FP8_E4M3";
    elemSize = sizeof(uint8_t);
    tol = 1e-5f;
    isFp8 = true;
    using DataType = uint8_t;
#endif

    std::cout << "=== ScatterUpdate INPLACE " << typeName << " M=" << M << " N=" << N << " K=" << K << " ===" << std::endl;
    std::cout << "DType: " << static_cast<int>(dtype) << std::endl;
    std::cout << "Tolerance: " << tol << std::endl;

    // ========== 1. 准备 Host 数据 ==========
    std::vector<DataType> hostX(M * N), hostUpdates(K * N);
    std::vector<float> hostXFloat(M * N), hostUpdatesFloat(K * N);
    
    for (int64_t i = 0; i < M * N; i++) {
        float val = dist(rng);
        hostXFloat[i] = val;
        if (isFp8) {
            hostX[i] = float_to_fp8(val);
        } else {
            hostX[i] = static_cast<DataType>(val);
        }
    }
    
    for (int64_t i = 0; i < K * N; i++) {
        float val = dist(rng);
        hostUpdatesFloat[i] = val;
        if (isFp8) {
            hostUpdates[i] = float_to_fp8(val);
        } else {
            hostUpdates[i] = static_cast<DataType>(val);
        }
    }

    std::vector<int32_t> hostIndices(K);
    for (int64_t i = 0; i < K; i++) hostIndices[i] = (i * 2777 + 12345) % M;

    // ===== Golden 值 =====
    std::vector<float> hostGolden(M * N);
    for (int64_t i = 0; i < M * N; i++) {
        hostGolden[i] = isFp8 ? fp8_to_float(static_cast<uint8_t>(hostX[i])) 
                             : static_cast<float>(hostX[i]);
    }
    for (int64_t i = 0; i < K; i++) {
        for (int64_t j = 0; j < N; j++) {
            int64_t updateIdx = i * N + j;
            float realUpdateVal = isFp8 ? fp8_to_float(static_cast<uint8_t>(hostUpdates[updateIdx])) 
                                       : static_cast<float>(hostUpdates[updateIdx]);
            hostGolden[hostIndices[i] * N + j] = realUpdateVal;
        }
    }

    // ========== 2. 分配设备内存 ==========
    size_t dataSize = M * N * elemSize;
    size_t updatesSize = K * N * elemSize;
    size_t indicesSize = K * sizeof(int32_t);

    void *dataDevice = nullptr, *indicesDevice = nullptr, *updatesDevice = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&dataDevice, dataSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&indicesDevice, indicesSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&updatesDevice, updatesSize, ACL_MEM_MALLOC_HUGE_FIRST));

    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(dataDevice, dataSize, hostX.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(indicesDevice, indicesSize, hostIndices.data(), indicesSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(updatesDevice, updatesSize, hostUpdates.data(), updatesSize, ACL_MEMCPY_HOST_TO_DEVICE));

    std::cout << "dataSize: " << dataSize << " bytes" << std::endl;

    // ========== 3. 构建图 ==========
    GraphBuilder gb;
    
    GraphTensor data = gb.tensor("data", {M, N}, dtype)
        .pool(MemoryPool::External)
        .addr(dataDevice);
    
    GraphTensor dataOut = gb.tensor("data_out", {M, N}, dtype)
        .pool(MemoryPool::External)
        .addr(dataDevice);
    
    GraphTensor indices = gb.tensor("indices", {K, 1}, DType::I32)
        .pool(MemoryPool::External)
        .addr(indicesDevice);
    
    GraphTensor updates = gb.tensor("updates", {K, N}, dtype)
        .pool(MemoryPool::External)
        .addr(updatesDevice);

    auto result = ops::scatter_update(data, indices, updates);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    // ========== 4. BufferManager ==========
    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    
    bufferManager.updateTensorAddress("data", dataDevice);
    bufferManager.updateTensorAddress("data_out", dataDevice);
    bufferManager.updateTensorAddress("indices", indicesDevice);
    bufferManager.updateTensorAddress("updates", updatesDevice);
    
    bufferManager.bindOpHandles();

    // ========== 5. 执行 ==========
    std::cout << "Calling aclrtLaunchMega with " << NUM_CORES << " cores..." << std::endl;
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    NUM_CORES, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    aclrtSynchronizeStream(stm);
    
    std::cout << "aclrtLaunchMega returned " << mega_ret << std::endl;

    // ========== 6. 读取结果 ==========
    std::vector<DataType> hostResult(M * N);
    bufferManager.copyFromTensor(hostResult.data(), dataOut.id());

    // ========== 7. 验证 ==========
    int err = 0;
    float maxErr = 0.0f;

    for (int64_t i = 0; i < M * N; i++) {
        float actual = isFp8 ? fp8_to_float(static_cast<uint8_t>(hostResult[i])) 
                             : static_cast<float>(hostResult[i]);
        float expected = hostGolden[i];
        float absErr = std::abs(actual - expected);
        maxErr = std::max(maxErr, absErr);
        
        if (absErr > tol) {
            err++;
        }
    }

    std::cout << "Max error: " << maxErr << std::endl;
    std::cout << (err == 0 ? "PASS!" : "FAILED!") << " errors=" << err << std::endl;

    // ========== 8. 清理 ==========
    aclrtFree(dataDevice);
    aclrtFree(indicesDevice);
    aclrtFree(updatesDevice);
    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}