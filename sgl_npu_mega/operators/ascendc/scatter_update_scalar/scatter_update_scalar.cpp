#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
#include "register_scatter_update_scalar.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <cstring>
#include <chrono>
#include <algorithm>

// ===== 测试配置 =====
#define TEST_DTYPE 3 // 0=float32, 1=bf16, 2=fp8, 3=int64
#define TEST_N     128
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

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    std::uniform_int_distribution<int64_t> distI64(0, 1000000);

    // ===== 确定数据类型 =====
    DType dtype;
    std::string typeName;
    size_t elemSize;
    bool isFp8 = false;
    bool isInt64 = false;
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
#elif TEST_DTYPE == 3
    dtype = DType::I64;
    typeName = "INT64";
    elemSize = sizeof(int64_t);
    tol = 0.0f;
    isInt64 = true;
    using DataType = int64_t;
#else
    dtype = DType::FP8_E4M3;
    typeName = "FP8_E4M3";
    elemSize = sizeof(uint8_t);
    tol = 1e-5f;
    isFp8 = true;
    using DataType = uint8_t;
#endif

    // 标量索引（一个数）：选 data 的第 index 行，整行替换
    int64_t scalarIndex = static_cast<int64_t>((123456789LL * 7 + 555) % M);

    std::cout << "=== ScatterUpdateScalar INPLACE " << typeName
              << " M=" << M << " N=" << N << " index=" << scalarIndex << " ===" << std::endl;
    std::cout << "DType: " << static_cast<int>(dtype) << std::endl;
    std::cout << "Tolerance: " << tol << std::endl;

    // ========== 1. 准备 Host 数据 ==========
    std::vector<DataType> hostX(M * N), hostUpdates(N);
    std::vector<float> hostXFloat(M * N);

    for (int64_t i = 0; i < M * N; i++) {
        if (isInt64) {
            hostX[i] = static_cast<int64_t>(distI64(rng));
        } else {
            float val = dist(rng);
            hostX[i] = isFp8 ? static_cast<DataType>(float_to_fp8(val))
                             : static_cast<DataType>(val);
        }
        hostXFloat[i] = isFp8 ? fp8_to_float(static_cast<uint8_t>(hostX[i]))
                              : static_cast<float>(hostX[i]);
    }
    // updates 单行 [1, N]
    for (int64_t j = 0; j < N; j++) {
        if (isInt64) {
            hostUpdates[j] = static_cast<int64_t>(distI64(rng)) * 1000 + (j % 1000);
        } else {
            float val = dist(rng);
            hostUpdates[j] = isFp8 ? static_cast<DataType>(float_to_fp8(val))
                                   : static_cast<DataType>(val);
        }
    }

    // ===== Golden 值：data[index, :] = updates[0, :]（其余行不变）=====
    std::vector<DataType> hostGolden(hostX.begin(), hostX.end());
    for (int64_t j = 0; j < N; j++) {
        hostGolden[scalarIndex * N + j] = hostUpdates[j];
    }

    // ========== 2. 分配设备内存 ==========
    size_t dataSize = M * N * elemSize;
    size_t updatesSize = N * elemSize;

    void *dataDevice = nullptr, *updatesDevice = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&dataDevice, dataSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&updatesDevice, updatesSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(dataDevice, dataSize, hostX.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE));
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

    GraphTensor updates = gb.tensor("updates", {1, N}, dtype)
        .pool(MemoryPool::External)
        .addr(updatesDevice);

    // 标量索引模式：indices 为 attr 标量（一个数，选 data 一行整行替换），
    // 只传 data/updates 两个 tensor。
    OpAttributes attrs;
    attrs.items["index"] = scalarIndex;
    GraphTensor result = ops::scatter_update_scalar(attrs, data, updates);

    (void)result;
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

    if (isInt64) {
        // INT64: 精确整数比较
        for (int64_t i = 0; i < M * N; i++) {
            int64_t actual = static_cast<int64_t>(hostResult[i]);
            int64_t expected = static_cast<int64_t>(hostGolden[i]);
            if (actual != expected) {
                if (err++ < 5) {
                    std::cout << "mismatch @" << i << " exp=" << expected
                              << " got=" << actual << std::endl;
                }
            }
        }
        std::cout << (err == 0 ? "PASS!" : "FAILED!") << " errors=" << err << std::endl;
    } else {
        for (int64_t i = 0; i < M * N; i++) {
            float actual = isFp8 ? fp8_to_float(static_cast<uint8_t>(hostResult[i]))
                                 : static_cast<float>(hostResult[i]);
            float expected = isFp8 ? fp8_to_float(static_cast<uint8_t>(hostGolden[i]))
                                   : static_cast<float>(hostGolden[i]);
            float absErr = std::abs(actual - expected);
            maxErr = std::max(maxErr, absErr);

            if (absErr > tol) {
                err++;
            }
        }

        std::cout << "Max error: " << maxErr << std::endl;
        std::cout << (err == 0 ? "PASS!" : "FAILED!") << " errors=" << err << std::endl;
    }

    // ========== 8. 清理 ==========
    aclrtFree(dataDevice);
    aclrtFree(updatesDevice);
    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
