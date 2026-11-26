#include "blade.h"
#include "pk_launch.h"
#include "register_cumsum.h"

#include <iostream>
#include <vector>
#include <cmath>

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    int64_t N = 256;
    int64_t axis = 0;  // axis 作为属性
    std::cout << "=== Cumsum INT64 N=" << N << ", axis=" << axis << " ===" << std::endl;

    // 3. 构建计算图
    GraphBuilder gb;
    GraphTensor x = gb.tensor("x", {N}, DType::I64).pool(MemoryPool::Recyclable);
    
    // 传入 axis
    OpAttributes attrs;
    attrs.items["axis"] = axis; 

    auto result = ops::cumsum(attrs, x);

    std::cout << "Graph built with input shape [" << N << "]" << std::endl;

    // 4. 编译
    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    
    std::cout << "Compiling plan..." << std::endl;
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);
    std::cout << "Plan compiled with " << plan.opHandles.size() << " ops" << std::endl;

    // 5. 准备测试数据
    std::vector<int64_t> hostX(N), hostY(N);
    
    for (int64_t i = 0; i < N; i++) {
        hostX[i] = (i % 5) + 1;
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.bindOpHandles();

    // 7. 启动算子
    std::cout << "Calling aclrtLaunchMega..." << std::endl;
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    1, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    std::cout << "aclrtLaunchMega returned " << mega_ret << std::endl;

    // 8. 同步等待
    aclError sync_ret = aclrtSynchronizeStream(stm);
    std::cout << "aclrtSynchronizeStream returned " << sync_ret << std::endl;

    // 9. 获取结果
    bufferManager.copyFromTensor(hostY.data(), result.id());

    // 10. 计算 Golden 值
    std::vector<int64_t> golden(N);
    int64_t sum = 0;
    for (int64_t i = 0; i < N; i++) {
        sum += hostX[i];
        golden[i] = sum;
    }

    // 11. 验证
    int err = 0;
    for (int64_t i = 0; i < N; i++) {
        if (hostY[i] != golden[i]) {
            if (err++ < 5) {
                std::cout << "[" << i << "] exp=" << golden[i] 
                          << " got=" << hostY[i] << std::endl;
            }
        }
    }

    if (err == 0) {
        std::cout << "PASS! All " << N << " elements match." << std::endl;
    } else {
        std::cout << "FAILED! " << err << " elements mismatch." << std::endl;
    }

    // 12. 释放资源
    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (err == 0) ? 0 : 1;
}