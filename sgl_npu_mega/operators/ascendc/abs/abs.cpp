#include "blade.h"
#include "pk_launch.h"
#include "register_abs.h"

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

    // ==================== 一维测试 ====================
    {
        int64_t N = 2048;
        std::cout << "=== Abs INT32 1D N=" << N << " ===" << std::endl;

        GraphBuilder gb;
        GraphTensor x = gb.tensor("x", {N}, DType::I32).pool(MemoryPool::Recyclable);
        auto result = ops::abs(x);

        OpGraph graph = gb.buildOpGraph();
        LaunchPlanner compiler;
        blade::CompileOptions compileOpts;
        compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
        auto plan = compiler.buildLaunchPlan(graph, compileOpts);

        std::vector<int32_t> hostX(N), hostY(N);
        for (int64_t i = 0; i < N; i++) hostX[i] = (i % 2 == 0) ? (i % 100 - 50) : -(i % 100 - 50);

        BufferManager<> bufferManager(plan);
        bufferManager.allocate();
        bufferManager.copyToTensor("x", hostX.data());
        bufferManager.bindOpHandles();

        aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
            compileOpts.mega_kernel_home + "/libprint_callback.so",
            plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
        aclrtSynchronizeStream(stm);
        bufferManager.copyFromTensor(hostY.data(), result.id());

        int err = 0;
        for (int64_t i = 0; i < N; i++) {
            if (hostY[i] != std::abs(hostX[i])) {
                if (err++ < 5) std::cout << "[" << i << "] exp=" << std::abs(hostX[i]) << " got=" << hostY[i] << std::endl;
            }
        }
        std::cout << "1D " << (err == 0 ? "PASS!" : "FAILED!") << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}