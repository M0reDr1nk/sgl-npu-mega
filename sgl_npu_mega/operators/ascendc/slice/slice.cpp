#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
#include "register_slice.h"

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

    int64_t M = 256;
    int64_t N = 160;
    int64_t split1 = 128;
    int64_t split2 = 32;

    std::cout << "=== Slice Test: [" << M << ", " << N << "] -> [" 
              << M << ", " << split1 << "] + [" << M << ", " << split2 << "] ===" << std::endl;

    GraphBuilder gb;
    GraphTensor x = gb.tensor("x", {M, N}, DType::BF16).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["split_len1"] = split1;
    attrs.items["split_len2"] = split2;

    auto result = ops::slice(attrs, x);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    // 准备数据
    std::vector<bfloat16> hostX(M * N);
    std::vector<bfloat16> hostY1(M * split1);
    std::vector<bfloat16> hostY2(M * split2);

    for (size_t i = 0; i < hostX.size(); i++) {
        hostX[i] = (bfloat16)((float)(i % 20) / 2.0f + 0.5f);
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
        24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    aclrtSynchronizeStream(stm);

    // 读取两个输出
    bufferManager.copyFromTensor(hostY1.data(), result.outputs[0].id());
    bufferManager.copyFromTensor(hostY2.data(), result.outputs[1].id());

    // 验证
    int err = 0;
    for (int64_t r = 0; r < M; r++) {
        for (int64_t c = 0; c < split1; c++) {
            float actual = (float)hostY1[r * split1 + c];
            float expected = (float)hostX[r * N + c];
            if (std::abs(actual - expected) > 1e-3f) {
                if (err++ < 5) std::cout << "Y1 mismatch at [" << r << "," << c << "]" << std::endl;
            }
        }
    }
    for (int64_t r = 0; r < M; r++) {
        for (int64_t c = 0; c < split2; c++) {
            float actual = (float)hostY2[r * split2 + c];
            float expected = (float)hostX[r * N + split1 + c];
            if (std::abs(actual - expected) > 1e-3f) {
                if (err++ < 5) std::cout << "Y2 mismatch at [" << r << "," << c << "]" << std::endl;
            }
        }
    }

    std::cout << (err == 0 ? "PASS!" : "FAILED!") << " errors=" << err << std::endl;

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}