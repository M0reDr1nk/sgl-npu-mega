#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;

#include "register_rms_norm.h"

#include <iostream>
#include <stdexcept>
#include <vector>
#include <cmath>

int main() {
    using namespace blade;

    // prepare the device
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // Op is auto-registered via MK_DEFINE_OP

    GraphBuilder gb;

    // Test parameters
    int64_t M = 189;   // num_token
    int64_t N = 6144; // hidden_size

    // rms_norm: y = x * gamma / sqrt(mean(x^2) + epsilon)

    GraphTensor x = gb.tensor("x", {M, N}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor gamma = gb.tensor("gamma", {N}, DType::BF16).pool(MemoryPool::Recyclable);

    // Add the op: rms_norm has 2 inputs (x, gamma) and output y inferred by schema
    auto result = ops::rms_norm(x, gamma);
    int y_id = result.id();

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    // Allocate host memory
    size_t x_size = M * N;
    std::vector<bfloat16> hostX(x_size);
    std::vector<bfloat16> hostY(x_size);
    std::vector<bfloat16> hostGamma(N);

    // Initialize with non-zero deterministic values
    for (size_t i = 0; i < hostX.size(); i++) {
        hostX[i] = (bfloat16)((i % 20) / 2.0f + 0.5f);
    }

    // Initialize gamma to 1.0
    for (size_t i = 0; i < hostGamma.size(); i++) {
        hostGamma[i] = (bfloat16)1.0f;
    }

    // Set op args
    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.copyToTensor("gamma", hostGamma.data());
    bufferManager.bindOpHandles();

    // Debug: print op handles
    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        const auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " object=" << h.objectPath
                  << " type=" << h.kernel_type
                  << " tilingDataSize=" << h.tilingDataSize
                  << " io[0]=" << h.io[0] << " io[1]=" << h.io[1]
                  << std::endl;
    }
    std::cout << "serializedCbCtx size=" << plan.serializedCbCtx.size() << std::endl;

    // Debug: print tile graph info
    std::cout << "TileGraph: nodes=" << plan.tileGraph.nodes.size()
              << " edges=" << plan.tileGraph.edges.size() << std::endl;
    for (size_t i = 0; i < plan.tileGraph.nodes.size() && i < 5; i++) {
        const auto& n = plan.tileGraph.nodes[i];
        std::cout << "  node[" << i << "] id=" << n.id << " opId=" << n.opId << " tileId=" << n.tileId << std::endl;
    }
    std::cout << "CbCtx: opCount=" << plan.ctx.opCount
              << " totalTileCount=" << plan.ctx.totalTileCount
              << " readyTileCount=" << plan.ctx.readyTileCount << std::endl;
    if (plan.ctx.ops) {
        for (uint32_t i = 0; i < plan.ctx.opCount; i++) {
            std::cout << "  op[" << i << "] baseIndex=" << plan.ctx.ops[i].baseIndex
                      << " totalTiles=" << plan.ctx.ops[i].totalTiles << std::endl;
        }
    }
    if (plan.ctx.readyTiles && plan.ctx.readyTileCount > 0) {
        std::cout << "  readyTiles:";
        for (uint32_t i = 0; i < plan.ctx.readyTileCount; i++) {
            std::cout << " " << plan.ctx.readyTiles[i];
        }
        std::cout << std::endl;
    }

    // Launch the kernel via megakernel
    std::cout << "Calling aclrtLaunchMega..." << std::endl;
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    std::cout << "aclrtLaunchMega returned " << mega_ret << std::endl;

    // Wait for completion
    std::cout << "Calling aclrtSynchronizeStream..." << std::endl;
    aclError sync_ret = aclrtSynchronizeStream(stm);
    std::cout << "aclrtSynchronizeStream returned " << sync_ret << std::endl;

    // Copy result back
    bufferManager.copyFromTensor(hostY.data(), result.id());

    // Compute expected result on CPU for accuracy verification
    std::vector<float> hostY_expected(x_size);
    const float epsilon = 1e-6f;

    for (int64_t row = 0; row < M; row++) {
        float sum_sq = 0.0f;
        for (int64_t col = 0; col < N; col++) {
            float x_val = (float)hostX[row * N + col];
            sum_sq += x_val * x_val;
        }
        float mean_sq = sum_sq / N;
        float rstd = 1.0f / std::sqrt(mean_sq + epsilon);

        for (int64_t col = 0; col < N; col++) {
            float x_val = (float)hostX[row * N + col];
            float gamma_val = (float)hostGamma[col];
            hostY_expected[row * N + col] = x_val * gamma_val * rstd;
        }
    }

    // Verify result with accuracy check
    int err_cnt = 0;
    int nan_inf_cnt = 0;
    float max_rel_err = 0.0f;
    const float rtol = 1e-2f;
    const float atol = 1e-3f;

    std::cout << "=== Verifying Y output ===" << std::endl;
    for (int64_t i = 0; i < x_size; i++) {
        float actual = (float)hostY[i];
        float expected = hostY_expected[i];

        if (std::isnan(actual) || std::isinf(actual)) {
            std::cout << "At " << i << " Invalid value: " << actual << std::endl;
            nan_inf_cnt++;
            if (nan_inf_cnt > 10) break;
            continue;
        }

        float abs_err = std::abs(actual - expected);
        float rel_err = (expected != 0) ? abs_err / std::abs(expected) : abs_err;
        max_rel_err = std::max(max_rel_err, rel_err);

        if (abs_err > atol && rel_err > rtol) {
            if (err_cnt < 5) {
                std::cout << "At " << i << " expected=" << expected
                          << ", actual=" << actual
                          << ", abs_err=" << abs_err
                          << ", rel_err=" << rel_err << std::endl;
            }
            err_cnt++;
        }
    }

    std::cout << "Y Max relative error: " << max_rel_err << std::endl;

    if (!nan_inf_cnt && !err_cnt) {
        std::cout << "Accuracy verification passed!" << std::endl;
    } else if (nan_inf_cnt) {
        std::cout << "Failed: " << nan_inf_cnt << " NaN/Inf values" << std::endl;
    } else if (err_cnt) {
        std::cout << "Y Accuracy failed: " << err_cnt << " values out of tolerance" << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
