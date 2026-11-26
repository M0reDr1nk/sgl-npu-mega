#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;

#include "register_rope.h"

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

    // Test parameters for ROPE
    int64_t numTokens = 16;
    int64_t numQHeads = 32;
    int64_t numKHeads = 4;
    int64_t headSize = 128;
    int64_t rotaryDim = headSize;
    int64_t maxPositionEmbedding = 40960;


    GraphTensor position = gb.tensor("position", {numTokens}, DType::I64).pool(MemoryPool::Recyclable);
    GraphTensor query = gb.tensor("query", {numTokens, numQHeads * headSize}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor key = gb.tensor("key", {numTokens, numKHeads * headSize}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor cache = gb.tensor("cosSinCache", {maxPositionEmbedding, rotaryDim}, DType::BF16).pool(MemoryPool::Recyclable);

    // Add the rope op with 4 inputs and 2 outputs
    auto result = ops::rope(position, query, key, cache);
    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);
    // debug
    TileGraphDumpOptions opts;
    opts.maxEdges = 200;
    blade::dumpTileGraph(plan.tileGraph, std::cout, opts);

    // Get op handle
    auto* handle = &plan.opHandles[result.opId];
    auto* tiling = static_cast<RopeWithSinCosCacheTilingData*>(handle ? handle->tilingData : nullptr);
    if (!tiling) {
        std::cerr << "Failed to get op args" << std::endl;
        return 1;
    }

    // Allocate host memory
    std::vector<int64_t> hostPosition(numTokens);
    std::vector<bfloat16> hostQuery(numTokens * numQHeads * headSize);
    std::vector<bfloat16> hostKey(numTokens * numKHeads * headSize);
    std::vector<bfloat16> hostCosSinCache(maxPositionEmbedding * rotaryDim);
    std::vector<bfloat16> hostQueryOut(numTokens * numQHeads * headSize);
    std::vector<bfloat16> hostKeyOut(numTokens * numKHeads * headSize);

    // Initialize position: 0, 1, 2, ...
    for (uint64_t i = 0; i < numTokens; i++) {
        hostPosition[i] = static_cast<int64_t>(i);
    }

    // Initialize query with deterministic values
    for (size_t i = 0; i < hostQuery.size(); i++) {
        hostQuery[i] = bfloat16((i % 20) / 2.0f + 0.5f);
    }

    // Initialize key with deterministic values
    for (size_t i = 0; i < hostKey.size(); i++) {
        hostKey[i] = bfloat16((i % 15) / 3.0f + 0.5f);
    }

    // Initialize cos/sin cache: layout [maxPos, rotaryDim] where [:rotaryDim/2]=cos, [rotaryDim/2:]=sin
    for (uint64_t t = 0; t < maxPositionEmbedding; t++) {
        for (uint64_t d = 0; d < rotaryDim / 2; d++) {
            float freq = 1.0f / pow(10000.0f, static_cast<float>(2 * d) / static_cast<float>(rotaryDim));
            float angle = freq * static_cast<float>(t);
            hostCosSinCache[t * rotaryDim + d] = bfloat16(cosf(angle));
            hostCosSinCache[t * rotaryDim + rotaryDim / 2 + d] = bfloat16(sinf(angle));
        }
    }

    // Allocate device memory
    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("position", hostPosition.data());
    bufferManager.copyToTensor("query", hostQuery.data());
    bufferManager.copyToTensor("key", hostKey.data());
    bufferManager.copyToTensor("cosSinCache", hostCosSinCache.data());
    bufferManager.bindOpHandles();

    std::cout << "=== ROPE Tiling parameters ===" << std::endl;
    std::cout << "num_tokens: " << tiling->num_tokens << std::endl;
    std::cout << "num_q_heads: " << tiling->num_q_heads << std::endl;
    std::cout << "num_kv_heads: " << tiling->num_kv_heads << std::endl;
    std::cout << "head_size: " << tiling->head_size << std::endl;
    std::cout << "rotary_dim: " << tiling->rotary_dim << std::endl;
    std::cout << "q_leading_dimension: " << tiling->q_leading_dimension << std::endl;
    std::cout << "k_leading_dimension: " << tiling->k_leading_dimension << std::endl;
    std::cout << "isNeoxStyle: " << tiling->isNeoxStyle << std::endl;
    std::cout << "dataType: " << tiling->dataType << std::endl;
    std::cout << "===============================" << std::endl;

    (void)tiling;  // suppress unused warning

    // Launch the kernel via megakernel
    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());

    // Wait for completion
    aclrtSynchronizeStream(stm);

    // Copy result back
    bufferManager.copyFromTensor(hostQueryOut.data(), result.outputs[0].id());
    bufferManager.copyFromTensor(hostKeyOut.data(), result.outputs[1].id());
    // Print some output values
    std::cout << "Query output (first 10 values):" << std::endl;
    for (int i = 0; i < 10 && i < static_cast<int>(hostQueryOut.size()); i++) {
        std::cout << "  [" << i << "] = " << static_cast<float>(hostQueryOut[i]) << std::endl;
    }

    std::cout << "Key output (first 10 values):" << std::endl;
    for (int i = 0; i < 10 && i < static_cast<int>(hostKeyOut.size()); i++) {
        std::cout << "  [" << i << "] = " << static_cast<float>(hostKeyOut[i]) << std::endl;
    }

    // Check if values are non-zero (sanity check)
    bool has_nonzero = false;
    for (size_t i = 0; i < hostQueryOut.size(); i++) {
        if (std::abs(static_cast<float>(hostQueryOut[i])) > 1e-6f) {
            has_nonzero = true;
            break;
        }
    }

    if (has_nonzero) {
        std::cout << "Output has non-zero values - kernel executed" << std::endl;
    } else {
        std::cout << "Warning: All output values are zero!" << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
