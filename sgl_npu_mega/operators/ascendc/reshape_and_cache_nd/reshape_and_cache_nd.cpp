#include "bfloat16.h"

#include "blade.h"
#include "pk_launch.h"
#include "logger.h"
#include <cstdint>

#include "register_reshape_and_cache_nd.h"

#include <iostream>
#include <vector>

int main() {
    using namespace blade;

    // 1. Init device
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // Op is auto-registered via MK_DEFINE_OP
    std::cout << "reshape_and_cache_nd op auto-registered" << std::endl;

    // 3. Build graph - match qwen3-30B parameters with QKV-style V offset
    GraphBuilder gb;

    // Test parameters matching qwen3-30B layer 0
    int64_t numTokens = 1;
    int64_t kvHeads = 4;   // numKvHeads / tpSize
    int64_t numHeads = 32;  // q heads
    int64_t headDim = 128;
    int64_t kvDim = kvHeads * headDim;  // 512
    int64_t qSize = numHeads * headDim;  // 4096
    int64_t qkvSize = qSize + 2 * kvDim;  // 5120
    int64_t numSlots = 256;  // small cache for testing

    std::cout << "qSize=" << qSize << " kvDim=" << kvDim << " qkvSize=" << qkvSize << std::endl;

    // Allocate KV cache on device (external tensors) before adding to graph
    size_t cacheBytes = numSlots * kvDim * sizeof(op::bfloat16);
    void* keyCacheDevPtr = nullptr;
    void* valueCacheDevPtr = nullptr;
    void* slotMappingDevPtr = nullptr;
    PK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&keyCacheDevPtr, cacheBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    PK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&valueCacheDevPtr, cacheBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    PK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&slotMappingDevPtr, numTokens * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    // Zero out KV cache
    PK_ASSERT(ACL_ERROR_NONE == aclrtMemset(keyCacheDevPtr, cacheBytes, 0, cacheBytes));
    PK_ASSERT(ACL_ERROR_NONE == aclrtMemset(valueCacheDevPtr, cacheBytes, 0, cacheBytes));
    // Copy slot_mapping to device
    std::vector<int32_t> hostSlotMapping(numTokens);
    hostSlotMapping[0] = 0;
    PK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(slotMappingDevPtr, numTokens * sizeof(int32_t),
                          hostSlotMapping.data(), numTokens * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE));

    // keyIn = K after RoPE [numTokens, kvDim] (only K data)
    // valueIn = QKV output [numTokens, qkvSize] (V at offset qSize+kvDim)
    // KV cache as External tensors (matching qwen3_model.cpp)

    GraphTensor keyIn = gb.tensor("keyIn", {numTokens, kvDim}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor valueIn = gb.tensor("valueIn", {numTokens, qkvSize}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor keyCacheIn = gb.tensor("keyCacheIn", {numSlots, kvDim}, DType::BF16).pool(MemoryPool::External).addr(keyCacheDevPtr);
    GraphTensor valueCacheIn = gb.tensor("valueCacheIn", {numSlots, kvDim}, DType::BF16).pool(MemoryPool::External).addr(valueCacheDevPtr);
    GraphTensor slotMapping = gb.tensor("slotMapping", {numTokens}, DType::I32).pool(MemoryPool::External).addr(slotMappingDevPtr);

    // Output tensors: must be External pointing to the same KV cache device addresses,
    // because the kernel writes in-place (io[5]=keyCacheOut, io[6]=valueCacheOut).
    // addOpWithShapeInfer would override poolHint to Recyclable, creating detached
    // output buffers. Use explicit outputs via ops::reshape_and_cache_nd to match
    // the qwen3_model.cpp pattern.
    GraphTensor keyCacheOut = gb.tensor("keyCacheOut", {numSlots, kvDim}, DType::BF16).pool(MemoryPool::External).addr(keyCacheDevPtr);
    GraphTensor valueCacheOut = gb.tensor("valueCacheOut", {numSlots, kvDim}, DType::BF16).pool(MemoryPool::External).addr(valueCacheDevPtr);

    // Add op with attrs matching qwen3_model.cpp (QKV-style V offset)
    OpAttributes reshapeAttrs;
    reshapeAttrs.items["kv_heads"] = static_cast<int64_t>(kvHeads);
    reshapeAttrs.items["head_dim"] = static_cast<int64_t>(headDim);
    reshapeAttrs.items["offsetK"] = static_cast<int64_t>(0);
    reshapeAttrs.items["offsetV"] = static_cast<int64_t>(qSize + kvDim);  // V offset in QKV output = 4608
    reshapeAttrs.items["strideK"] = static_cast<int64_t>(kvDim);   // row stride for K input = 512
    reshapeAttrs.items["strideV"] = static_cast<int64_t>(qkvSize); // row stride for V input (QKV output) = 5120

    // Use explicit output tensors (same pattern as qwen3_model.cpp)
    // This ensures io[5]/io[6] point to the real KV cache, not detached Recyclable buffers
    ops::reshape_and_cache_nd(reshapeAttrs, {keyCacheOut, valueCacheOut},
        keyIn, valueIn, keyCacheIn, valueCacheIn, slotMapping);
// 4. Compile
    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    // 5. Prepare data
    // keyIn: K data [numTokens, kvDim] (simulating K after RoPE)
    std::vector<op::bfloat16> hostKeyIn(numTokens * kvDim);
    // valueIn: full QKV output [numTokens, qkvSize] with V at offset qSize+kvDim
    std::vector<op::bfloat16> hostValueIn(numTokens * qkvSize);

    // Fill key input with test data (K after RoPE)
    for (int64_t i = 0; i < numTokens * kvDim; i++) {
        hostKeyIn[i] = op::bfloat16(static_cast<float>(i + 1));
    }
    // Fill QKV output: V portion at offset qSize+kvDim
    // Q and K portions are fill with dummy values, V at offset 4608 with test data
    for (int64_t i = 0; i < numTokens * qkvSize; i++) {
        hostValueIn[i] = op::bfloat16(0.0f);  // zero out Q and K portions
    }
    // Fill V portion at offset qSize + kvDim = 4608
    for (int64_t i = 0; i < numTokens * kvDim; i++) {
        hostValueIn[qSize + kvDim + i] = op::bfloat16(static_cast<float>(i + 1001));
    }

    // 6. Allocate buffers and bind external tensors
    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("keyIn", hostKeyIn.data());
    bufferManager.copyToTensor("valueIn", hostValueIn.data());
    bufferManager.bindOpHandles();

    // Print tiling params
    int opId = 0;  // single op in the graph
    auto* handle = &plan.opHandles[opId];
    auto* tiling = handle ? static_cast<mk::operators::ReshapeAndCacheOpArgs*>(handle->tilingData) : nullptr;
    if (tiling) {
        std::cout << "=== ReshapeAndCache Tiling ===" << std::endl;
        std::cout << "numTokens=" << tiling->numTokens << " numHeads=" << tiling->numHeads
                  << " headSizeK=" << tiling->headSizeK << " headSizeV=" << tiling->headSizeV
                  << " typeByte=" << tiling->typeByte << " tilingKey=" << tiling->tilingKey << std::endl;
        std::cout << "offsetK=" << tiling->offsetK << " offsetV=" << tiling->offsetV
                  << " strideK=" << tiling->strideK << " strideV=" << tiling->strideV << std::endl;
    }
    // Print IO pointers
    for (size_t i = 0; i < 7; i++) {
        std::cout << "  io[" << i << "]=" << handle->io[i] << std::endl;
    }

    // 7. Launch
    std::cout << "Launching mega kernel..." << std::endl;
    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    20, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());

    // 8. Wait for completion
    std::cout << "Waiting for stream sync..." << std::endl;
    aclrtSynchronizeStream(stm);
    std::cout << "Stream sync OK" << std::endl;

    // 9. Read KV cache from device
    std::vector<op::bfloat16> hostKeyCacheOut(numSlots * kvDim);
    std::vector<op::bfloat16> hostValueCacheOut(numSlots * kvDim);
    PK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(hostKeyCacheOut.data(), cacheBytes, keyCacheDevPtr, cacheBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    PK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(hostValueCacheOut.data(), cacheBytes, valueCacheDevPtr, cacheBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    // 10. Verify - slot 0 should have the key/value data
    std::cout << "=== Verification ===" << std::endl;
    int err_cnt = 0;
    for (int64_t i = 0; i < kvDim; i++) {
        float expected = static_cast<float>(hostKeyIn[i]);
        float actual = static_cast<float>(hostKeyCacheOut[i]);  // slot 0, offset 0
        float abs_err = std::abs(actual - expected);
        if (abs_err > 0.1f && err_cnt < 5) {
            std::cout << "keyCache error at [" << i << "]: expected=" << expected << " actual=" << actual << std::endl;
            err_cnt++;
        }
    }
    // V data: expected values from hostValueIn at offset qSize+kvDim
    for (int64_t i = 0; i < kvDim; i++) {
        float expected = static_cast<float>(hostValueIn[qSize + kvDim + i]);
        float actual = static_cast<float>(hostValueCacheOut[i]);  // slot 0, offset 0
        float abs_err = std::abs(actual - expected);
        if (abs_err > 0.1f && err_cnt < 5) {
            std::cout << "valueCache error at [" << i << "]: expected=" << expected << " actual=" << actual << std::endl;
            err_cnt++;
        }
    }

    // Print first 5 values
    std::cout << "First 5 key cache: ";
    for (int i = 0; i < 5; i++) std::cout << static_cast<float>(hostKeyCacheOut[i]) << " ";
    std::cout << std::endl;
    std::cout << "First 5 value cache: ";
    for (int i = 0; i < 5; i++) std::cout << static_cast<float>(hostValueCacheOut[i]) << " ";
    std::cout << std::endl;

    if (err_cnt == 0) {
        std::cout << "PASSED" << std::endl;
    } else {
        std::cout << "FAILED: " << err_cnt << " errors" << std::endl;
    }

    PK_ASSERT(ACL_ERROR_NONE == aclrtFree(keyCacheDevPtr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtFree(valueCacheDevPtr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtFree(slotMappingDevPtr));
    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return err_cnt > 0 ? 1 : 0;
}
