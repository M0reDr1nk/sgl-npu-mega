#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

#include "register_grouped_matmul.h"
#include "op_kernel/help_funcs.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <cstdio>

#define ACL_CHECK(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
            fprintf(stderr, "%s:%d aclError: %d\n", __FILE__, __LINE__, __ret);             \
        }                                                                                   \
    } while (0)

// ============================================================================
// Helper: generate an even groupList in cumsum format
// Distributes M rows evenly across numGroups experts
// ============================================================================
static std::vector<int32_t> generateEvenGroupList(int M, int numGroups) {
    std::vector<int32_t> groupList(numGroups);
    int base = M / numGroups;
    int remainder = M % numGroups;
    int cumulative = 0;
    for (int i = 0; i < numGroups; i++) {
        cumulative += base + (i < remainder ? 1 : 0);
        groupList[i] = cumulative;
    }
    return groupList;
}

// ============================================================================
// Golden computation: grouped_matmul Y = A * B in 2D flat layout
// Works for both up_gate and down variants — the math is identical.
// A is row-major [M, K], each expert e uses rows [groupList[e-1]..groupList[e]-1]
// B is column-major [K, N] per expert, stored as [numGroups, K, N]
// Y is row-major [M, N] in 2D flat layout indexed by groupList
// ============================================================================
static void computeGoldenUpGate(
    const std::vector<bfloat16>& hostA,
    const std::vector<bfloat16>& hostBColMajor,
    std::vector<bfloat16>& hostGolden,
    int M, int K, int N, int numGroups,
    const std::vector<int32_t>& hostGroupList)
{
    size_t inGroupOffsetA = 0;
    for (int e = 0; e < numGroups; e++) {
        int32_t currentM = (e == 0) ? hostGroupList[e] : hostGroupList[e] - hostGroupList[e - 1];
        size_t expertOutBase = (e == 0) ? 0 : static_cast<size_t>(hostGroupList[e - 1]) * N;
        for (int i = 0; i < currentM; i++) {
            for (int j = 0; j < N; j++) {
                float accumulator = 0;
                for (int kk = 0; kk < K; kk++) {
                    // B[e] is column-major [K, N]: element (kk, j) at offset j*K + kk
                    accumulator += (float)hostA[inGroupOffsetA + i * K + kk]
                                 * (float)hostBColMajor[e * K * N + j * K + kk];
                }
                hostGolden[expertOutBase + i * N + j] = (bfloat16)accumulator;
            }
        }
        inGroupOffsetA += currentM * K;
    }
}

// ============================================================================
// Run a single grouped_matmul_up_gate test case
// X is 2D [M, K], W is [numGroups, N, K], groupList is [numGroups+1]
// ============================================================================
static int runGroupedMatmulTest(
    int M, int K, int N, int numGroups, int tileN,
    const std::vector<int32_t>& groupList,
    aclrtStream stream, int deviceId)
{
    using namespace blade;

    std::cout << "\n=== Test (up_gate): M=" << M << " K=" << K << " N=" << N
              << " numGroups=" << numGroups << " tileN=" << tileN << " ===" << std::endl;

    // Print groupList for debugging
    std::cout << "groupList: ";
    for (int i = 0; i < numGroups; i++) std::cout << groupList[i] << " ";
    std::cout << "[" << M << "]" << std::endl;

    // ---- Prepare host data ----
    std::vector<bfloat16> hostA(M * K);
    std::vector<bfloat16> hostBColMajor(numGroups * K * N);
    for (int i = 0; i < M * K; i++) hostA[i] = (bfloat16)(float)(i % 256);
    // Use varied B values per expert — uniform B masks nZ offset bugs
    for (int g = 0; g < numGroups; g++)
        for (int i = 0; i < K * N; i++)
            hostBColMajor[g * K * N + i] = (bfloat16)(float)((g * 100 + i % 256) / 512.0f);

    std::vector<int32_t> hostGroupList(numGroups + 1);
    for (int i = 0; i < numGroups; i++) hostGroupList[i] = groupList[i];
    hostGroupList[numGroups] = M;

    // Convert B to NZ layout for device
    std::vector<bfloat16> hostBNZ;
    convertGroupedColMajorBToNZ(hostBColMajor, hostBNZ, N, K, numGroups);

    // ---- Allocate and copy device data for B (External) ----
    size_t bNzSizeBytes = hostBNZ.size() * sizeof(bfloat16);
    void* bDevicePtr = nullptr;
    ACL_CHECK(aclrtMalloc(&bDevicePtr, bNzSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(bDevicePtr, bNzSizeBytes, hostBNZ.data(), bNzSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- Allocate and copy groupList (External) ----
    size_t groupListBytes = hostGroupList.size() * sizeof(int32_t);
    void* groupListDevicePtr = nullptr;
    ACL_CHECK(aclrtMalloc(&groupListDevicePtr, groupListBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(groupListDevicePtr, groupListBytes, hostGroupList.data(), groupListBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- Build graph ----
    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {M, K}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor inputB = gb.tensor("B", {numGroups, N, K}, DType::BF16).pool(MemoryPool::External).addr(bDevicePtr);
    GraphTensor groupListTensor = gb.tensor("groupList", {numGroups + 1}, DType::I32).pool(MemoryPool::External).addr(groupListDevicePtr);

    OpAttributes gmmAttrs;
    gmmAttrs.items["num_experts"] = static_cast<int64_t>(numGroups);
    gmmAttrs.items["tile_n"] = static_cast<int64_t>(tileN);

    auto grouped_mm = blade::ops::tiled_grouped_matmul_up_gate(gmmAttrs, inputA, inputB, groupListTensor);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    // Print op handle info for debugging
    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize;
        if (h.tilingDataSize > 0) {
            auto* args = h.tilingDataAs<mk::operators::GroupedMatmulOpArgs>();
            std::cout << " M=" << args->M << " N=" << args->N << " K=" << args->K
                      << " numGroups=" << args->numGroups << " TN=" << args->TN;
        }
        std::cout << std::endl;
    }

    // ---- Compute golden (2D flat layout) ----
    // The output tensor shape from schema is [numGroups, M, N].
    // The kernel writes in 2D flat layout within this buffer: expert e's output
    // starts at groupList[e-1]*N. Only the first M*N positions are valid.
    // The remaining (numGroups-1)*M*N positions are unused by the kernel.
    size_t outputTensorSize = numGroups * M * N;  // matches schema shape [numGroups, M, N]
    size_t validFlatSize = M * N;                  // 2D flat layout: only M*N elements used

    std::vector<bfloat16> hostResult(outputTensorSize, bfloat16(0));
    std::vector<bfloat16> hostGolden(outputTensorSize, bfloat16(0));
    computeGoldenUpGate(hostA, hostBColMajor, hostGolden, M, K, N, numGroups, hostGroupList);

    // Debug prints
    std::cout << "hostA[0..4]: ";
    for (int i = 0; i < 5; i++) std::cout << (float)hostA[i] << " ";
    std::cout << std::endl;
    std::cout << "hostGolden[0..4]: ";
    for (int i = 0; i < 5; i++) std::cout << (float)hostGolden[i] << " ";
    std::cout << std::endl;

    // ---- Buffer management and launch ----
    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("A", hostA.data());
    bufferManager.updateTensorAddress("B", bDevicePtr);
    bufferManager.updateTensorAddress("groupList", groupListDevicePtr);
    bufferManager.bindOpHandles();

    aclError launchErr = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stream,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true);

    if (launchErr != ACL_SUCCESS) {
        std::cerr << "aclrtLaunchMega failed: " << launchErr << std::endl;
        aclrtFree(bDevicePtr);
        aclrtFree(groupListDevicePtr);
        return 1;
    }

    aclError syncErr = aclrtSynchronizeStream(stream);
    if (syncErr != ACL_SUCCESS) {
        std::cerr << "aclrtSynchronizeStream failed: " << syncErr << std::endl;
        aclrtFree(bDevicePtr);
        aclrtFree(groupListDevicePtr);
        return 1;
    }

    // ---- Copy result and compare ----
    bufferManager.copyFromTensor(hostResult.data(), grouped_mm.id());

    // Compare only the valid 2D flat positions [0, M*N-1].
    // The kernel writes output in 2D flat layout within the 3D tensor buffer.
    // Positions beyond M*N are unused and may contain uninitialized device memory.
    auto errorIndices = CompareData(hostResult, hostGolden, validFlatSize, validFlatSize);

    std::cout << "First 5 output values: ";
    for (size_t i = 0; i < 5 && i < validFlatSize; i++) {
        std::cout << (float)hostResult[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "First 5 golden values: ";
    for (size_t i = 0; i < 5 && i < validFlatSize; i++) {
        std::cout << (float)hostGolden[i] << " ";
    }
    std::cout << std::endl;

    // ---- Cleanup device memory ----
    ACL_CHECK(aclrtFree(bDevicePtr));
    ACL_CHECK(aclrtFree(groupListDevicePtr));

    if (errorIndices.empty()) {
        std::cout << "PASSED" << std::endl;
        return 0;
    } else {
        std::cout << "FAILED with " << errorIndices.size() << " errors" << std::endl;
        std::cout << "First few error indices: ";
        for (size_t i = 0; i < std::min(size_t(10), errorIndices.size()); i++) {
            std::cout << errorIndices[i] << " ";
        }
        std::cout << std::endl;
        return 1;
    }
}

// ============================================================================
// Qwen3-30B-A3B MoE GMM dimensions reference:
// ============================================================================
// Model config:
//   hidden_size         = 2048
//   moe_intermediate_size = 768
//   num_experts         = 128
//   topK                = 8
//
// up_gate (w13) GMM: Y = X * W13
//   X:  [M, hidden_size]              (2D flat, M = batch * topK)
//   W13: [numExperts, moe_intermediate_size*2/TP, hidden_size]
//   K = hidden_size = 2048
//   N = moe_intermediate_size * 2 / TP
//     TP=1: N=1536,  TP=2: N=768,  TP=4: N=384
//   tileN = 16 (production: maximizes N-split parallelism)
//
// down (w2) GMM: Y = X * W2
//   X:  [numExperts, M, moe_intermediate_size/TP]  (3D, 2D flat internally)
//   W2: [numExperts, hidden_size, moe_intermediate_size/TP]
//   K = moe_intermediate_size / TP
//     TP=1: K=768,  TP=2: K=384,  TP=4: K=192
//   N = hidden_size = 2048
//   tileN = hidden_size = 2048 (production: no N-split for down)
//
// Note: Tests use numGroups=4 instead of 128 to keep memory manageable.
//       The nZ offset fix applies per-group, so 4 groups suffices to validate.
// ============================================================================

// ============================================================================
// Run a single grouped_matmul_down test case (3D X input)
// The down variant uses 3D X [numGroups, M, K] and 3D B [numGroups, N, K],
// but the kernel reads/writes A/C in 2D flat layout indexed by groupList.
// ============================================================================
static int runGroupedMatmulDownTest(
    int M, int K, int N, int numGroups, int tileN,
    const std::vector<int32_t>& groupList,
    aclrtStream stream, int deviceId)
{
    using namespace blade;

    std::cout << "\n=== Test (down): M=" << M << " K=" << K << " N=" << N
              << " numGroups=" << numGroups << " tileN=" << tileN << " ===" << std::endl;

    std::cout << "groupList: ";
    for (int i = 0; i < numGroups; i++) std::cout << groupList[i] << " ";
    std::cout << "[" << M << "]" << std::endl;

    // ---- Prepare host data ----
    // A (X) graph tensor is 3D [numGroups, M, K], so copyToTensor needs
    // numGroups*M*K source elements.  The kernel only reads the first M*K
    // elements (2D flat layout), but the buffer must be large enough for
    // the framework to copy into the 3D-shaped device allocation.
    std::vector<bfloat16> hostA(numGroups * M * K, bfloat16(0));
    std::vector<bfloat16> hostBColMajor(numGroups * K * N);
    for (int i = 0; i < M * K; i++) hostA[i] = (bfloat16)(float)(i % 256);
    // Varied B values per expert
    for (int e = 0; e < numGroups; e++) {
        for (int i = 0; i < K * N; i++) {
            float val = 0.1f * ((e + 5) % 10) + 0.01f * (i % 100);
            hostBColMajor[e * K * N + i] = (bfloat16)val;
        }
    }

    std::vector<int32_t> hostGroupList(numGroups + 1);
    for (int i = 0; i < numGroups; i++) hostGroupList[i] = groupList[i];
    hostGroupList[numGroups] = M;

    // Convert B to NZ layout for device
    std::vector<bfloat16> hostBNZ;
    convertGroupedColMajorBToNZ(hostBColMajor, hostBNZ, N, K, numGroups);

    // ---- Allocate and copy device data for B (External) ----
    size_t bNzSizeBytes = hostBNZ.size() * sizeof(bfloat16);
    void* bDevicePtr = nullptr;
    ACL_CHECK(aclrtMalloc(&bDevicePtr, bNzSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(bDevicePtr, bNzSizeBytes, hostBNZ.data(), bNzSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- Allocate and copy groupList (External) ----
    size_t groupListBytes = hostGroupList.size() * sizeof(int32_t);
    void* groupListDevicePtr = nullptr;
    ACL_CHECK(aclrtMalloc(&groupListDevicePtr, groupListBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(groupListDevicePtr, groupListBytes, hostGroupList.data(), groupListBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- Build graph ----
    // Down variant: X is 3D [numGroups, M, K], W is 3D [numGroups, N, K]
    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("X", {numGroups, M, K}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor inputB = gb.tensor("W", {numGroups, N, K}, DType::BF16).pool(MemoryPool::External).addr(bDevicePtr);
    GraphTensor groupListTensor = gb.tensor("groupList", {numGroups + 1}, DType::I32).pool(MemoryPool::External).addr(groupListDevicePtr);

    OpAttributes gmmAttrs;
    gmmAttrs.items["num_experts"] = static_cast<int64_t>(numGroups);
    gmmAttrs.items["tile_n"] = static_cast<int64_t>(tileN);

    auto grouped_mm = blade::ops::tiled_grouped_matmul_down(gmmAttrs, inputA, inputB, groupListTensor);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    // Print op handle info
    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize;
        if (h.tilingDataSize > 0) {
            auto* args = h.tilingDataAs<mk::operators::GroupedMatmulOpArgs>();
            std::cout << " M=" << args->M << " N=" << args->N << " K=" << args->K
                      << " numGroups=" << args->numGroups << " TN=" << args->TN;
        }
        std::cout << std::endl;
    }

    // ---- Compute golden (2D flat layout) ----
    // The down kernel also writes in 2D flat layout indexed by groupList.
    // Output shape from schema: [numGroups, M, N] — same as up_gate.
    size_t outputTensorSize = numGroups * M * N;
    size_t validFlatSize = M * N;

    std::vector<bfloat16> hostResult(outputTensorSize, bfloat16(0));
    std::vector<bfloat16> hostGolden(outputTensorSize, bfloat16(0));
    // Golden computation is identical: A*M = row-major flat, B = col-major per expert
    computeGoldenUpGate(hostA, hostBColMajor, hostGolden, M, K, N, numGroups, hostGroupList);

    // Debug prints
    std::cout << "hostA[0..4]: ";
    for (int i = 0; i < 5; i++) std::cout << (float)hostA[i] << " ";
    std::cout << std::endl;
    std::cout << "hostGolden[0..4]: ";
    for (int i = 0; i < 5; i++) std::cout << (float)hostGolden[i] << " ";
    std::cout << std::endl;

    // ---- Buffer management and launch ----
    BufferManager bufferManager(plan);
    bufferManager.allocate();
    // Copy A as 2D flat data — the framework maps it into the 3D tensor buffer
    bufferManager.copyToTensor("X", hostA.data());
    bufferManager.updateTensorAddress("W", bDevicePtr);
    bufferManager.updateTensorAddress("groupList", groupListDevicePtr);
    bufferManager.bindOpHandles();

    aclError launchErr = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stream,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true);

    if (launchErr != ACL_SUCCESS) {
        std::cerr << "aclrtLaunchMega failed: " << launchErr << std::endl;
        aclrtFree(bDevicePtr);
        aclrtFree(groupListDevicePtr);
        return 1;
    }

    aclError syncErr = aclrtSynchronizeStream(stream);
    if (syncErr != ACL_SUCCESS) {
        std::cerr << "aclrtSynchronizeStream failed: " << syncErr << std::endl;
        aclrtFree(bDevicePtr);
        aclrtFree(groupListDevicePtr);
        return 1;
    }

    // ---- Copy result and compare ----
    bufferManager.copyFromTensor(hostResult.data(), grouped_mm.id());

    auto errorIndices = CompareData(hostResult, hostGolden, validFlatSize, validFlatSize);

    std::cout << "First 5 output values: ";
    for (size_t i = 0; i < 5 && i < validFlatSize; i++) {
        std::cout << (float)hostResult[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "First 5 golden values: ";
    for (size_t i = 0; i < 5 && i < validFlatSize; i++) {
        std::cout << (float)hostGolden[i] << " ";
    }
    std::cout << std::endl;

    // ---- Cleanup device memory ----
    ACL_CHECK(aclrtFree(bDevicePtr));
    ACL_CHECK(aclrtFree(groupListDevicePtr));

    if (errorIndices.empty()) {
        std::cout << "PASSED" << std::endl;
        return 0;
    } else {
        std::cout << "FAILED with " << errorIndices.size() << " errors" << std::endl;
        std::cout << "First few error indices: ";
        for (size_t i = 0; i < std::min(size_t(10), errorIndices.size()); i++) {
            std::cout << errorIndices[i] << " ";
        }
        std::cout << std::endl;
        return 1;
    }
}

// ============================================================================
// Main: run multiple test cases covering N-splitting scenarios
// ============================================================================
int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    int failures = 0;

    // =======================================================================
    // Section 1: Basic N-splitting scenarios (original tests)
    // =======================================================================

    // -----------------------------------------------------------------------
    // Test 1: No N-split (tileN = N, single N-tile per expert)
    // N=256, tileN=256 -> 1 N-tile per expert, total tiles = numGroups * 1
    // -----------------------------------------------------------------------
    {
        const int M = 16, K = 128, N = 256, numGroups = 4, tileN = 256;
        std::vector<int32_t> groupList = {4, 8, 12, 16};
        failures += runGroupedMatmulTest(M, K, N, numGroups, tileN, groupList, stm, deviceId);
    }

    // -----------------------------------------------------------------------
    // Test 2: 2-way N-split (N/tileN = 2 N-tiles per expert)
    // N=256, tileN=128 -> 2 N-tiles per expert, total tiles = numGroups * 2
    // -----------------------------------------------------------------------
    {
        const int M = 16, K = 128, N = 256, numGroups = 4, tileN = 128;
        std::vector<int32_t> groupList = {6, 7, 12, 16};
        failures += runGroupedMatmulTest(M, K, N, numGroups, tileN, groupList, stm, deviceId);
    }

    // -----------------------------------------------------------------------
    // Test 3: 4-way N-split (N/tileN = 4 N-tiles per expert)
    // N=256, tileN=64 -> 4 N-tiles per expert, total tiles = numGroups * 4
    // -----------------------------------------------------------------------
    {
        const int M = 16, K = 128, N = 256, numGroups = 4, tileN = 64;
        std::vector<int32_t> groupList = {6, 7, 12, 16};
        failures += runGroupedMatmulTest(M, K, N, numGroups, tileN, groupList, stm, deviceId);
    }

    // -----------------------------------------------------------------------
    // Test 4: N-split with divisible N
    // N=192, tileN=64 -> 3 N-tiles per expert, exactly divisible
    // -----------------------------------------------------------------------
    {
        const int M = 16, K = 128, N = 192, numGroups = 4, tileN = 64;
        std::vector<int32_t> groupList = {4, 8, 12, 16};
        failures += runGroupedMatmulTest(M, K, N, numGroups, tileN, groupList, stm, deviceId);
    }

    // -----------------------------------------------------------------------
    // Test 5: N-split with non-aligned N (nZ padding — the bug case)
    // N=200, tileN=64 -> ceil(200/64)=3 N-tiles, last tile covers 72 cols
    // -----------------------------------------------------------------------
    {
        const int M = 16, K = 128, N = 200, numGroups = 4, tileN = 64;
        std::vector<int32_t> groupList = {4, 8, 12, 16};
        failures += runGroupedMatmulTest(M, K, N, numGroups, tileN, groupList, stm, deviceId);
    }

    // -----------------------------------------------------------------------
    // Test 6: Larger problem with more groups and N-split
    // M=32, K=128, N=256, numGroups=8, tileN=128
    // -----------------------------------------------------------------------
    {
        const int M = 32, K = 128, N = 256, numGroups = 8, tileN = 128;
        std::vector<int32_t> groupList = {4, 8, 12, 16, 20, 24, 28, 32};
        failures += runGroupedMatmulTest(M, K, N, numGroups, tileN, groupList, stm, deviceId);
    }

    // =======================================================================
    // Section 2: Qwen3-30B up_gate (w13) tests
    // K=2048, N=moe_intermediate_size*2/TP, tileN=16, numGroups=4
    // M = batch * topK = batch * 8
    // =======================================================================
    {
        constexpr int HIDDEN = 2048;
        constexpr int MOE_INTER = 768;
        constexpr int TOPK = 8;
        constexpr int NUM_GROUPS = 4;
        constexpr int TILE_N = 16;
        constexpr int K = HIDDEN;

        int tps[] = {1, 2, 4};
        int batches[] = {1, 2, 4, 8, 16, 32};

        for (int tp : tps) {
            int N = MOE_INTER * 2 / tp;
            for (int batch : batches) {
                int M = batch * TOPK;
                auto gl = generateEvenGroupList(M, NUM_GROUPS);
                std::cout << "\n--- Qwen3-30B up_gate: TP=" << tp
                          << " batch=" << batch
                          << " M=" << M << " K=" << K << " N=" << N
                          << " tileN=" << TILE_N << " ---" << std::endl;
                failures += runGroupedMatmulTest(M, K, N, NUM_GROUPS, TILE_N, gl, stm, deviceId);
            }
        }
    }

    // =======================================================================
    // Section 3: Qwen3-30B down (w2) tests
    // K=moe_intermediate_size/TP, N=2048, numGroups=4
    // M = batch * topK = batch * 8
    // Production: tileN=2048 (no N-split for down)
    // =======================================================================
    {
        constexpr int HIDDEN = 2048;
        constexpr int MOE_INTER = 768;
        constexpr int TOPK = 8;
        constexpr int NUM_GROUPS = 4;
        constexpr int N = HIDDEN;
        constexpr int TILE_N = HIDDEN;  // Production: no N-split for down

        int tps[] = {1, 2, 4};
        int batches[] = {1, 2, 4, 8, 16, 32};

        for (int tp : tps) {
            int K = MOE_INTER / tp;
            for (int batch : batches) {
                int M = batch * TOPK;
                auto gl = generateEvenGroupList(M, NUM_GROUPS);
                std::cout << "\n--- Qwen3-30B down: TP=" << tp
                          << " batch=" << batch
                          << " M=" << M << " K=" << K << " N=" << N
                          << " tileN=" << TILE_N << " ---" << std::endl;
                failures += runGroupedMatmulDownTest(M, K, N, NUM_GROUPS, TILE_N, gl, stm, deviceId);
            }
        }
    }

    // =======================================================================
    // Section 4: Down with N-split (stress test)
    // TP=4, batch=4, tileN=256 — exercises N-splitting in the down variant
    // K=192, N=2048, tileN=256 -> 8 N-tiles per expert
    // =======================================================================
    {
        const int M = 32, K = 192, N = 2048, numGroups = 4, tileN = 256;
        auto gl = generateEvenGroupList(M, numGroups);
        std::cout << "\n--- Qwen3-30B down N-split stress: TP=4 batch=4 tileN=256 ---" << std::endl;
        failures += runGroupedMatmulDownTest(M, K, N, numGroups, tileN, gl, stm, deviceId);
    }

    // ---- Summary ----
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
