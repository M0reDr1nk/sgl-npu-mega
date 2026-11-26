#include "blade.h"
#include "pk_launch.h"
#include "logger.h"
#include <runtime/runtime/kernel.h>

#include "fp16_t.h"
#include "bfloat16.h"
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

#include "register_flash_attention_infer.h"
#include "op_host/fai_tiling.h"
#include "op_host/common_type.hpp"
#include "print_callback/print_callback.h"

#include <iostream>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <random>

#define AICORE_NUM 24

using std::cerr;
using std::cout;
using std::endl;

int main(int argc, char *argv[]) {
    using namespace blade;

    const char *devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;

    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    // Config
    int32_t batch = 1;
    int32_t numHeads = 40;
    int32_t kvHeads = 8;
    int32_t embeddingSize = 128;
    int32_t blockSize = 128;
    int32_t numTokens = 128;
    int32_t kvSeqlen = 128;
    int32_t maxKvSeqlen = kvSeqlen;
    int32_t numBlocks = batch * ((maxKvSeqlen + blockSize - 1) / blockSize);
    int32_t maskType = 1;

    // Calculate sizes
    uint64_t qoSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint64_t kvSize = (uint64_t)numBlocks * (uint64_t)blockSize *
                      (uint64_t)kvHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint64_t maskSize = 1024 * 1024 * sizeof(fp16_t);
    uint64_t blockTableSize =
        static_cast<uint64_t>(batch * ((maxKvSeqlen + blockSize - 1) / blockSize) * sizeof(int32_t));

    // Workspace sizes
    uint64_t mm1OutSize = AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    uint64_t smOnlineOutSize = AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(fp16_t) * NUM3;
    uint64_t mm2OutSize = AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    uint64_t UpdateSize = AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    uint32_t tilingSize = sizeof(FATilingData);

    // Allocate device memory
    void *qDevice, *kDevice, *vDevice, *maskDevice, *blockTableDevice;
    void *qSeqDevice, *kvSeqDevice;
    void *sDevice, *pDevice, *oTempDevice, *oUpdateDevice, *tilingDevice;

    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&qDevice, qoSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&kDevice, kvSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&vDevice, kvSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&maskDevice, maskSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&blockTableDevice, blockTableSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&qSeqDevice, batch * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&kvSeqDevice, batch * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&sDevice, mm1OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&pDevice, smOnlineOutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&oTempDevice, mm2OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&oUpdateDevice, UpdateSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&tilingDevice, tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // Generate random host data
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    auto genData = [&](auto *buf, size_t n) {
        for (size_t i = 0; i < n; i++) buf[i] = (float)dist(rng);
    };

    std::vector<fp16_t> hostQ(qoSize / sizeof(fp16_t));
    std::vector<fp16_t> hostK(kvSize / sizeof(fp16_t));
    std::vector<fp16_t> hostV(kvSize / sizeof(fp16_t));
    std::vector<fp16_t> hostMask(1024 * 1024);
    std::vector<int32_t> hostBlockTable(numBlocks * 2);
    std::vector<int32_t> hostQSeq(batch, numTokens);
    std::vector<int32_t> hostKvSeq(batch, kvSeqlen);

    genData(hostQ.data(), hostQ.size());
    genData(hostK.data(), hostK.size());
    genData(hostV.data(), hostV.size());
    genData(hostMask.data(), hostMask.size());
    for (size_t i = 0; i < hostBlockTable.size(); i++) {
        hostBlockTable[i] = (int32_t)i; // sequential block mapping
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(qDevice, qoSize, hostQ.data(), qoSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(kDevice, kvSize, hostK.data(), kvSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(vDevice, kvSize, hostV.data(), kvSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(maskDevice, maskSize, hostMask.data(), maskSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(blockTableDevice, blockTableSize, hostBlockTable.data(), blockTableSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(qSeqDevice, batch * sizeof(int32_t), hostQSeq.data(), batch * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(kvSeqDevice, batch * sizeof(int32_t), hostKvSeq.data(), batch * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE));

    // Build the graph
    GraphBuilder gb;
    GraphTensor qTensor = gb.tensor("q", {(int64_t)numTokens, (int64_t)numHeads * (int64_t)embeddingSize}, DType::BF16)
        .pool(MemoryPool::External).addr(qDevice);
    GraphTensor kTensor = gb.tensor("k", {(int64_t)numBlocks * blockSize, (int64_t)kvHeads * (int64_t)embeddingSize}, DType::BF16)
        .pool(MemoryPool::External).addr(kDevice);
    GraphTensor vTensor = gb.tensor("v", {(int64_t)numBlocks * blockSize, (int64_t)kvHeads * (int64_t)embeddingSize}, DType::BF16)
        .pool(MemoryPool::External).addr(vDevice);
    GraphTensor maskTensor = gb.tensor("mask", {1024, 1024}, DType::BF16)
        .pool(MemoryPool::External).addr(maskDevice);
    GraphTensor blockTablesTensor = gb.tensor("blockTables", {(int64_t)numBlocks, 2LL}, DType::I32)
        .pool(MemoryPool::External).addr(blockTableDevice);
    GraphTensor qSeqTensor = gb.tensor("qSeq", {(int64_t)batch}, DType::I32)
        .pool(MemoryPool::External).addr(qSeqDevice);
    GraphTensor kvSeqTensor = gb.tensor("kvSeq", {(int64_t)batch}, DType::I32)
        .pool(MemoryPool::External).addr(kvSeqDevice);

    // Workspace tensors
    GraphTensor wsSTensor = gb.tensor("faiWorkspace_s", {(int64_t)(mm1OutSize / 2)}, DType::BF16)
        .pool(MemoryPool::External).addr(sDevice);
    GraphTensor wsPTensor = gb.tensor("faiWorkspace_p", {(int64_t)(smOnlineOutSize / 2)}, DType::BF16)
        .pool(MemoryPool::External).addr(pDevice);
    GraphTensor wsOTensor = gb.tensor("faiWorkspace_o", {(int64_t)(mm2OutSize / 2)}, DType::BF16)
        .pool(MemoryPool::External).addr(oTempDevice);
    GraphTensor wsOUpdateTensor = gb.tensor("faiWorkspace_oUpdate", {(int64_t)(UpdateSize / 2)}, DType::BF16)
        .pool(MemoryPool::External).addr(oUpdateDevice);
    GraphTensor wsTilingTensor = gb.tensor("faiWorkspace_tilingDevice", {tilingSize}, DType::BF16)
        .pool(MemoryPool::External).addr(tilingDevice);

    // Compute tiling
    uint32_t numHeadsInTile = 16;
    uint32_t group = numHeads / kvHeads;
    uint32_t kvHeadsInTile = (numHeadsInTile + group - 1) / group;
    FATilingData faTilingData;
    {
        FAInfo faInfo;
        faInfo.numTokens = numTokens;
        faInfo.numHeads = numHeadsInTile;
        faInfo.numHeadsTotal = numHeads;
        faInfo.embeddingSize = embeddingSize;
        faInfo.numBlocks = numBlocks;
        faInfo.blockSize = blockSize;
        faInfo.kvHeads = kvHeadsInTile;
        faInfo.kvHeadsTotal = kvHeads;
        faInfo.batch = batch;
        faInfo.maskType = static_cast<MaskType>(maskType);
        FAInferTiling::GetFATilingParam(faInfo, AICORE_NUM, faTilingData, maxKvSeqlen);
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(tilingDevice, tilingSize, &faTilingData, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Call the op
    blade::OpAttributes attrs;
    attrs.items["numHeads"] = (int64_t)numHeads;
    attrs.items["numKvHeads"] = (int64_t)kvHeads;
    attrs.items["headDim"] = (int64_t)embeddingSize;
    attrs.items["numBlocks"] = (int64_t)numBlocks;
    attrs.items["blockSize"] = (int64_t)blockSize;
    attrs.items["batch"] = (int64_t)batch;
    attrs.items["maskType"] = (int64_t)maskType;
    attrs.items["numHeadsInTile"] = (int64_t)numHeadsInTile;
    attrs.items["maxKvSeqLen"] = (int64_t)maxKvSeqlen;

    auto faiResult = ops::tiled_fai(attrs,
        qTensor, kTensor, vTensor, maskTensor, blockTablesTensor,
        qSeqTensor, kvSeqTensor,
        wsSTensor, wsPTensor, wsOTensor, wsOUpdateTensor, wsTilingTensor);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";

    auto plan = planner.buildLaunchPlan<pk_runtime::callbacks::PrintCtx>(graph, compileOpts);

    TileGraphDumpOptions dumpOpts;
    dumpOpts.maxEdges = 200;
    blade::dumpTileGraph(plan.tileGraph, std::cout, dumpOpts);

    BufferManager bufferManager(plan);
    bufferManager.allocate();

    bufferManager.updateTensorAddress("q", qDevice);
    bufferManager.updateTensorAddress("k", kDevice);
    bufferManager.updateTensorAddress("v", vDevice);
    bufferManager.updateTensorAddress("mask", maskDevice);
    bufferManager.updateTensorAddress("blockTables", blockTableDevice);
    bufferManager.updateTensorAddress("qSeq", qSeqDevice);
    bufferManager.updateTensorAddress("kvSeq", kvSeqDevice);
    bufferManager.updateTensorAddress("faiWorkspace_s", sDevice);
    bufferManager.updateTensorAddress("faiWorkspace_p", pDevice);
    bufferManager.updateTensorAddress("faiWorkspace_o", oTempDevice);
    bufferManager.updateTensorAddress("faiWorkspace_oUpdate", oUpdateDevice);
    bufferManager.updateTensorAddress("faiWorkspace_tilingDevice", tilingDevice);

    bufferManager.bindOpHandles();

    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size()));

    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

    // Get output
    std::vector<fp16_t> hostOutput(qoSize / sizeof(fp16_t));
    bufferManager.copyFromTensor(hostOutput.data(), faiResult.id());

    // Check for NaN/Inf — basic sanity check
    int nanCnt = 0, infCnt = 0;
    for (size_t i = 0; i < hostOutput.size(); i++) {
        float v = (float)hostOutput[i];
        if (std::isnan(v)) nanCnt++;
        if (std::isinf(v)) infCnt++;
    }
    cout << "Output stats: " << hostOutput.size() << " elements, "
         << nanCnt << " NaN, " << infCnt << " Inf" << endl;
    cout << "First 5 values: ";
    for (int i = 0; i < 5 && i < (int)hostOutput.size(); i++)
        cout << (float)hostOutput[i] << " ";
    cout << endl;

    if (nanCnt == 0 && infCnt == 0) {
        cout << "FAI forward success (no NaN/Inf)" << endl;
    } else {
        cerr << "FAI forward FAILED: has NaN/Inf in output" << endl;
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return (nanCnt == 0 && infCnt == 0) ? 0 : 1;
}
