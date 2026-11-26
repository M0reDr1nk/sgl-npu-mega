#include "blade.h"
#include "pk_launch.h"
#include "fp16_t.h"
#include "bfloat16.h"
 
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;
 
#include "register_rain_fusion_attention.h"
#include "op_host/rain_fusion_attention_tiling.h"
#include "print_callback/print_callback.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include <algorithm>
#include <initializer_list>

#define AICORE_NUM 24
 
using std::cout;
using std::cerr;
using std::endl;

template <typename T>
uint32_t CeilDiv(T x, T y)
{
    return y == 0 ? static_cast<uint32_t>(x) : static_cast<uint32_t>((x + y - 1) / y);
}

struct DebugRecord {
    uint32_t magic;
    uint32_t phase;
    uint32_t tileId;
    uint32_t rawCoreIdx;
    uint32_t blockIdx;
    uint32_t subIdx;
    uint32_t kvSIdx;
    uint32_t stackSeqCount;
    uint32_t curStackTileMod;
    uint32_t line;
    uint32_t reserved0;
    uint32_t reserved1;
};

int main(int argc, char *argv[])
{
    using namespace blade;
 
    const char *devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 12;
 
    aclrtStream stm = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));
 
    // TND config, first version keeps it simple and dense-sparse equivalent.
    int32_t batch = 1;
    int32_t qSeqlen = 256;
    int32_t kvSeqlen = 512;
    int32_t numHeads = 1;
    int32_t numKvHeads = 1;
    int32_t headDim = 128;
    int32_t blockShapeX = 128;
    int32_t blockShapeY = 128;
    int32_t innerPrecise = 0; // 0=float softmax, 1=half softmax
    int32_t dtype = 0;        // assume 0=FP16 in RainFusion tiling/kernel
    int32_t layout = 0;       // 0=TND
 
    int64_t totalQTokens = static_cast<int64_t>(batch) * qSeqlen;
    int64_t totalKvTokens = static_cast<int64_t>(batch) * kvSeqlen;
 
    int32_t qBlockNum = CeilDiv(qSeqlen, blockShapeX);
    int32_t kvBlockNum = CeilDiv(kvSeqlen, blockShapeY);
    int32_t maxKvBlockNum = kvBlockNum;
 
    // NOTE: select_idx shape is [QBigBlockCount, numHeads, maxKvBlockNum].
    int32_t selectQBlockNum = batch * qBlockNum;
 
    size_t qElementNum = static_cast<size_t>(totalQTokens) * numHeads * headDim;
    size_t kvElementNum = static_cast<size_t>(totalKvTokens) * numKvHeads * headDim;
    size_t outputElementNum = qElementNum;
    size_t selectIdxElementNum = static_cast<size_t>(selectQBlockNum) * numHeads * maxKvBlockNum;
    size_t selectNumElementNum = static_cast<size_t>(selectQBlockNum) * numHeads;
 
    size_t qSize = qElementNum * sizeof(fp16_t);
    size_t kvSize = kvElementNum * sizeof(fp16_t);
    size_t outputSize = outputElementNum * sizeof(fp16_t);
    size_t selectIdxSize = selectIdxElementNum * sizeof(int64_t);
    size_t selectNumSize = selectNumElementNum * sizeof(int64_t);
    size_t blockShapeSize = 2 * sizeof(int64_t);
    size_t seqLenSize = batch * sizeof(int64_t);
    size_t blockTableElementNum = 1; // dummy，non-paged 不真正使用
    size_t blockTableSize = blockTableElementNum * sizeof(int32_t);

    constexpr uint32_t WORKSPACE_BLOCK_SIZE_DB = Mega::RAIN_FUSION_WORKSPACE_BLOCK_SIZE_DB;    
    constexpr uint32_t workspaceBufferNum = Mega::RAIN_FUSION_WORKSPACE_BUFFER_NUM; 
    constexpr uint32_t PRE_LAUNCH = Mega::RAIN_FUSION_PRE_LAUNCH;    

    // Workspace: keep compatible with original RainFusion workspace partition.
    uint64_t mm1OutSize = AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * 3;
    uint64_t smOnlineOutSize = AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(fp16_t) * 3;
    uint64_t mm2OutSize = AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * 3;
    uint64_t updateSize = AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * 3;
    uint64_t workspaceSize = mm1OutSize + smOnlineOutSize + mm2OutSize + updateSize;
 
    void *qDevice = nullptr;
    void *kDevice = nullptr;
    void *vDevice = nullptr;
    void *selectIdxDevice = nullptr;
    void *selectNumDevice = nullptr;
    void *blockShapeDevice = nullptr;
    void *actualSeqDevice = nullptr;
    void *actualSeqKvDevice = nullptr;

    void *workspaceDevice = nullptr;
    void *workspaceSDevice = nullptr;
    void *workspacePDevice = nullptr;
    void *workspaceOTmpDevice = nullptr;
    void *workspaceOUpdateDevice = nullptr;
    void *blockTableDevice = nullptr;

    uint64_t workspaceSSize =
        AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * (PRE_LAUNCH + 1);
    uint64_t workspacePSize =
        AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(fp16_t) * (PRE_LAUNCH + 1);
    uint64_t workspaceOTmpSize =
        AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * (PRE_LAUNCH + 1);
    uint64_t workspaceOUpdateSize =
        AICORE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * (PRE_LAUNCH + 1);
    
    constexpr uint32_t DEBUG_RECORD_NUM = 4096;
    size_t debugSize = DEBUG_RECORD_NUM * sizeof(DebugRecord);

    void *debugDevice = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&debugDevice, debugSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemset(debugDevice, debugSize, 0, debugSize));

    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&qDevice, qSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&kDevice, kvSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&vDevice, kvSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&selectIdxDevice, selectIdxSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&selectNumDevice, selectNumSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&blockShapeDevice, blockShapeSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&actualSeqDevice, seqLenSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&actualSeqKvDevice, seqLenSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&workspaceSDevice, workspaceSSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&workspacePDevice, workspacePSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&workspaceOTmpDevice, workspaceOTmpSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&workspaceOUpdateDevice, workspaceOUpdateSize, ACL_MEM_MALLOC_HUGE_FIRST));
    // MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&workspaceDevice, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&blockTableDevice, blockTableSize, ACL_MEM_MALLOC_HUGE_FIRST));

    std::vector<fp16_t> hostQ(qElementNum, static_cast<fp16_t>(0.0f));
    std::vector<fp16_t> hostK(kvElementNum, static_cast<fp16_t>(0.0f));
    std::vector<fp16_t> hostV(kvElementNum, static_cast<fp16_t>(0.0f));
    std::vector<int64_t> hostSelectIdx(selectIdxElementNum, -1);
    std::vector<int64_t> hostSelectNum(selectNumElementNum, 0);
    std::vector<int64_t> hostBlockShape = {blockShapeX, blockShapeY};
    std::vector<int64_t> hostActualSeq(batch, qSeqlen);
    std::vector<int64_t> hostActualSeqKv(batch, kvSeqlen);
    
    // 不做稀疏设置，此处hostSelectIdx选择所有的KV block
    // for (int32_t qb = 0; qb < selectQBlockNum; ++qb) {
    //     for (int32_t h = 0; h < numHeads; ++h) {
    //         hostSelectNum[qb * numHeads + h] = maxKvBlockNum;
    //         int64_t base = static_cast<int64_t>((qb * numHeads + h) * maxKvBlockNum);
    //         for (int32_t kvb = 0; kvb < maxKvBlockNum; ++kvb) {
    //             hostSelectIdx[base + kvb] = kvb; //样例未做稀疏，所有kv block都选中
    //         }
    //     }
    // }

    // 每个block 设置为 V[j, d] = 0 + 0.001 * d
    for (int64_t t = 0; t < totalKvTokens; ++t) {
        int32_t kvBlock = static_cast<int32_t>(t / blockShapeY);
        for (int32_t h = 0; h < numKvHeads; ++h) {
            for (int32_t d = 0; d < headDim; ++d) {
                float val = static_cast<float>(kvBlock) + 0.001f * static_cast<float>(d);
                size_t idx = (static_cast<size_t>(t) * numKvHeads + h) * headDim + d;
                hostV[idx] = static_cast<fp16_t>(val);
            }
        }
    }
    // V block 0: 0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007
    // V block 1: 1, 1.001, 1.002, 1.003, 1.004, 1.005, 1.006, 1.007
    // V block 2: 2, 2.001, 2.002, 2.003, 2.004, 2.005, 2.006, 2.007
    // V block 3: 3, 3.001, 3.002, 3.003, 3.004, 3.005, 3.006, 3.007

    
    auto setSelect = [&](int32_t qb, int32_t h, std::initializer_list<int64_t> blocks) {
        int64_t base = static_cast<int64_t>((qb * numHeads + h) * maxKvBlockNum);
        hostSelectNum[qb * numHeads + h] = static_cast<int64_t>(blocks.size());

        int32_t i = 0;
        for (int64_t kvb : blocks) {
            hostSelectIdx[base + i] = kvb;
            ++i;
        }
    };

    // 稀疏选择。
    // Q block 0 只看 KV block 0；Q block 1 只看 KV block 2 和 3。
    // 因为 Q/K 全 0，所以期望：
    //   Q block 0 输出 ≈ 0.0 + 0.001 * d
    //   Q block 1 输出 ≈ 2.5 + 0.001 * d
    
    setSelect(0, 0, {0});
    setSelect(1, 0, {2, 3});
    
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(qDevice, qSize, hostQ.data(), qSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(kDevice, kvSize, hostK.data(), kvSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(vDevice, kvSize, hostV.data(), kvSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(selectIdxDevice, selectIdxSize, hostSelectIdx.data(), selectIdxSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(selectNumDevice, selectNumSize, hostSelectNum.data(), selectNumSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(blockShapeDevice, blockShapeSize, hostBlockShape.data(), blockShapeSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(actualSeqDevice, seqLenSize, hostActualSeq.data(), seqLenSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(actualSeqKvDevice, seqLenSize, hostActualSeqKv.data(), seqLenSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE ==aclrtMemset(workspaceSDevice, workspaceSSize, 0, workspaceSSize));
    MK_ASSERT(ACL_ERROR_NONE ==aclrtMemset(workspacePDevice, workspacePSize, 0, workspacePSize));
    MK_ASSERT(ACL_ERROR_NONE ==aclrtMemset(workspaceOTmpDevice, workspaceOTmpSize, 0, workspaceOTmpSize));
    MK_ASSERT(ACL_ERROR_NONE ==aclrtMemset(workspaceOUpdateDevice, workspaceOUpdateSize, 0, workspaceOUpdateSize));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemset(blockTableDevice, blockTableSize, 0, blockTableSize));
 
    GraphBuilder gb;
    GraphTensor debugTensor = gb.tensor(
            "debug_buf",
            {static_cast<int64_t>(debugSize / sizeof(uint32_t))},
            DType::I32)
            .pool(MemoryPool::External)
            .addr(debugDevice);
 
    GraphTensor qTensor = gb.tensor("q", {totalQTokens, numHeads, headDim}, DType::FP16)
        .pool(MemoryPool::External).addr(qDevice);
    GraphTensor kTensor = gb.tensor("k", {totalKvTokens, numKvHeads, headDim}, DType::FP16)
        .pool(MemoryPool::External).addr(kDevice);
    GraphTensor vTensor = gb.tensor("v", {totalKvTokens, numKvHeads, headDim}, DType::FP16)
        .pool(MemoryPool::External).addr(vDevice);
    GraphTensor selectIdxTensor = gb.tensor("select_idx", {selectQBlockNum, numHeads, maxKvBlockNum}, DType::I64)
        .pool(MemoryPool::External).addr(selectIdxDevice);
    GraphTensor selectNumTensor = gb.tensor("select_num_idx", {selectQBlockNum, numHeads}, DType::I64)
        .pool(MemoryPool::External).addr(selectNumDevice);
    GraphTensor blockShapeTensor = gb.tensor("block_shape", {2}, DType::I64)
        .pool(MemoryPool::External).addr(blockShapeDevice);
    GraphTensor actualSeqTensor = gb.tensor("actual_seq_lengths", {batch}, DType::I64)
        .pool(MemoryPool::External).addr(actualSeqDevice);
    GraphTensor actualSeqKvTensor = gb.tensor("actual_seq_lengths_kv", {batch}, DType::I64)
        .pool(MemoryPool::External).addr(actualSeqKvDevice);
 
    GraphTensor wsSTensor = gb.tensor("workspace_s",
        {static_cast<int64_t>(workspaceSSize / sizeof(float))}, DType::F32)
        .pool(MemoryPool::External).addr(workspaceSDevice);
    
    GraphTensor wsPTensor = gb.tensor("workspace_p",
        {static_cast<int64_t>(workspacePSize / sizeof(fp16_t))}, DType::FP16)
        .pool(MemoryPool::External).addr(workspacePDevice);
    
    GraphTensor wsOTmpTensor = gb.tensor("workspace_o_tmp",
        {static_cast<int64_t>(workspaceOTmpSize / sizeof(float))}, DType::F32)
        .pool(MemoryPool::External).addr(workspaceOTmpDevice);
    
    GraphTensor wsOUpdateTensor = gb.tensor("workspace_o_update",
        {static_cast<int64_t>(workspaceOUpdateSize / sizeof(float))}, DType::F32)
        .pool(MemoryPool::External).addr(workspaceOUpdateDevice);
    GraphTensor blockTableTensor = gb.tensor("block_table", {static_cast<int64_t>(blockTableElementNum)}, DType::I32)
        .pool(MemoryPool::External).addr(blockTableDevice);


    blade::OpAttributes attrs;
    attrs.items["block_m"] = static_cast<int64_t>(blockShapeX);
    attrs.items["block_n"] = static_cast<int64_t>(blockShapeY);
    attrs.items["max_q_seq_len"] = static_cast<int64_t>(qSeqlen);
    attrs.items["max_kv_seq_len"] = static_cast<int64_t>(kvSeqlen);
    attrs.items["layout"] = static_cast<int64_t>(layout);
    attrs.items["dtype"] = static_cast<int64_t>(dtype);
    attrs.items["inner_precise"] = static_cast<int64_t>(innerPrecise);
    attrs.items["mask_type"] = 0LL;
    attrs.items["sparse_mode"] = 0LL;
    attrs.items["core_num"] = static_cast<int64_t>(AICORE_NUM);
 
    // Pick the call form that matches your generated register function.
    // If schema has 13 inputs:
    auto result = ops::rain_fusion_attention(
        attrs,
        qTensor, kTensor, vTensor,
        selectIdxTensor, selectNumTensor, blockShapeTensor,
        actualSeqTensor, actualSeqKvTensor,
        wsSTensor, wsPTensor, wsOTmpTensor, wsOUpdateTensor, blockTableTensor, debugTensor);
    
 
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
    
    bufferManager.updateTensorAddress("debug_buf", debugDevice);

    bufferManager.updateTensorAddress("q", qDevice);
    bufferManager.updateTensorAddress("k", kDevice);
    bufferManager.updateTensorAddress("v", vDevice);
    bufferManager.updateTensorAddress("select_idx", selectIdxDevice);
    bufferManager.updateTensorAddress("select_num_idx", selectNumDevice);
    bufferManager.updateTensorAddress("block_shape", blockShapeDevice);
    bufferManager.updateTensorAddress("actual_seq_lengths", actualSeqDevice);
    bufferManager.updateTensorAddress("actual_seq_lengths_kv", actualSeqKvDevice);
    bufferManager.updateTensorAddress("workspace_s", workspaceSDevice);
    bufferManager.updateTensorAddress("workspace_p", workspacePDevice);
    bufferManager.updateTensorAddress("workspace_o_tmp", workspaceOTmpDevice);
    bufferManager.updateTensorAddress("workspace_o_update", workspaceOUpdateDevice);
    bufferManager.updateTensorAddress("block_table", blockTableDevice);
    // Only needed if workspace is part of schema/ios.
    // bufferManager.updateTensorAddress("rain_fusion_workspace", workspaceDevice);
 
    bufferManager.bindOpHandles();
 
    cout << "Op handles:" << endl;
    for (size_t i = 0; i < plan.opHandles.size(); ++i) {
        const auto &h = plan.opHandles[i];
        cout << "  op[" << i << "] kernel=" << h.kernelName
             << " object=" << h.objectPath
             << " tilingDataSize=" << h.tilingDataSize << endl;
    }
 
    auto ret = aclrtLaunchMega(
        plan.opHandles.data(),
        plan.opHandles.size(),
        AICORE_NUM,
        1,
        stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(),
        plan.serializedCbCtx.size());

    // std::cout << "aclrtLaunchMega ret=" << ret << aclGetRecentErrMsg() << std::endl;
    // MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

    aclError ret1 = aclrtSynchronizeStream(stm);
    if (ret1 != ACL_SUCCESS) {
        fprintf(stderr,
                "aclrtSynchronizeStream failed, ret=%d, ACL_SUCCESS = %d ,msg=%s\n",
                ret1,
                ACL_SUCCESS,
                aclGetRecentErrMsg());
    }
    std::vector<DebugRecord> hostDebug(DEBUG_RECORD_NUM);

    aclError dbgRet = aclrtMemcpy(
        hostDebug.data(),
        debugSize,
        debugDevice,
        debugSize,
        ACL_MEMCPY_DEVICE_TO_HOST);

    std::cout << "copy debug ret=" << dbgRet << std::endl;

    for (size_t i = 0; i < hostDebug.size(); ++i) {
        const auto &r = hostDebug[i];
        if (r.magic != 0x5A5AA5A5) {
            continue;
        }

        std::cout
            << "DBG[" << i << "]"
            << " phase=" << r.phase
            << " tileId=" << r.tileId
            << " rawCoreIdx=" << r.rawCoreIdx
            << " blockIdx=" << r.blockIdx
            << " subIdx=" << r.subIdx
            << " kvSIdx=" << r.kvSIdx
            << " stackSeqCount=" << r.stackSeqCount
            << " slot=" << r.curStackTileMod
            << " line=" << r.line
            << std::endl;
    }

    std::vector<fp16_t> hostOutput(outputElementNum, static_cast<fp16_t>(0.0f));
    bufferManager.copyFromTensor(hostOutput.data(), result.id());
    
    auto expectedValue = [&](int32_t q, int32_t h, int32_t d) -> float {
        int32_t qBlock = q / blockShapeX;
        int64_t selectBase = static_cast<int64_t>((qBlock * numHeads + h) * maxKvBlockNum);
        int32_t selectNum = static_cast<int32_t>(hostSelectNum[qBlock * numHeads + h]);

        if (selectNum == 0) {
            return 0.0f;
        }

        float sum = 0.0f;
        int32_t count = 0;
        int32_t kvHead = h;
        for (int32_t s = 0; s < selectNum; ++s) {
            int32_t kvBlock = static_cast<int32_t>(hostSelectIdx[selectBase + s]);
            int32_t kvStart = kvBlock * blockShapeY;
            int32_t kvEnd = std::min(kvStart + blockShapeY, kvSeqlen);
            for (int32_t kv = kvStart; kv < kvEnd; ++kv) {
                size_t vIdx = (static_cast<size_t>(kv) * numKvHeads + kvHead) * headDim + d;
                sum += static_cast<float>(hostV[vIdx]);
                ++count;
            }
        }

        return count == 0 ? 0.0f : (sum / static_cast<float>(count));
    };

    int nanCnt = 0;
    int infCnt = 0;
    int errCnt = 0;
    float maxAbsErr = 0.0f;
    constexpr float atol = 8e-2f;
    constexpr float rtol = 8e-2f;
 
    for (size_t i = 0; i < hostOutput.size(); ++i) {
        float actual = static_cast<float>(hostOutput[i]);
        if (std::isnan(actual)) {
            ++nanCnt;
            continue;
        }
        if (std::isinf(actual)) {
            ++infCnt;
            continue;
        }
        int32_t d = static_cast<int32_t>(i % headDim);
        int32_t h = static_cast<int32_t>((i / headDim) % numHeads);
        int32_t q = static_cast<int32_t>(i / (numHeads * headDim));
        float expected = expectedValue(q, h, d);
        float absErr = std::abs(actual - expected);
        float tol = atol + rtol * std::abs(expected);

        maxAbsErr = std::max(maxAbsErr, absErr);
        if (absErr > tol) {
            if (errCnt < 16) {
                cout << "Mismatch at " << i
                     << " [q=" << q << ", h=" << h << ", d=" << d << "]"
                     << ": actual=" << actual
                     << ", expected=" << expected
                     << ", absErr=" << absErr
                     << ", tol=" << tol << endl;
            }
            ++errCnt;
        }
    }

    auto printToken = [&](int32_t q, int32_t h) {
        cout << "O[q=" << q << ", h=" << h << "] first 8: ";
        for (int32_t d = 0; d < 8; ++d) {
            size_t idx = (static_cast<size_t>(q) * numHeads + h) * headDim + d;
            cout << static_cast<float>(hostOutput[idx])
                 << "(ref=" << expectedValue(q, h, d) << ") ";
        }
        cout << endl;
    };

 
    cout << "Output first 8 values: ";
    for (int i = 0; i < 8 && i < static_cast<int>(hostOutput.size()); ++i) {
        cout << static_cast<float>(hostOutput[i]) << " ";
    }
    cout << endl;
    
    printToken(0, 0);
    printToken(127, 0);
    printToken(128, 0);
    printToken(255, 0);
 
    cout << "Output stats: elements=" << hostOutput.size()
         << ", NaN=" << nanCnt
         << ", Inf=" << infCnt
         << ", errCnt=" << errCnt
         << ", maxAbsErr=" << maxAbsErr << endl;
 
    bool pass = (nanCnt == 0 && infCnt == 0 && errCnt == 0);
    if (pass) {
        cout << "RainFusionAttention MK sanity test passed." << endl;
    } else {
        cerr << "RainFusionAttention MK sanity test FAILED." << endl;
    }
 
    aclrtFree(qDevice);
    aclrtFree(kDevice);
    aclrtFree(vDevice);
    aclrtFree(selectIdxDevice);
    aclrtFree(selectNumDevice);
    aclrtFree(blockShapeDevice);
    aclrtFree(actualSeqDevice);
    aclrtFree(actualSeqKvDevice);
    aclrtFree(workspaceSDevice);
    aclrtFree(workspacePDevice);
    aclrtFree(workspaceOTmpDevice);
    aclrtFree(workspaceOUpdateDevice);
    aclrtFree(blockTableDevice);

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());
 
    return pass ? 0 : 1;
}