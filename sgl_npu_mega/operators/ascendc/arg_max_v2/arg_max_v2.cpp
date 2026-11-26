/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MegaKernel arg_max_v2 测试程序 - 支持 FP16/BF16/FP32
 */

#include "blade.h"
#include "pk_launch.h"
#include "logger.h"
#include "register/register_arg_max_v2.h"
#include "bfloat16.h"

#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <cstdint>
#include <string>

using namespace blade;
using bfloat16 = op::bfloat16;

int main() {
    std::cout << "=== ArgMaxV2 Test ===" << std::endl;
    
    const char* dtypeEnv = std::getenv("TEST_DTYPE");
    std::string testDtype = dtypeEnv ? std::string(dtypeEnv) : "BF16";
    std::cout << "TEST_DTYPE=" << testDtype << std::endl;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    std::cout << "DEVICE_ID=" << deviceId << std::endl;
    
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t batch = 16;
    int64_t vocabSize = 154880;
    std::vector<int64_t> logitsShape = {batch, vocabSize};

    DType inputType;
    if (testDtype == "FP32") {
        inputType = DType::F32;
    } else if (testDtype == "BF16") {
        inputType = DType::BF16;
    } else {
        inputType = DType::FP16;
    }
    
    std::cout << "========================================" << std::endl;
    std::cout << " Testing Config: DType = " << testDtype << " | Vocab = " << vocabSize << std::endl;
    std::cout << "========================================" << std::endl;

    GraphTensor logits = gb.tensor("logits", logitsShape, inputType)
                           .pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["dim"] = static_cast<int64_t>(-1);
    attrs.items["keepdim"] = static_cast<int64_t>(0);

    GraphTensor tokenIds = ops::arg_max_v2(attrs, logits);
    int outId = tokenIds.id();

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        const auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }

    size_t totalElements = batch * vocabSize;
    std::random_device rd;
    std::mt19937 gen(rd());  
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    // 根据精度模式生成数据和期望结果
    std::vector<float> hostLogitsFP32;
    std::vector<half> hostLogitsFP16;
    std::vector<bfloat16> hostLogitsBF16;
    std::vector<int32_t> expectedTokenIds(batch);

    if (inputType == DType::F32) {
        hostLogitsFP32.resize(totalElements);
        for (size_t i = 0; i < totalElements; i++) {
            hostLogitsFP32[i] = dist(gen);
        }
        for (int64_t b = 0; b < batch; b++) {
            auto rowStart = hostLogitsFP32.begin() + (b * vocabSize);
            auto rowEnd = rowStart + vocabSize;
            auto maxIt = std::max_element(rowStart, rowEnd);
            expectedTokenIds[b] = static_cast<int32_t>(std::distance(hostLogitsFP32.begin() + (b * vocabSize), maxIt));
        }
    } else if (inputType == DType::BF16) {
        hostLogitsBF16.resize(totalElements);
        for (size_t i = 0; i < totalElements; i++) {
            hostLogitsBF16[i] = bfloat16(dist(gen));
        }
        for (int64_t b = 0; b < batch; b++) {
            int32_t maxIdx = 0;
            float maxVal = -1e10f;
            for (int64_t i = 0; i < vocabSize; i++) {
                float val = static_cast<float>(hostLogitsBF16[b * vocabSize + i]);
                if (val > maxVal) {
                    maxVal = val;
                    maxIdx = static_cast<int32_t>(i);
                }
            }
            expectedTokenIds[b] = maxIdx;
        }
    } else {
        hostLogitsFP16.resize(totalElements);
        for (size_t i = 0; i < totalElements; i++) {
            hostLogitsFP16[i] = static_cast<half>(dist(gen));
        }
        for (int64_t b = 0; b < batch; b++) {
            int32_t maxIdx = 0;
            float maxVal = -1e10f;
            for (int64_t i = 0; i < vocabSize; i++) {
                float val = static_cast<float>(hostLogitsFP16[b * vocabSize + i]);
                if (val > maxVal) {
                    maxVal = val;
                    maxIdx = static_cast<int32_t>(i);
                }
            }
            expectedTokenIds[b] = maxIdx;
        }
    }

    std::cout << "Expected token IDs: ";
    for (int64_t i = 0; i < batch; i++) {
        std::cout << expectedTokenIds[i] << " ";
    }
    std::cout << std::endl;

    std::vector<int32_t> hostOut(batch, 0);

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();

    if (inputType == DType::F32) {
        bufferManager.copyToTensor("logits", hostLogitsFP32.data());
    } else if (inputType == DType::BF16) {
        bufferManager.copyToTensor("logits", hostLogitsBF16.data());
    } else {
        bufferManager.copyToTensor("logits", hostLogitsFP16.data());
    }
    bufferManager.bindOpHandles();
    
    size_t numTiles = plan.tileGraph.nodes.size();
    uint32_t numBlocks = static_cast<uint32_t>(numTiles);

    // 使用 libprint_callback.so（和其他能跑的算子一样）
    std::string callbackPath = compileOpts.mega_kernel_home + "/libprint_callback.so";
    
    std::cout << "\n=== Launching MegaKernel (" << testDtype << ") ===" << std::endl;
    std::cout << "numBlocks=" << numBlocks << " callback=" << callbackPath << std::endl;

    aclError launchRet = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    numBlocks, 1, stm,
                    callbackPath.c_str(),
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());

    std::cout << "aclrtLaunchMega" << std::endl;
    if (launchRet != ACL_ERROR_NONE) {
        std::cout << "Launch failed!" << std::endl;
        aclrtDestroyStream(stm);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return -1;
    }

    aclError syncRet = aclrtSynchronizeStream(stm);
    std::cout << "aclrtSynchronizeStream" << std::endl;
    if (syncRet != ACL_ERROR_NONE) {
        std::cout << "Sync failed!" << std::endl;
        aclrtDestroyStream(stm);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return -1;
    }

    bufferManager.copyFromTensor(hostOut.data(), outId);

    bool passed = true;
    std::cout << "Predicted token IDs (Output from NPU): ";
    for (int64_t i = 0; i < batch; i++) {
        std::cout << hostOut[i] << " ";
        if (hostOut[i] != expectedTokenIds[i]) passed = false;
    }
    std::cout << std::endl;

    std::cout << (passed ? "Test Pass!" : "Failed!") << std::endl;

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return passed ? 0 : 1;
}