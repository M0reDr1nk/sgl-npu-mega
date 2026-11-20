#include "blade.h"
#include "megakernel.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
using namespace std;
#include "register_moe_gating_topk.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <random>
#include <cstdio>
#include <fstream>

bool ReadFile(const string &filePath, void *buffer, size_t bufferSize)
{
    if (buffer == nullptr) {
        printf("Read file %s failed. Buffer is nullptr.\n", filePath.c_str());
        return false;
    }

    // Open file
    ifstream fd(filePath, ios::binary);
    if (!fd) {
        printf("Open file failed. path = %s.\n", filePath.c_str());
        return false;
    }

    // Load file data in buffer
    filebuf *buf = fd.rdbuf();
    size_t size = buf->pubseekoff(0, ios::end, ios::in);
    if (size == 0) {
        printf("File %s size is 0\n", filePath.c_str());
        return false;
    }
    if (size > bufferSize) {
        printf("File %s size is larger than buffer size.\n", filePath.c_str());
        return false;
    }
    buf->pubseekpos(0, ios::in);
    buf->sgetn(static_cast<char *>(buffer), size);
    return true;
}


int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;
    int64_t row = 8;
    int64_t col = 256;
    int64_t k = 8;
    int64_t coreNum = 8;
    int64_t addBias = 1;
    int64_t kGroup = 1;
    int64_t groupCount = 1;
    int64_t groupSelectMode = 1;
    int64_t renorm = 0;
    int64_t normType = 1;
    int64_t outFlag = 0;
    int64_t hashFlag = 0;

    GraphTensor x = gb.tensor("x", {row, col}, DType::F32).pool(MemoryPool::Recyclable);
    GraphTensor bias = gb.tensor("bias", {col}, DType::F32).pool(MemoryPool::Recyclable);
    GraphTensor workspace = gb.tensor("workspace", {row, col}, DType::F32).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["k"] = static_cast<int64_t>(k);
    attrs.items["coreNum"] = static_cast<int64_t>(coreNum);
    attrs.items["addBias"] = static_cast<int64_t>(addBias);
    attrs.items["kGroup"] = static_cast<int64_t>(kGroup);
    attrs.items["groupCount"] = static_cast<int64_t>(groupCount);
    attrs.items["groupSelectMode"] = static_cast<int64_t>(groupSelectMode);
    attrs.items["renorm"] = static_cast<int64_t>(renorm);
    attrs.items["normType"] = static_cast<int64_t>(normType);
    attrs.items["outFlag"] = static_cast<int64_t>(outFlag);
    attrs.items["hashFlag"] = static_cast<int64_t>(hashFlag);

    auto op_result = ops::moe_gating_topk(attrs, x, bias, workspace);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);
    size_t x_size = row * col;
    size_t bias_size = col;
    size_t workspace_size = row * col;

    size_t y_size = row * k;
    size_t expertIdx_size = row * k;
    size_t out_size = row * k;

    std::vector<float> hostX(x_size);
    std::vector<float> hostBias(bias_size);
    std::vector<float> hostWorkspace(workspace_size);
    std::vector<float> hostY(y_size, float(0.0f));
    std::vector<int32_t> hostExpertIdx(expertIdx_size, 0);
    std::vector<float> hostOut(out_size, float(0.0f));

    ReadFile("./x.bin", hostX.data(), x_size*sizeof(float));
    ReadFile("./bias.bin", hostBias.data(), bias_size*sizeof(float));

    std::vector<float> hostY_golden(y_size, float(0.0f));
    std::vector<int32_t> hostExpertIdx_golden(expertIdx_size, 0);
    ReadFile("./y.bin", hostY_golden.data(), y_size*sizeof(float));
    ReadFile("./expert_idx.bin", hostExpertIdx_golden.data(), expertIdx_size*sizeof(int32_t));

    for (int64_t r = 0; r < row; r++) {
        for (int64_t c = 0; c < col; c++) {
            hostWorkspace[r * col + c] = 0;
        }
    }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.copyToTensor("bias", hostBias.data());
    bufferManager.copyToTensor("workspace", hostWorkspace.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    1, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
    aclrtSynchronizeStream(stm);
    int y = op_result.output(0).id();
    int expertIdx = op_result.output(1).id();
    int out = op_result.output(2).id();
    bufferManager.copyFromTensor(hostY.data(), y);
    bufferManager.copyFromTensor(hostExpertIdx.data(), expertIdx);

    std::cout << "=== MoeGatingTopKSoftmax Test Results ===" << std::endl;
    std::cout << "row=" << row << " col=" << col << " k=" << k << std::endl;

    int err_cnt = 0;
    for(uint32_t i = 0; i < hostY.size(); ++i){
        if(hostY[i] != hostY_golden[i]) {
	    std::cout << "err: " << i << ", " << hostY[i] << ", " << hostY_golden[i] << std::endl;
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "Y compare successed" << std::endl;
    }
    else{
        std::cout << "The value is " << (float)hostY[0] << std::endl;
        std::cout << "Total error count is " << err_cnt << std::endl;
    }

    err_cnt = 0;
    for(uint32_t i = 0; i < hostExpertIdx.size(); ++i){
        if(hostExpertIdx[i] != hostExpertIdx_golden[i]) {
	    std::cout << "err: " << i << ", " << hostExpertIdx[i] << ", " << hostExpertIdx_golden[i] << std::endl;
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "Expert idx compare successed" << std::endl;
    }
    else{
        std::cout << "The value is " << (float)hostExpertIdx[0] << std::endl;
        std::cout << "Total error count is " << err_cnt << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (err_cnt) ? 1 : 0;
}
