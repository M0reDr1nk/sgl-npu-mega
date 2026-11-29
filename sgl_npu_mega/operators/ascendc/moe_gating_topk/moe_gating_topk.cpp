#include "blade.h"
#include "pk_launch.h"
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
#include <utility>

// This case uses one expert group and normalized sigmoid weights. Generate
// its reference from the actual inputs instead of relying on stale binary
// fixtures whose k/scaling parameters may differ from the launch attributes.
void ComputeReference(const std::vector<float> &x, const std::vector<float> &bias,
    int64_t rows, int64_t columns, int64_t k, std::vector<float> &weights,
    std::vector<int32_t> &indices)
{
    std::vector<float> activated(columns);
    std::vector<std::pair<float, int32_t>> scored(columns);
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t expert = 0; expert < columns; ++expert) {
            const float rounded = static_cast<float>(bfloat16(x[row * columns + expert]));
            activated[expert] = 1.0f / (1.0f + std::exp(-rounded));
            scored[expert] = {activated[expert] + bias[expert], static_cast<int32_t>(expert)};
        }
        std::partial_sort(scored.begin(), scored.begin() + k, scored.end(),
            [](const auto &a, const auto &b) { return a.first > b.first; });
        float sum = 0;
        for (int64_t i = 0; i < k; ++i) {
            sum += activated[scored[i].second];
        }
        for (int64_t i = 0; i < k; ++i) {
            indices[row * k + i] = scored[i].second;
            // Model routing applies its scaling after finalize, so this
            // operator's selected weights are normalized and unscaled.
            weights[row * k + i] = static_cast<float>(bfloat16(activated[scored[i].second] / sum));
        }
    }
}


int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    PK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    PK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    GraphBuilder gb;
    int64_t row = 8;
    int64_t col = 256;
    int64_t k = 8;
    int64_t coreNum = 8;
    int64_t addBias = 1;
    int64_t kGroup = 1;
    int64_t groupCount = 1;
    int64_t groupSelectMode = 1;
    int64_t renorm = 1;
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
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);
    size_t x_size = row * col;
    size_t bias_size = col;
    size_t workspace_size = row * col;

    size_t y_size = row * k;
    size_t expertIdx_size = row * k;
    size_t out_size = row * col;

    std::vector<float> hostX(x_size);
    std::vector<float> hostBias(bias_size);
    std::vector<float> hostWorkspace(workspace_size);
    std::vector<float> hostY(y_size, float(0.0f));
    std::vector<int32_t> hostExpertIdx(expertIdx_size, 0);
    std::vector<float> hostOut(out_size, float(0.0f));

    std::mt19937 random(42);
    std::uniform_real_distribution<float> distribution(0.0f, 2.0f);
    std::generate(hostX.begin(), hostX.end(), [&] { return distribution(random); });
    std::generate(hostBias.begin(), hostBias.end(), [&] { return distribution(random); });

    std::vector<float> hostY_golden(y_size, float(0.0f));
    std::vector<int32_t> hostExpertIdx_golden(expertIdx_size, 0);
    ComputeReference(hostX, hostBias, row, col, k, hostY_golden, hostExpertIdx_golden);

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

    PK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    1, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size()));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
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

    const int weightErrors = err_cnt;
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

    PK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    PK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return (weightErrors || err_cnt) ? 1 : 0;
}
