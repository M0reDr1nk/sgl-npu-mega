#include "blade.h"
#include "megakernel.h"
#include "logger.h"

namespace mk::operators {
struct MoeSortExpertIdxAndTokenCountOpArgs;
}

#include "register_moe_sort_expertidx_and_token_count.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <cstdio>
#include "bfloat16.h"
using bfloat16 = op::bfloat16;
#include "fp8.h"
using namespace std;
using fp8_e4m3fn_t = fp8_e4m3;
using fp8_e8m0_t = fp8_e8m0;

int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t numTokens = 8;
    int64_t numExperts = 256;
    int64_t k = 8;
    int64_t hiddenSize = 6144;
    int64_t activeRows = numTokens;
    int64_t expandedLen = numTokens * k;

    // 注意: schema 只声明 1 个输入 expertIdx。此前测试误把一个从不写入的 x
    // (bf16) 当作输入传入，导致 op 的 ios 变成长度 5 的
    // [x, expertIdx, out0, out1, out2]，而 kernel 按固定下标读
    // [0]=expertIdx、[1..3]=outputs，于是 ios[0] 读到 x 的垃圾内存，结果全错。
    // 这里只传入真正的输入 expertIdx。
    GraphTensor expertx = gb.tensor("expertIdx", {numTokens, k}, DType::I32).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["active_rows"] = std::vector<int64_t>{activeRows};

    auto op_result = gb.addOpWithShapeInfer("moe_sort_expertidx_and_token_count", "moe_sort_expertidx_and_token_count",
        {expertx.id()}, attrs);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    int64_t expertIdxSize = numTokens * k;
    int64_t expandedRowIdxSize = numTokens * k;
    int64_t expertTokensCountOrCumsumSize = 256;

    std::vector<int32_t> hostExpertIdx(expertIdxSize);
    std::vector<int32_t> hostExpandedRowIdx(expandedRowIdxSize);
    std::vector<int64_t> hostExpertTokensCountOrCumsum(expertTokensCountOrCumsumSize, 0);
    // 生成输入数据：每个 token 随机分配一个 expert id (0 ~ numExperts-1)
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> dist(0, static_cast<int32_t>(numExperts) - 1);
    for (int64_t i = 0; i < expertIdxSize; ++i) {
        hostExpertIdx[i] = dist(rng);
    }

    // 构造 golden：按 (expert id, 原始索引) 稳定升序排序 (stable_sort 保证同 expert 内按原始 token 索引升序)
    std::vector<int64_t> order(expertIdxSize);
    for (int64_t i = 0; i < expertIdxSize; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (hostExpertIdx[a] != hostExpertIdx[b]) return hostExpertIdx[a] < hostExpertIdx[b];
        return a < b;
    });

    std::vector<int32_t> hostExpandedRowIdxGolden(expandedRowIdxSize);
    for (int64_t d = 0; d < expertIdxSize; ++d) {
        hostExpandedRowIdxGolden[d] = static_cast<int32_t>(order[d]);
    }

    std::vector<int64_t> hostExpertTokensCountOrCumsumGolden(expertTokensCountOrCumsumSize, 0);
    for (int64_t i = 0; i < expertIdxSize; ++i) {
        if (hostExpertIdx[i] >= 0 && hostExpertIdx[i] < numExperts) {
            hostExpertTokensCountOrCumsumGolden[hostExpertIdx[i]]++;
        }
    }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("expertIdx", hostExpertIdx.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);

    aclrtSynchronizeStream(stm);
    std::cout << "=== aclrtSynchronizeStream done ===" << std::endl;

    int expanded_row_idx_id = op_result.output(1);
    int expert_tokens_count_or_cumsum_id = op_result.output(2);



    bufferManager.copyFromTensor(hostExpandedRowIdx.data(), op_result.output(1));
    bufferManager.copyFromTensor(hostExpertTokensCountOrCumsum.data(), op_result.output(2));

    std::cout << "=== MoeSortExpertIdxAndTokenCount Test Results ===" << std::endl;
    std::cout << "Shape: numTokens=" << numTokens << ", numExperts=" << numExperts
              << ", k=" << k << ", hiddenSize=" << hiddenSize << std::endl;



    int64_t err_cnt = 0;
    for(uint32_t i = 0; i < hostExpandedRowIdx.size(); ++i){
        if(hostExpandedRowIdx[i] != hostExpandedRowIdxGolden[i]) {
            if(err_cnt<64) {
            std::cout << "err: " << i << ", " << (float)hostExpandedRowIdx[i] << ", " << (float)hostExpandedRowIdxGolden[i] << std::endl;
            }
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "hostExpandedRowIdx Successed" << std::endl;
    }
    else{
        std::cout << "Total hostExpandedRowIdx error count is " << err_cnt << std::endl;
    }

    err_cnt = 0;
    for(uint32_t i = 0; i < hostExpertTokensCountOrCumsum.size(); ++i){
        if(hostExpertTokensCountOrCumsum[i] != hostExpertTokensCountOrCumsumGolden[i]) {
            if(err_cnt<256) {
            std::cout << "err: " << i << ", " << (float)hostExpertTokensCountOrCumsum[i] << ", " << (float)hostExpertTokensCountOrCumsumGolden[i] << std::endl;
            }
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "hostExpertTokensCountOrCumsum Successed" << std::endl;
    }
    else{
        std::cout << "Total hostExpertTokensCountOrCumsum error count is " << err_cnt << std::endl;
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return err_cnt ? 1 : 0;
}
