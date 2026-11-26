#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

namespace mk::operators {

using namespace blade;
struct MoeSortExpertIdxAndTokenCountOpArgs;
}

#include "register_moe_sort_expertidx_and_token_count.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include "bfloat16.h"
using bfloat16 = op::bfloat16;
#include "fp8.h"
using namespace std;
using fp8_e4m3fn_t = fp8_e4m3;
using fp8_e8m0_t = fp8_e8m0;

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t numTokens = 8;
    if (const char* envTokens = std::getenv("MK_MOE_SORT_TOKENS")) {
        numTokens = std::stoll(envTokens);  // e.g. 64 exercises the MoeSortHistogram path
    }
    int64_t numExperts = 256;
    int64_t k = 8;
    if (const char* envTopk = std::getenv("MK_MOE_SORT_TOPK")) {
        k = std::stoll(envTopk);  // any k >= 1 (non-powers of two included)
    }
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
    attrs.items["num_experts"] = numExperts;

    auto op_result = gb.addOpWithShapeInfer("moe_sort_expertidx_and_token_count", "moe_sort_expertidx_and_token_count",
        {expertx.id()}, attrs);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    int64_t expertIdxSize = numTokens * k;
    int64_t expandedRowIdxSize = numTokens * k;
    int64_t expertTokensCountOrCumsumSize = numExperts;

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

    // expandedRowIdx holds the K-major inverse of the routing permutation:
    // expandedRowIdx[(f%k)*n + f/k] = dst(f) (see MoeSortOneCore::CopyOut).
    // The previous golden stored the raw dst->src map (order[d]), which never
    // matches this output for k > 1.
    std::vector<int32_t> hostExpandedRowIdxGolden(expandedRowIdxSize);
    std::vector<int64_t> flatToDst(expertIdxSize);
    for (int64_t d = 0; d < expertIdxSize; ++d) {
        flatToDst[order[d]] = d;
    }
    for (int64_t f = 0; f < expertIdxSize; ++f) {
        int64_t kMajor = (f % k) * numTokens + f / k;
        hostExpandedRowIdxGolden[kMajor] = static_cast<int32_t>(flatToDst[f]);
    }

    // Kernel Process() emits the cumulative group list (prefix sum of per-expert
    // counts), not the raw counts. Build counts first, then fold to cumsum.
    std::vector<int64_t> hostCounts(expertTokensCountOrCumsumSize, 0);
    for (int64_t i = 0; i < expertIdxSize; ++i) {
        if (hostExpertIdx[i] >= 0 && hostExpertIdx[i] < numExperts) {
            hostCounts[hostExpertIdx[i]]++;
        }
    }
    std::vector<int64_t> hostExpertTokensCountOrCumsumGolden(expertTokensCountOrCumsumSize, 0);
    int64_t cumulative = 0;
    for (int64_t e = 0; e < expertTokensCountOrCumsumSize; ++e) {
        cumulative += hostCounts[e];
        hostExpertTokensCountOrCumsumGolden[e] = cumulative;
    }

    // Workspace contract (consumed by moe_init_routing_v3): segment 0 = sorted
    // expert ids, segment 1 = dst->src map, tail word = expertTotalCount at
    // Align(nk,4)*2 + Align(numExperts,4) (see MoeSortOneCore / MoeExpertTokensCount).
    const int64_t alignedNk = (expertIdxSize * static_cast<int64_t>(sizeof(int32_t)) + 31) / 32 * 32 /
                              static_cast<int64_t>(sizeof(int32_t));
    const int64_t alignedExperts = (numExperts * static_cast<int64_t>(sizeof(int32_t)) + 31) / 32 * 32 /
                                   static_cast<int64_t>(sizeof(int32_t));
    const int64_t totalCountOffset = alignedNk * 2 + alignedExperts;
    // Schema workspace: alignedRows*2 + alignedExperts + 1 (register side).
    const int64_t alignedRows = ((expertIdxSize + 7) / 8) * 8;
    const int64_t workspaceElements = alignedRows * 2 + alignedExperts + 1;
    std::vector<int32_t> hostWorkspaceGolden(workspaceElements, 0);
    for (int64_t d = 0; d < expertIdxSize; ++d) {
        hostWorkspaceGolden[d] = hostExpertIdx[order[d]];
        hostWorkspaceGolden[alignedNk + d] = static_cast<int32_t>(order[d]);
    }
    hostWorkspaceGolden[totalCountOffset] = static_cast<int32_t>(expertIdxSize);

    std::vector<int32_t> hostActiveExpertsGolden(numExperts + 1, 0);
    int32_t activeCountGolden = 0;
    for (int64_t e = 0; e < numExperts; ++e) {
        if (hostCounts[e] > 0) {
            hostActiveExpertsGolden[1 + activeCountGolden++] = static_cast<int32_t>(e);
        }
    }
    hostActiveExpertsGolden[0] = activeCountGolden;

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("expertIdx", hostExpertIdx.data());
    bufferManager.bindOpHandles();

    // ── optional micro-benchmark ────────────────────────────────────────
    // MK_MOE_SORT_BENCH=<iters> replays the single-operator launch <iters>
    // times on the same stream and reports wall time per launch. This isolates
    // the operator from network-level noise, which matters because the vector
    // walk's contribution is only a few percent of a full forward: at BS8
    // (nk=512) and BS16 (nk=1024) the walk itself is nearly the same cost, so
    // a network run cannot resolve it. Use
    //   MK_MOE_SORT_TOKENS=64  -> nk=512  (BS8/MTP8 geometry)
    //   MK_MOE_SORT_TOKENS=128 -> nk=1024 (BS16/MTP8 geometry)
    // and compare MK_MOE_SORT_VEC_CUMSUM=0 vs 1 at each geometry.
    int64_t benchIters = 0;
    if (const char* envBench = std::getenv("MK_MOE_SORT_BENCH")) {
        benchIters = std::stoll(envBench);
    }
    if (benchIters > 0) {
        // Warm up once (pulls the kernel/plan into cache, first-launch costs).
        aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
                        compileOpts.mega_kernel_home + "/libprint_callback.so",
                        plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
        aclrtSynchronizeStream(stm);
        const auto t0 = std::chrono::steady_clock::now();
        for (int64_t i = 0; i < benchIters; ++i) {
            aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
                            compileOpts.mega_kernel_home + "/libprint_callback.so",
                            plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
        }
        aclrtSynchronizeStream(stm);
        const auto t1 = std::chrono::steady_clock::now();
        const double totalUs =
            std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(t1 - t0).count();
        std::cout << "=== bench: n=" << numTokens << " k=" << k << " nk=" << (numTokens * k)
                  << " experts=" << numExperts << " iters=" << benchIters
                  << " total=" << totalUs << " us"
                  << " per_launch=" << (totalUs / static_cast<double>(benchIters)) << " us"
                  << " vec_env="
                  << (std::getenv("MK_MOE_SORT_VEC_CUMSUM") ? std::getenv("MK_MOE_SORT_VEC_CUMSUM")
                                                            : "(unset=vec)")
                  << std::endl;
    }

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());

    aclrtSynchronizeStream(stm);
    std::cout << "=== aclrtSynchronizeStream done ===" << std::endl;

    bufferManager.copyFromTensor(hostExpandedRowIdx.data(), op_result.output(1));
    bufferManager.copyFromTensor(hostExpertTokensCountOrCumsum.data(), op_result.output(2));

    std::cout << "=== MoeSortExpertIdxAndTokenCount Test Results ===" << std::endl;
    std::cout << "Shape: numTokens=" << numTokens << ", numExperts=" << numExperts
              << ", k=" << k << ", hiddenSize=" << hiddenSize << std::endl;

    int64_t err_cnt = 0;
    int64_t golden_err = 0;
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
    golden_err += err_cnt;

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
    golden_err += err_cnt;

    // ── workspace segments + activeExperts (full routing contract) ─────
    // Only the written ranges are checked: the count-temp area past segment 1
    // and the activeExperts tail past A are intentionally left untouched.
    std::vector<int32_t> hostWorkspace(workspaceElements, 0);
    bufferManager.copyFromTensor(hostWorkspace.data(), op_result.output(0));
    err_cnt = 0;
    for (int64_t i = 0; i < 2 * alignedNk; ++i) {
        if (hostWorkspace[i] != hostWorkspaceGolden[i]) {
            if (err_cnt < 16) {
                std::cout << "ws err: " << i << ", " << hostWorkspace[i] << ", " << hostWorkspaceGolden[i]
                          << std::endl;
            }
            err_cnt++;
        }
    }
    if (hostWorkspace[totalCountOffset] != hostWorkspaceGolden[totalCountOffset]) {
        std::cout << "ws err: totalCount " << hostWorkspace[totalCountOffset] << ", "
                  << hostWorkspaceGolden[totalCountOffset] << std::endl;
        err_cnt++;
    }
    if (!err_cnt) {
        std::cout << "hostWorkspace Successed" << std::endl;
    } else {
        std::cout << "Total hostWorkspace error count is " << err_cnt << std::endl;
    }
    golden_err += err_cnt;

    std::vector<int32_t> hostActiveExperts(numExperts + 1, 0);
    bufferManager.copyFromTensor(hostActiveExperts.data(), op_result.output(3));
    err_cnt = 0;
    for (int32_t i = 0; i <= activeCountGolden; ++i) {
        if (hostActiveExperts[i] != hostActiveExpertsGolden[i]) {
            if (err_cnt < 16) {
                std::cout << "active err: " << i << ", " << hostActiveExperts[i] << ", "
                          << hostActiveExpertsGolden[i] << std::endl;
            }
            err_cnt++;
        }
    }
    if (!err_cnt) {
        std::cout << "hostActiveExperts Successed" << std::endl;
    } else {
        std::cout << "Total hostActiveExperts error count is " << err_cnt << std::endl;
    }
    golden_err += err_cnt;

    // ── two-replay consistency ──────────────────────────────────────────
    // expertCountOutLocal lives in UB and is accumulated via GetValue()+1.
    // Without a clear before accumulate, the second replay starts from the
    // first replay's residual counts and produces a different group list.
    std::vector<int32_t> hostExpandedRowIdxReplay(expandedRowIdxSize);
    std::vector<int64_t> hostExpertTokensCountOrCumsumReplay(expertTokensCountOrCumsumSize, 0);
    std::vector<int32_t> hostWorkspaceReplay(workspaceElements, 0);
    std::vector<int32_t> hostActiveExpertsReplay(numExperts + 1, 0);
    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    aclrtSynchronizeStream(stm);
    bufferManager.copyFromTensor(hostExpandedRowIdxReplay.data(), op_result.output(1));
    bufferManager.copyFromTensor(hostExpertTokensCountOrCumsumReplay.data(), op_result.output(2));
    bufferManager.copyFromTensor(hostWorkspaceReplay.data(), op_result.output(0));
    bufferManager.copyFromTensor(hostActiveExpertsReplay.data(), op_result.output(3));

    int64_t replay_err = 0;
    for (uint32_t i = 0; i < hostExpandedRowIdx.size(); ++i) {
        if (hostExpandedRowIdx[i] != hostExpandedRowIdxReplay[i]) {
            if (replay_err < 16) {
                std::cout << "replay err rowIdx: " << i << ", first="
                          << hostExpandedRowIdx[i] << ", second="
                          << hostExpandedRowIdxReplay[i] << std::endl;
            }
            replay_err++;
        }
    }
    for (uint32_t i = 0; i < hostExpertTokensCountOrCumsum.size(); ++i) {
        if (hostExpertTokensCountOrCumsum[i] != hostExpertTokensCountOrCumsumReplay[i]) {
            if (replay_err < 16) {
                std::cout << "replay err cumsum: " << i << ", first="
                          << hostExpertTokensCountOrCumsum[i] << ", second="
                          << hostExpertTokensCountOrCumsumReplay[i] << std::endl;
            }
            replay_err++;
        }
    }
    for (int64_t i = 0; i < 2 * alignedNk; ++i) {
        if (hostWorkspace[i] != hostWorkspaceReplay[i]) {
            if (replay_err < 16) {
                std::cout << "replay err workspace: " << i << ", first=" << hostWorkspace[i]
                          << ", second=" << hostWorkspaceReplay[i] << std::endl;
            }
            replay_err++;
        }
    }
    if (hostWorkspace[totalCountOffset] != hostWorkspaceReplay[totalCountOffset]) {
        std::cout << "replay err workspace totalCount" << std::endl;
        replay_err++;
    }
    for (int32_t i = 0; i <= activeCountGolden; ++i) {
        if (hostActiveExperts[i] != hostActiveExpertsReplay[i]) {
            if (replay_err < 16) {
                std::cout << "replay err active: " << i << ", first=" << hostActiveExperts[i]
                          << ", second=" << hostActiveExpertsReplay[i] << std::endl;
            }
            replay_err++;
        }
    }
    if (!replay_err) {
        std::cout << "two-replay consistency Successed" << std::endl;
    } else {
        std::cout << "Total replay error count is " << replay_err << std::endl;
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return (golden_err || replay_err) ? 1 : 0;
}
