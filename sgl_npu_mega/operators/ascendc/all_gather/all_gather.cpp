#include "blade.h"
#include "pk_launch.h"

#include "register_all_gather.h"

#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "bfloat16.h"

// ── 简易 shmem init（不依赖 Qwen3 通信模块） ──
#ifndef ENABLE_PLATFORM_A3
#include "host/data_plane/shmem_host_cc.h"
#endif
#include "host/shmem_host_def.h"
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"

using bfloat16 = op::bfloat16;

static constexpr size_t BLOCK_MB_SIZE = 100 * 1024 * 1024;
#ifdef ENABLE_PLATFORM_A3
static constexpr size_t ALLGATHER_MB_SIZE = 1024 * 1024;
#endif
static void *g_shmemPtr = nullptr;

// Launch width must match the resident AIC count: the AICPU handshake waits for
// exactly blockDim*(1+vdc) workers, so an oversized width never completes.
static uint32_t QueryAicCoreNum(int deviceId) {
    int64_t coreNum = 0;
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(deviceId),
            ACL_DEV_ATTR_AICORE_CORE_NUM, &coreNum) != ACL_SUCCESS || coreNum <= 0) {
        return 24;
    }
    return static_cast<uint32_t>(coreNum);
}

static bool simple_shmem_init(uint32_t rank, uint32_t nRanks, const std::string &ipport) {
    shmem_init_attr_t attrs;
    memset(&attrs, 0, sizeof(attrs));
    attrs.my_pe = rank;
    attrs.n_pes = nRanks;
    int ip_len = std::min(ipport.size(), sizeof(attrs.ip_port) - 1);
    strncpy(attrs.ip_port, ipport.c_str(), ip_len);
    attrs.ip_port[ip_len] = '\0';
    attrs.local_mem_size = 1024UL * 1024UL * 1024UL; // 1 GB
    int attr_version = (1 << 16) + sizeof(aclshmemx_init_attr_t);
    attrs.option_attr = {attr_version, ACLSHMEM_DATA_OP_MTE, 10000, 10000, 10000};

    auto ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attrs);
    if (ret != ACLSHMEM_SUCCESS) {
        std::cerr << "  [rank" << rank << "] aclshmemx_init_attr failed: " << ret << std::endl;
        return false;
    }
    size_t localMemBlocks = attrs.local_mem_size / BLOCK_MB_SIZE;
    g_shmemPtr = aclshmem_malloc(localMemBlocks * BLOCK_MB_SIZE);
#ifndef ENABLE_PLATFORM_A3
    if (g_shmemPtr == nullptr) {
        return false;
    }
    // Collective heap init: all ranks must finish zeroing their local symmetric
    // flag/stage region before any rank launches a graph that signals peers.
    const auto zeroRet = aclrtMemset(g_shmemPtr, localMemBlocks * BLOCK_MB_SIZE, 0,
                localMemBlocks * BLOCK_MB_SIZE);
    if (zeroRet != ACL_ERROR_NONE) {
        std::cerr << "  [rank" << rank << "] shmem zero failed: " << zeroRet << std::endl;
        return false;
    }
    aclshmem_barrier_all();
#endif
    std::cout << "  [rank" << rank << "] shmem init OK, ptr=" << g_shmemPtr << std::endl;
    return true;
}

static void simple_shmem_fini() {
    shmem_finalize();
}

// ── 验证函数 ──
static constexpr float RTOL = 1e-2f;
static constexpr float ATOL = 1e-3f;

static int verify_result(const std::vector<bfloat16> &got, const std::vector<bfloat16> &expected, const char *tag) {
    size_t n = got.size();
    int err_cnt = 0;
    for (size_t i = 0; i < n; i++) {
        float a = static_cast<float>(got[i]);
        float e = static_cast<float>(expected[i]);
        float abs_err = std::abs(a - e);
        float rel_err = (e != 0) ? abs_err / std::abs(e) : abs_err;
        if (abs_err > ATOL && rel_err > RTOL) {
            if (err_cnt < 5) {
                std::cout << "  [" << tag << "][" << i << "] got=" << a << " expected=" << e
                          << " abs_err=" << abs_err << std::endl;
            }
            err_cnt++;
        }
    }
    std::cout << "  [" << tag << "] errors=" << err_cnt << "/" << n << std::endl;
    return err_cnt;
}

// ── 单进程 all_gather 测试 ──
// 由脚本启动多个进程，每个进程对应一个 rank
// 参数: all_gather_exe <deviceId> <rank> <rankSize>
int main(int argc, char* argv[]) {
    int deviceId = (argc > 1) ? std::stoi(argv[1]) : 10;
    int rank = (argc > 2) ? std::stoi(argv[2]) : 0;
    int rankSize = (argc > 3) ? std::stoi(argv[3]) : 2;

    std::cout << "\n=== all_gather shmem: rank=" << rank
              << " rankSize=" << rankSize << " deviceId=" << deviceId << " ===" << std::endl;

    aclInit(nullptr);
    aclrtSetDevice(deviceId);

    if (!simple_shmem_init(rank, rankSize, "tcp://127.0.0.1:8790")) {
        return 1;
    }

#ifndef ENABLE_PLATFORM_A3
    setenv("MK_ALL_GATHER_ONEHOT", "0", 1);
#endif
    using namespace blade;
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // ── build graph ──
    GraphBuilder gb;
    int64_t m = 4;
    int64_t n = 2048;
    size_t elem_count = static_cast<size_t>(m * n);

    // x 放普通 GM (Persistent)，kernel 内部会拷贝到 shmem workspace
    GraphTensor x = gb.tensor("x", {m, n}, DType::BF16).pool(MemoryPool::Persistent);

    // allgather_ranks tensor: [rankSize]
    GraphTensor allgather_ranks = gb.tensor("lmHead_allgather_ranks",
        {static_cast<int64_t>(rankSize)}, DType::BF16).pool(MemoryPool::Persistent);

    blade::OpAttributes attrs;
    attrs.items["rank"] = static_cast<int64_t>(rank);
    attrs.items["rank_size"] = static_cast<int64_t>(rankSize);

#ifdef ENABLE_PLATFORM_A3
    auto result = ops::all_gather(attrs, x, allgather_ranks);
#else
    // Explicit publish/consume: coarse edge between the two ops keeps every
    // local publish tile ahead of every consume tile on static/dynamic queues.
    const auto published = ops::all_gather_publish(attrs, x, allgather_ranks);
    auto result = ops::all_gather_consume(
        attrs, published[0], published[1], allgather_ranks);
#endif
    int y_id = result.id();

    OpGraph graph = gb.buildOpGraph();
#ifndef ENABLE_PLATFORM_A3
    if (graph.ops.size() != 2) {
        std::cerr << "  [rank" << rank << "] expected 2 graph ops, got "
                  << graph.ops.size() << std::endl;
        return 1;
    }
    if (graph.ops[0].type != "all_gather_publish" ||
        graph.ops[1].type != "all_gather_consume") {
        std::cerr << "  [rank" << rank << "] unexpected op types: "
                  << graph.ops[0].type << ", " << graph.ops[1].type << std::endl;
        return 1;
    }
#endif

    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    std::cout << "  [rank" << rank << "] plan has " << plan.opHandles.size() << " opHandle(s)" << std::endl;
    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        const auto& h = plan.opHandles[i];
        std::cout << "  [rank" << rank << "]   handle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }
#ifndef ENABLE_PLATFORM_A3
    if (plan.opHandles.size() != 2) {
        std::cerr << "  [rank" << rank << "] expected 2 opHandles, got "
                  << plan.opHandles.size() << std::endl;
        return 1;
    }
    const std::string publishName(plan.opHandles[0].kernelName);
    const std::string consumeName(plan.opHandles[1].kernelName);
    if (publishName.find("publish") == std::string::npos ||
        consumeName.find("consume") == std::string::npos) {
        std::cerr << "  [rank" << rank << "] expected publish/consume kernels, got "
                  << publishName << " / " << consumeName << std::endl;
        return 1;
    }
#endif

    // ── 准备数据 ──
    // rank0: all 1.0, rank1: all 3.0
    // AllGather 后: [1.0, 1.0, ..., 3.0, 3.0, ...] (rank0的数据 + rank1的数据)
    std::vector<bfloat16> hostX(elem_count);
    float val = (rank == 0) ? 1.0f : 3.0f;
    for (size_t i = 0; i < elem_count; i++) {
        hostX[i] = bfloat16(val);
    }

    // ── bufferMgr ──
    size_t localMemBlocks = 1024UL * 1024UL * 1024UL / BLOCK_MB_SIZE; // 1GB / 100MB
    BufferManager<> bufferManager(plan);
    if (g_shmemPtr) {
        bufferManager.setShmemMemory(g_shmemPtr, static_cast<int>(localMemBlocks * BLOCK_MB_SIZE));
    }
    bufferManager.allocate();
    // y is External (caller-owned network output); bind a GM buffer.
    size_t outDataBytes = elem_count * sizeof(uint16_t) * rankSize;
    void *yDevPtr = nullptr;
    aclrtMalloc(&yDevPtr, outDataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    bufferManager.updateTensorAddress(y_id, yDevPtr);
    // stage/sync stay on the symmetric heap from the schema pools.
    bufferManager.bindOpHandles();

    // ── H2D (x) ──
    bufferManager.copyToTensor("x", hostX.data());
#ifdef ENABLE_PLATFORM_A3
    // 清零 flag 区域 (99MB~100MB)
    {
        const size_t flagOffset = 99 * ALLGATHER_MB_SIZE;
        const size_t flagSize = 1 * ALLGATHER_MB_SIZE;
        PK_ASSERT(ACL_ERROR_NONE == aclrtMemsetAsync(
            static_cast<uint8_t *>(g_shmemPtr) + flagOffset, flagSize, 0, flagSize, stm));
    }
    aclrtSynchronizeStream(stm);
#else
    // flag/stage 区已在 simple_shmem_init 统一清零并跨 rank barrier；
    // BufferManager::allocate 不再按 Session 重复清共享 shmem。
#endif

    // ── launch ──
    const char* megaHome = std::getenv("MEGA_KERNEL_HOME");
    std::string cbPath = megaHome ? (std::string(megaHome) + "/libdefault_callback.so") : "./callbacks/libdefault_callback.so";
    const uint32_t blockDim = QueryAicCoreNum(deviceId);
    std::cout << "  [rank" << rank << "] launch blockDim=" << blockDim << std::endl;
#ifdef ENABLE_PLATFORM_A3
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    blockDim, 1, stm, cbPath.c_str(),
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    std::cout << "  [rank" << rank << "] aclrtLaunchMega returned " << mega_ret << std::endl;
    if (mega_ret != 0) return 1;

    aclrtSynchronizeStream(stm);
#else
    uint32_t stressIters = 1;
    if (const char *env = std::getenv("ALLGATHER_STRESS_ITERS")) {
        stressIters = static_cast<uint32_t>(std::stoul(env));
    }
    // Deliberately no host barrier or sync-flag clear between iterations.  The
    // ready/done/epoch protocol must keep the shared stage reusable by itself.
    // publish→consume ordering comes from the op edge.
    for (uint32_t iter = 0; iter < stressIters; ++iter) {
        int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                        blockDim, 1, stm, cbPath.c_str(),
                        plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
        std::cout << "  [rank" << rank << "] aclrtLaunchMega returned " << mega_ret
                  << " iter=" << iter << std::endl;
        if (mega_ret != 0) return 1;
        aclrtSynchronizeStream(stm);
    }
#endif

    // ── 读取结果 ──
    size_t outElemCount = elem_count * rankSize;
    std::vector<bfloat16> hostY(outElemCount);
    bufferManager.copyFromTensor(hostY.data(), y_id);

    std::cout << "  [rank" << rank << "] First 10 output:" << std::endl;
    for (int i = 0; i < 10; i++) {
        std::cout << "    [" << i << "] = " << static_cast<float>(hostY[i]) << std::endl;
    }

    // ── 验证: all gather → [m, n*rankSize] token-major (concat along dim 1) ──
    // rank0: all 1.0, rank1: all 3.0
    // output[t][r*n + j] = rank r's value (matches all_gather_consume_stage)
    std::vector<bfloat16> expected(outElemCount);
    for (int64_t t = 0; t < m; ++t) {
        for (int r = 0; r < rankSize; r++) {
            float rVal = (r == 0) ? 1.0f : 3.0f;
            for (int64_t j = 0; j < n; ++j) {
                expected[t * n * rankSize + r * n + j] = bfloat16(rVal);
            }
        }
    }
    int err = verify_result(hostY, expected, "shmem_allgather");
    std::cout << "  [rank" << rank << "] " << (err == 0 ? "PASSED" : "FAILED") << std::endl;

    // ── 清理 ──
    aclrtFree(yDevPtr);
    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    simple_shmem_fini();
    aclFinalize();

    return (err != 0) ? 1 : 0;
}
