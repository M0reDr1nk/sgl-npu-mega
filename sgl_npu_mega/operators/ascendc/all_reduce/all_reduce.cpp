#ifdef ENABLE_PLATFORM_A3
#include "blade.h"
#include "pk_launch.h"

#include "register_all_reduce.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>

#include "bfloat16.h"

// ── 简易 shmem init（不依赖 Qwen3 通信模块） ──
#include "host/shmem_host_def.h"
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"

using bfloat16 = op::bfloat16;

static constexpr size_t BLOCK_MB_SIZE = 100 * 1024 * 1024;
static constexpr size_t ALLREDUCE_MB_SIZE = 1024 * 1024;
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

// ── 单进程 all_reduce 测试 ──
// 由脚本启动多个进程，每个进程对应一个 rank
// 参数: all_reduce_exe <deviceId> <rank> <rankSize>
int main(int argc, char* argv[]) {
    int deviceId = (argc > 1) ? std::stoi(argv[1]) : 10;
    int rank = (argc > 2) ? std::stoi(argv[2]) : 0;
    int rankSize = (argc > 3) ? std::stoi(argv[3]) : 2;

    std::cout << "\n=== all_reduce shmem: rank=" << rank
              << " rankSize=" << rankSize << " deviceId=" << deviceId << " ===" << std::endl;

    aclInit(nullptr);
    aclrtSetDevice(deviceId);

    if (!simple_shmem_init(rank, rankSize, "tcp://127.0.0.1:8789")) {
        return 1;
    }

    using namespace blade;
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // ── build graph ──
    GraphBuilder gb;
    int64_t m = 12;
    int64_t n = 2048;
    size_t elem_count = static_cast<size_t>(m * n);
    if (elem_count % rankSize != 0) {
        std::cout << "  [WARN] " << elem_count << " % " << rankSize << " != 0, result may be incorrect" << std::endl;
    }

    // x 放普通 GM (Persistent)，kernel 内部会拷贝到 shmem workspace
    GraphTensor x = gb.tensor("x", {m, n}, DType::BF16).pool(MemoryPool::Persistent);

    blade::OpAttributes attrs;
    attrs.items["rank"] = static_cast<int64_t>(rank);
    attrs.items["rank_size"] = static_cast<int64_t>(rankSize);

    auto result = ops::all_reduce(attrs, x);
    int y_id = result.id();

    OpGraph graph = gb.buildOpGraph();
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

    // ── 准备数据 ──
    // rank0: all 1.0, 其余 rank: all 3.0
    // AllReduce 后: sum = 1.0 + 3.0*(rankSize-1)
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
    // y (Recyclable) 和 shmem_buf (ShmemRecyclable) 由框架自动分配
    bufferManager.bindOpHandles();

    // ── H2D (x) + 清零 flag 区域 ──
    // x 现在是 Persistent，由框架分配在普通 GM，用 copyToTensor 写入
    bufferManager.copyToTensor("x", hostX.data());
    // 清零 flag 区域 (workspace 基址 = g_shmemPtr, flag 在 +99MB)
    {
        const size_t flagOffset = 99 * ALLREDUCE_MB_SIZE;
        const size_t flagSize = 1 * ALLREDUCE_MB_SIZE;
        MK_ASSERT(ACL_ERROR_NONE == aclrtMemsetAsync(
            static_cast<uint8_t *>(g_shmemPtr) + flagOffset, flagSize, 0, flagSize, stm));
    }
    aclrtSynchronizeStream(stm);

    // ── launch ──
    const char* megaHome = std::getenv("MEGA_KERNEL_HOME");
    std::string cbPath = megaHome ? (std::string(megaHome) + "/libdefault_callback.so") : "./callbacks/libdefault_callback.so";
    const uint32_t blockDim = QueryAicCoreNum(deviceId);
    std::cout << "  [rank" << rank << "] launch blockDim=" << blockDim << std::endl;
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    blockDim, 1, stm, cbPath.c_str(),
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    std::cout << "  [rank" << rank << "] aclrtLaunchMega returned " << mega_ret << std::endl;
    if (mega_ret != 0) return 1;

    aclrtSynchronizeStream(stm);

    // ── 读取结果 ──
    std::vector<bfloat16> hostY(elem_count);
    bufferManager.copyFromTensor(hostY.data(), y_id);

    std::cout << "  [rank" << rank << "] First 10 output:" << std::endl;
    for (int i = 0; i < 10; i++) {
        std::cout << "    [" << i << "] = " << static_cast<float>(hostY[i]) << std::endl;
    }

    // ── 验证: all reduce → sum = 1.0 + 3.0*(rankSize-1) ──
    // rank0=1.0, 其余 rank=3.0, sum 随 rankSize 变化 (2卡=4, 4卡=10)
    float expected_sum = 1.0f + 3.0f * (rankSize - 1);
    std::vector<bfloat16> expected(elem_count);
    for (size_t i = 0; i < elem_count; i++) {
        expected[i] = bfloat16(1.0f + 3.0f * (rankSize - 1));
    }
    int err = verify_result(hostY, expected, "shmem_allreduce");
    std::cout << "  [rank" << rank << "] " << (err == 0 ? "PASSED" : "FAILED") << std::endl;

    // ── 清理 ──
    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    simple_shmem_fini();
    aclFinalize();

    return (err != 0) ? 1 : 0;
}
#else

#include "blade.h"
#include "pk_launch.h"
#include "register_all_reduce.h"

#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "bfloat16.h"
#include "host/data_plane/shmem_host_cc.h"
#include "host/shmem_host_def.h"
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"

using bfloat16 = op::bfloat16;

static constexpr size_t BLOCK_SIZE = 100 * 1024 * 1024;
static constexpr uint32_t DEFAULT_MEASURE_ITERS = 20;
static constexpr uint32_t DEFAULT_WARMUP_ITERS = 5;
static constexpr uint32_t MAX_RANK_SIZE = 8;
static void *g_shmemPtr = nullptr;

static bool InitShmem(uint32_t rank, uint32_t rankSize)
{
    shmem_init_attr_t attrs;
    memset(&attrs, 0, sizeof(attrs));
    attrs.my_pe = rank;
    attrs.n_pes = rankSize;
    strncpy(attrs.ip_port, "tcp://127.0.0.1:8789", sizeof(attrs.ip_port) - 1);
    attrs.local_mem_size = 1024UL * 1024UL * 1024UL;
    int attrVersion = (1 << 16) + sizeof(aclshmemx_init_attr_t);
    attrs.option_attr = {attrVersion, ACLSHMEM_DATA_OP_MTE, 10000, 10000, 10000};

    if (aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attrs) != ACLSHMEM_SUCCESS) {
        return false;
    }

    size_t blockCount = attrs.local_mem_size / BLOCK_SIZE;
    g_shmemPtr = aclshmem_malloc(blockCount * BLOCK_SIZE);
    if (g_shmemPtr == nullptr) {
        return false;
    }
    const auto zeroRet = aclrtMemset(g_shmemPtr, blockCount * BLOCK_SIZE, 0,
                                     blockCount * BLOCK_SIZE);
    if (zeroRet != ACL_ERROR_NONE) {
        std::cerr << "rank " << rank << ": shmem zero failed, ret=" << zeroRet << std::endl;
        return false;
    }
    aclshmem_barrier_all();
    return true;
}

static float InputValue(uint32_t rank, uint32_t token)
{
    return static_cast<float>(rank + token + 1);
}

// kernel 使用 rank 0 初始化 sumBuffer，再按源 rank 升序逐次执行 BF16 Add。
// 此处同步模拟每次 Add 后的 BF16 舍入；当数值超过 BF16 的精确表示范围后，
// 不能再使用一次性 FP32 求和作为 golden。
static float ExpectedBf16Reduction(
    uint32_t token,
    uint32_t rankSize)
{
    bfloat16 sum(InputValue(0, token));
    for (uint32_t sourceRank = 1; sourceRank < rankSize; ++sourceRank) {
        bfloat16 sourceValue(InputValue(sourceRank, token));
        sum = bfloat16(static_cast<float>(sum) + static_cast<float>(sourceValue));
    }
    return static_cast<float>(sum);
}

static int Verify(
    const std::vector<bfloat16> &output,
    uint32_t tokenCount,
    uint32_t rowSize,
    uint32_t rank,
    uint32_t rankSize)
{
    int errors = 0;
    float maxAbsError = 0.0f;
    constexpr uint32_t kPrintTokenCount = 8;

    std::cout << "[all_reduce][rank=" << rank
              << "] verification samples:" << std::endl;
    for (uint32_t token = 0; token < tokenCount; ++token) {
        const float expected = ExpectedBf16Reduction(token, rankSize);
        size_t firstIndex = static_cast<size_t>(token) * rowSize;
        if (token < kPrintTokenCount && rowSize != 0) {
            size_t lastIndex = firstIndex + rowSize - 1;
            std::cout << "  token=" << token
                      << " first=" << static_cast<float>(output[firstIndex])
                      << " last=" << static_cast<float>(output[lastIndex])
                      << " expected_bf16=" << expected
                      << std::endl;
        }

        for (uint32_t col = 0; col < rowSize; ++col) {
            size_t index = firstIndex + col;
            float actual = static_cast<float>(output[index]);
            float absError = std::abs(actual - expected);
            maxAbsError = std::max(maxAbsError, absError);
            if (absError > 1e-2f) {
                if (errors < 5) {
                    std::cerr << "[all_reduce][rank=" << rank
                              << "] mismatch index=" << index
                              << " token=" << token
                              << " col=" << col
                              << " actual=" << actual
                              << " expected_bf16=" << expected
                              << std::endl;
                }
                ++errors;
            }
        }
    }
    if (errors != 0) {
        std::cerr << "[all_reduce][rank=" << rank
                  << "] verification failed: errors=" << errors
                  << "/" << output.size() << std::endl;
    }
    std::cout << "[all_reduce][rank=" << rank
              << "] verification summary: mismatches=" << errors
              << "/" << output.size()
              << " max_abs_error=" << maxAbsError
              << std::endl;
    return errors;
}

int main(int argc, char *argv[])
{
    uint32_t deviceId = (argc > 1) ? static_cast<uint32_t>(std::stoi(argv[1])) : 0;
    uint32_t rank = (argc > 2) ? static_cast<uint32_t>(std::stoi(argv[2])) : 0;
    uint32_t rankSize = (argc > 3) ? static_cast<uint32_t>(std::stoi(argv[3])) : 2;
    uint32_t dim0 = (argc > 4) ? static_cast<uint32_t>(std::stoul(argv[4])) : 8;
    uint32_t dim1 = (argc > 5) ? static_cast<uint32_t>(std::stoul(argv[5])) : 6144;
    uint32_t measureIters =
        (argc > 6) ? static_cast<uint32_t>(std::stoul(argv[6])) : DEFAULT_MEASURE_ITERS;
    uint32_t warmupIters =
        (argc > 7) ? static_cast<uint32_t>(std::stoul(argv[7])) : DEFAULT_WARMUP_ITERS;
    uint64_t totalElementCount = static_cast<uint64_t>(dim0) * dim1;
    if (rankSize == 0 || rankSize > MAX_RANK_SIZE || dim0 == 0 || dim1 == 0 ||
        totalElementCount > std::numeric_limits<uint32_t>::max() || measureIters == 0 ||
        warmupIters > std::numeric_limits<uint32_t>::max() - measureIters) {
        std::cerr << "invalid rankSize/dim0/dim1/measureIters/warmupIters" << std::endl;
        return 1;
    }
    const uint32_t totalIters = warmupIters + measureIters;
    size_t elemCount = static_cast<size_t>(totalElementCount);

    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    if (!InitShmem(rank, rankSize)) {
        std::cerr << "rank " << rank << ": shmem init failed" << std::endl;
        return 1;
    }

    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    setenv("MK_ALLREDUCE_ONEHOT", "0", 1);
    blade::GraphBuilder graphBuilder;
    auto x = graphBuilder.tensor("x", {dim0, dim1}, blade::DType::BF16)
                 .pool(blade::MemoryPool::Persistent);

    blade::OpAttributes attrs;
    attrs.items["rank"] = static_cast<int64_t>(rank);
    attrs.items["rank_size"] = static_cast<int64_t>(rankSize);
    // Explicit publish/consume so the planner inserts a coarse edge between
    // the two ops.  The convenience wrapper ops::all_reduce does the same.
    const auto published = blade::ops::all_reduce_publish(attrs, x);
    auto result = blade::ops::all_reduce_consume(attrs, published[0], published[1]);

    auto graph = graphBuilder.buildOpGraph();
    if (graph.ops.size() != 2) {
        std::cerr << "rank " << rank << ": expected 2 graph ops (publish+consume), got "
                  << graph.ops.size() << std::endl;
        return 1;
    }
    if (graph.ops[0].type != "all_reduce_publish" ||
        graph.ops[1].type != "all_reduce_consume") {
        std::cerr << "rank " << rank << ": unexpected op types: "
                  << graph.ops[0].type << ", " << graph.ops[1].type << std::endl;
        return 1;
    }

    blade::LaunchPlanner compiler;
    blade::CompileOptions options;
    const char *megaKernelHome = std::getenv("MEGA_KERNEL_HOME");
    options.mega_kernel_home = megaKernelHome ? megaKernelHome : "";
    auto plan = compiler.buildLaunchPlan(graph, options);

    std::cout << "[all_reduce][rank=" << rank << "] plan has "
              << plan.opHandles.size() << " opHandle(s)" << std::endl;
    for (size_t i = 0; i < plan.opHandles.size(); ++i) {
        const auto &h = plan.opHandles[i];
        std::cout << "  handle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }
    if (plan.opHandles.size() != 2) {
        std::cerr << "rank " << rank << ": expected 2 opHandles, got "
                  << plan.opHandles.size() << std::endl;
        return 1;
    }
    const std::string publishName(plan.opHandles[0].kernelName);
    const std::string consumeName(plan.opHandles[1].kernelName);
    if (publishName.find("publish") == std::string::npos ||
        consumeName.find("consume") == std::string::npos) {
        std::cerr << "rank " << rank << ": expected publish/consume kernels, got "
                  << publishName << " / " << consumeName << std::endl;
        return 1;
    }

    blade::BufferManager<> bufferManager(plan);
    bufferManager.setShmemMemory(g_shmemPtr, 10 * BLOCK_SIZE);
    bufferManager.allocate();
    bufferManager.bindOpHandles();

    std::vector<bfloat16> hostX(elemCount);
    std::vector<bfloat16> output(elemCount);

    for (uint32_t token = 0; token < dim0; ++token) {
        const float value = InputValue(rank, token);
        for (uint32_t col = 0; col < dim1; ++col) {
            hostX[static_cast<size_t>(token) * dim1 + col] = bfloat16(value);
        }
    }
    bufferManager.copyToTensor("x", hostX.data());

    // One launch performs exactly one AllReduce.  Deliberately do not clear
    // sync flags or call aclshmem_barrier_all between iterations: the kernel's
    // ready/done/epoch protocol must survive repeated invocations on its own.

    const char *megaHome = std::getenv("MEGA_KERNEL_HOME");
    std::string callbackPath = megaHome
        ? std::string(megaHome) + "/libdefault_callback.so"
        : "./callbacks/libdefault_callback.so";

    std::vector<double> iterUs;
    iterUs.reserve(measureIters);

    // Launch width must match the resident AIC count: the AICPU handshake waits
    // for exactly blockDim*(1+vdc) workers, so a hardcoded width can hang.
    int64_t aicCoreNum = 0;
    if (aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_AICORE_CORE_NUM, &aicCoreNum) != ACL_SUCCESS ||
        aicCoreNum <= 0) {
        aicCoreNum = 24;
    }
    const uint32_t blockDim = static_cast<uint32_t>(aicCoreNum);
    std::cout << "[all_reduce][rank=" << rank << "] launch blockDim=" << blockDim << std::endl;

    for (uint32_t iter = 0; iter < totalIters; ++iter) {
        const auto start = std::chrono::steady_clock::now();
        int ret = aclrtLaunchMega(
            plan.opHandles.data(),
            plan.opHandles.size(),
            blockDim,
            1,
            stream,
            callbackPath.c_str(),
            plan.serializedCbCtx.data(),
            plan.serializedCbCtx.size());
        if (ret != 0) {
            std::cerr << "rank " << rank << ": launch failed, ret=" << ret << std::endl;
            return 1;
        }
        aclError syncRet = aclrtSynchronizeStream(stream);
        const auto end = std::chrono::steady_clock::now();
        if (syncRet != ACL_ERROR_NONE) {
            std::cerr << "rank " << rank << ": stream sync failed, ret=" << syncRet << std::endl;
            return 1;
        }

        if (iter >= warmupIters) {
            iterUs.push_back(
                std::chrono::duration<double, std::micro>(end - start).count());
        }
    }

    bufferManager.copyFromTensor(output.data(), result.id());
    const int errors = Verify(output, dim0, dim1, rank, rankSize);
    if (errors != 0) {
        std::cerr << "rank " << rank << ": FAILED, errors=" << errors << std::endl;
        return 1;
    }

    const auto [minIt, maxIt] = std::minmax_element(iterUs.begin(), iterUs.end());
    double sum = 0.0;
    for (double v : iterUs) {
        sum += v;
    }
    const double avgUs = sum / static_cast<double>(iterUs.size());

    std::cout << std::fixed << std::setprecision(2)
              << "ALLREDUCE_HOST rank=" << rank
              << " warmup=" << warmupIters
              << " iters=" << measureIters
              << " shape=[" << dim0 << "," << dim1 << "]"
              << " bytes=" << elemCount * sizeof(bfloat16)
              << " avg_us=" << avgUs
              << " min_us=" << *minIt
              << " max_us=" << *maxIt
              << " PASSED"
              << std::endl;

    aclrtDestroyStream(stream);
    shmem_finalize();
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}

#endif
