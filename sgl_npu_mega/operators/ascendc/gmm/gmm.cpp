// ============================================================================
// GMM (grouped matmul w4a8 / MXA8W4) megakernel 测试主程序 —— AscendC Matmul API
// ============================================================================
// 数据类型:
//   X (A)           [M, K]              FP8_E4M3   (ND row-major)
//   W (B)           [numGroups, K, N]   FP4_E2M1   (NZ fractal, bTrans)
//      物理: NZ fractal [kBlk=K/32][nBlk=N/16][n_inner(16)][k_inner(32)],
//            内部分型 16(N)×32(K), 与 kernel CopyGmToUb 一致。
//            fp4 打包: 低 nibble=偶数 k_inner, 高 nibble=奇数 k_inner。
//   antiquantScale  [numGroups, N, scaleK] FP8_E8M0  weight MX scale (scaleB)
//            ND, 行=N 步长=scaleK (kernel: antiQuantScaleGlobal_[n*scaleK + kb])
//   perTokenScale   [M, scaleK]         FP8_E8M0   A MX scale (scaleA), scaleK=CeilDiv(K,32)
//   groupList       [numGroups]         INT64      cumsum (type 0)
//   Y (C)           [M, N]              BF16
// 计算: C[m,n] = sum_k X_deq[m,k] * W_deq[g,k,n],
//   其中 X_deq[m,k] = fp8(X_q) * scaleA[m,kb], W_deq[g,k,n] = fp4(W_q) * scaleB[g,n,kb]
//   (MX per-32-K, E8M0 scale = 2^(v-127), FP4 E2M1, FP8 E4M3).
// 测试脚本按真实 MX 量化: scale 由每个 32-K 块最大值定标, golden 用反量化值直接乘.
// ============================================================================
#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

#include "register_gmm.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <cstdio>
#include <random>
#include <cstring>

#define ACL_CHECK(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
            fprintf(stderr, "%s:%d aclError: %d\n", __FILE__, __LINE__, __ret);             \
        }                                                                                   \
    } while (0)

// ── FP4 E2M1 / FP8 E4M3 / E8M0 解码 ─────────────────────────────────────────
static float fp4_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
static float fp8_e4m3_to_float(uint8_t v) {
    if (v == 0x00) return 0.0f;
    if (v == 0x80) return -0.0f;
    int sign = (v & 0x80) ? -1 : 1;
    int exp = (v >> 3) & 0x0F, mant = v & 0x07;
    float val = (exp == 0) ? (mant / 8.0f) * std::pow(2.0f, -6.0f)
              : (exp == 15) ? ((mant == 0) ? INFINITY : NAN)
              : (1.0f + mant / 8.0f) * std::pow(2.0f, exp - 7.0f);
    return sign * val;
}
static float e8m0_to_float(uint8_t v) {
    if (v == 0) return 1.0f;
    float s = std::pow(2.0f, (int)v - 127);
    return (std::isnan(s) || std::isinf(s) || s < 1e-20f) ? 1.0f : s;
}
static uint8_t quantize_to_fp8(float value) {
    float best = INFINITY; uint8_t code = 0;
    for (int i = 0; i < 256; i++) {
        if ((i & 0x7F) == 0x7F) continue;
        float d = std::fabs(value - fp8_e4m3_to_float(i));
        if (d < best) { best = d; code = (uint8_t)i; }
    }
    return code;
}
static uint8_t quantize_to_fp4(float value) {
    float best = INFINITY; uint8_t idx = 0;
    for (uint8_t i = 0; i < 16; i++) {
        float d = std::fabs(value - fp4_e2m1_lut[i]);
        if (d < best) { best = d; idx = i; }
    }
    return idx;
}
static uint8_t encode_e8m0(int exp_val) {
    int b = exp_val + 127;
    if (b < 0) b = 0; if (b > 255) b = 255;
    return (uint8_t)b;
}

// ── 布局常量 (与 kernel 一致) ────────────────────────────────────────────────
constexpr uint64_t GMM_C0 = 32;          // FP8/FP4 NZ C0 (K方向)
constexpr uint64_t GMM_BLOCK_CUBE = 16;  // cube 块对齐 (nAlign / NZ N 分型)
constexpr uint64_t GMM_MX_GROUP = 32;    // MX per-K-block

// W NZ fractal 物理布局 (与 kernel CopyGmToUb MX+fp8 分支一致):
//   每 group: [kBlk=K/C0][nBlk=N/16][n_inner(16)][k_inner(32)]
//   一个分型 16(N) × 32(K) 个 fp4 = 16×16 字节。
//   kernel 读 wGlobal_[kOffset*nAlign + nOffset*C0] (单位 fp4x2=字节), 即
//   行=kBlk (步长 nAlign*16 字节), 列=nBlk (步长 16*16 字节), 块内 n_inner(步长16字节) × k_inner(2个fp4共1字节)。
//   fp4 打包: 低 nibble = 偶数 k_inner, 高 nibble = 奇数 k_inner。
static inline size_t wPhysIdx(int g, int k, int n, int K, int N) {
    int kBlk = k / (int)GMM_C0;
    int kInner = k % (int)GMM_C0;
    int nBlk = n / (int)GMM_BLOCK_CUBE;
    int nInner = n % (int)GMM_BLOCK_CUBE;
    constexpr int bytesPerFractal = (int)GMM_BLOCK_CUBE * (int)GMM_C0 / 2; // 16*32/2 = 256
    size_t groupBytes = static_cast<size_t>(K / (int)GMM_C0) * (N / (int)GMM_BLOCK_CUBE) * bytesPerFractal;
    size_t byte = static_cast<size_t>(g) * groupBytes
                + static_cast<size_t>(kBlk) * (N / (int)GMM_BLOCK_CUBE) * bytesPerFractal
                + static_cast<size_t>(nBlk) * bytesPerFractal
                + static_cast<size_t>(nInner) * ((int)GMM_C0 / 2)
                + (kInner / 2);
    return byte;
}

struct TestData {
    std::vector<uint8_t> xQuant;       // [M,K] FP8
    std::vector<uint8_t> wPacked;      // NZ fractal FP4 packed 字节
    std::vector<uint8_t> scaleA;       // [M, scaleK] E8M0 (ND)
    std::vector<uint8_t> scaleB;       // [numGroups, N, scaleK] E8M0 (ND, 行=N 步长=scaleK)
    std::vector<int64_t> groupList;    // [numGroups] cumsum
    std::vector<float> xFp32;          // [M,K]
    std::vector<float> wFp32;          // [numGroups, K, N] (逻辑 FP4 值)
    std::vector<float> golden;         // [M,N]
    int M, K, N, numGroups, scaleK, nAlign;
};

static TestData generateTestData(int M, int K, int N, int numGroups,
                                 const std::vector<int64_t> &groupSizes)
{
    TestData d;
    d.M = M; d.K = K; d.N = N; d.numGroups = numGroups;
    d.scaleK = (K + (int)GMM_MX_GROUP - 1) / (int)GMM_MX_GROUP;
    d.nAlign = (int)((N + (int)GMM_BLOCK_CUBE - 1) / (int)GMM_BLOCK_CUBE) * (int)GMM_BLOCK_CUBE;

    // 真实 MX 量化: 原始数据幅值 O(1~2), scale 由每个 32-K 块的最大绝对值定标
    // (scale = 2^floor(log2(max_abs))), 量化值落在有符号表示范围内.
    // 反量化值 xFp32/wFp32 = 量化值 * scale, 与 kernel 的计算一致, 输出为正常量级.
    std::mt19937 rng(222);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    std::vector<float> xRaw((size_t)M * K);
    std::vector<float> wRaw((size_t)numGroups * K * N);
    for (size_t i = 0; i < xRaw.size(); i++) xRaw[i] = dist(rng);
    for (size_t i = 0; i < wRaw.size(); i++) wRaw[i] = dist(rng);

    // scaleA [M, scaleK] E8M0 ND: per-(m,kb) 块
    d.scaleA.resize((size_t)M * d.scaleK);
    for (int m = 0; m < M; m++) for (int kb = 0; kb < d.scaleK; kb++) {
        float mx = 0.0f;
        for (int kk = 0; kk < (int)GMM_MX_GROUP; kk++) {
            int k = kb * (int)GMM_MX_GROUP + kk;
            if (k >= K) break;
            mx = std::max(mx, std::fabs(xRaw[(size_t)m * K + k]));
        }
        int exp = (int)std::floor(std::log2(mx + 1e-12f));
        exp = std::max(-127, std::min(127, exp));
        d.scaleA[(size_t)m * d.scaleK + kb] = encode_e8m0(exp);
    }

    // X 按 scaleA 量化回 FP8 (反量化值用于 golden)
    d.xQuant.resize((size_t)M * K);
    d.xFp32.resize((size_t)M * K);
    for (int m = 0; m < M; m++) for (int k = 0; k < K; k++) {
        int kb = k / (int)GMM_MX_GROUP;
        float sc = e8m0_to_float(d.scaleA[(size_t)m * d.scaleK + kb]);
        uint8_t code = quantize_to_fp8(xRaw[(size_t)m * K + k] / sc);
        d.xQuant[(size_t)m * K + k] = code;
        d.xFp32[(size_t)m * K + k] = fp8_e4m3_to_float(code) * sc;
    }

    // W NZ fractal FP4 packed: 每 group [kBlk][nBlk][n_inner(16)][k_inner(32)]
    // 要求 N % 16 == 0, K % 32 == 0 (用例满足).
    size_t wBytes = static_cast<size_t>(numGroups) * (K / (int)GMM_C0) * (N / (int)GMM_BLOCK_CUBE)
                    * (int)GMM_BLOCK_CUBE * (int)GMM_C0 / 2;
    d.wPacked.assign(wBytes, 0);
    d.wFp32.resize((size_t)numGroups * K * N);
    // scaleB [numGroups, N, scaleK] E8M0 ND, 行=N 步长=scaleK (与 kernel 一致:
    //   antiQuantScaleGlobal_[nOffset*scaleK + kb], UpdateGmAddr += N*scaleK)
    // scaleB[g][n][kb] 对应 W[g, k in [kb*32,(kb+1)*32), n] 这一块的最大值.
    d.scaleB.resize(static_cast<size_t>(numGroups) * N * d.scaleK);
    for (int g = 0; g < numGroups; g++) for (int n = 0; n < N; n++) {
        for (int kb = 0; kb < d.scaleK; kb++) {
            float mxb = 0.0f;
            for (int kk = 0; kk < (int)GMM_MX_GROUP; kk++) {
                int k = kb * (int)GMM_MX_GROUP + kk;
                if (k >= K) break;
                mxb = std::max(mxb, std::fabs(wRaw[((size_t)g * K + k) * N + n]));
            }
            int exp = (int)std::floor(std::log2(mxb + 1e-12f));
            exp = std::max(-127, std::min(127, exp));
            d.scaleB[(static_cast<size_t>(g) * N + n) * d.scaleK + kb] = encode_e8m0(exp);
        }
        // W 按 scaleB 量化回 FP4 并打包进 NZ fractal (反量化值用于 golden)
        for (int k = 0; k < K; k++) {
            int kb = k / (int)GMM_MX_GROUP;
            float sc = e8m0_to_float(d.scaleB[(static_cast<size_t>(g) * N + n) * d.scaleK + kb]);
            float v = wRaw[((size_t)g * K + k) * N + n] / sc;
            uint8_t idx = quantize_to_fp4(v);
            d.wFp32[((size_t)g * K + k) * N + n] = fp4_e2m1_lut[idx] * sc;
            size_t byteIdx = wPhysIdx(g, k, n, K, N);
            uint8_t &b = d.wPacked[byteIdx];
            int kInner = k % (int)GMM_C0;
            if ((kInner & 1) == 0) b = (b & 0xF0) | (idx & 0x0F);
            else b = (b & 0x0F) | ((idx & 0x0F) << 4);
        }
    }

    // groupList cumsum
    d.groupList.resize(numGroups);
    int64_t acc = 0;
    for (int g = 0; g < numGroups; g++) { acc += groupSizes[g]; d.groupList[g] = acc; }

    // golden: xFp32/wFp32 已是反量化值 (量化值 * scale, 即 kernel 端
    //   C = (perTokenScale . A) x (antiquantScale . dequant_W) 的每一项),
    // 直接相乘即可, 不能再乘 scale —— 与 grouped_matmul_w4a8 的
    // computeQuantizedGolden 一致 (先反量化 A/B, 再矩阵乘).
    d.golden.assign((size_t)M * N, 0.0f);
    for (int g = 0; g < numGroups; g++) {
        int64_t ms = (g == 0) ? 0 : d.groupList[g - 1], me = d.groupList[g];
        for (int64_t m = ms; m < me; m++) for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += d.xFp32[(size_t)m * K + k] * d.wFp32[((size_t)g * K + k) * N + n];
            }
            d.golden[(size_t)m * N + n] = sum;
        }
    }
    return d;
}

static std::vector<uint64_t> CompareData(const std::vector<op::bfloat16> &result, const std::vector<float> &expect)
{
    // 相对容差: |a-e| <= max(rtol*|e|, atol). MX 量化/BF16 累加误差与幅值成比例,
    // 用相对容差能正确判定 (与 grouped_matmul_w4a8 一致).
    const float rtol = 1.0f / 16;
    const float atol = 1e-3f; // 绝对下限: 值本身 ~O(几~几十) 时, atol 基本不参与
    std::vector<uint64_t> err;
    for (uint64_t i = 0; i < result.size(); ++i) {
        float a = (float)result[i], e = expect[i];
        if (std::isnan(a) || std::isinf(a) || std::isnan(e) || std::isinf(e)) { err.push_back(i); continue; }
        if (std::fabs(a - e) > rtol * std::fabs(e) + atol) err.push_back(i);
    }
    return err;
}

static int runGmmTest(int M, int K, int N, int numGroups, int coreNum,
                      const std::vector<int64_t> &groupSizes, aclrtStream stream)
{
    using namespace blade;
    std::cout << "\n=== GMM Test: M=" << M << " K=" << K << " N=" << N
              << " numGroups=" << numGroups << " cores=" << coreNum << " ===" << std::endl;
    auto td = generateTestData(M, K, N, numGroups, groupSizes);

    size_t sizeX = td.xQuant.size();
    size_t sizeW = td.wPacked.size();
    size_t sizeScaleA = td.scaleA.size();
    size_t sizeScaleB = td.scaleB.size();
    size_t sizeGroupList = numGroups * sizeof(int64_t);
    // 输出 Y: BF16 (与 w4a8 对齐)
    size_t sizeC = (size_t)M * N * 2;

    void *dX, *dW, *dScaleA, *dScaleB, *dGroupList, *dC;
    ACL_CHECK(aclrtMalloc(&dX, sizeX, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dW, sizeW, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dScaleA, sizeScaleA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dScaleB, sizeScaleB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dGroupList, sizeGroupList, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST));

    ACL_CHECK(aclrtMemcpy(dX, sizeX, td.xQuant.data(), sizeX, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dW, sizeW, td.wPacked.data(), sizeW, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleA, sizeScaleA, td.scaleA.data(), sizeScaleA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleB, sizeScaleB, td.scaleB.data(), sizeScaleB, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dGroupList, sizeGroupList, td.groupList.data(), sizeGroupList, ACL_MEMCPY_HOST_TO_DEVICE));

    // 声明形式与 w4a8 对齐 (物理布局不变):
    //   W   [numGroups, K/32, N/16, 16, 32] U8   NZ fractal packed
    //   scaleA [M, scaleK/2, 2]   E8M0 (物理 M*scaleK 字节连续)
    //   scaleB [numGroups, N, scaleK/2, 2] E8M0 (物理 每组 N*scaleK 字节连续)
    int K_blocks = K / (int)GMM_C0;    // = scaleK
    int N_blocks = N / (int)GMM_BLOCK_CUBE;
    GraphBuilder gb;
    GraphTensor tX = gb.tensor("X", {M, K}, DType::FP8_E4M3).pool(MemoryPool::External).addr(dX);
    GraphTensor tW = gb.tensor("W", {numGroups, K_blocks, N_blocks, 16, 32}, DType::U8).pool(MemoryPool::External).addr(dW);
    GraphTensor tScaleB = gb.tensor("antiquantScale", {numGroups, N, (int64_t)td.scaleK / 2, 2}, DType::FP8_E8M0).pool(MemoryPool::External).addr(dScaleB);
    GraphTensor tScaleA = gb.tensor("perTokenScale", {M, (int64_t)td.scaleK / 2, 2}, DType::FP8_E8M0).pool(MemoryPool::External).addr(dScaleA);
    GraphTensor tGroupList = gb.tensor("groupList", {numGroups}, DType::I64).pool(MemoryPool::External).addr(dGroupList);

    // 不传 num_cores: GmmTilingFunc 固定 coreNum=1, 输出按 M 切 numGroups 个 tile
    // (tile id == group idx), 每个 tile 只处理一个 group (见 register_gmm.cpp / kernel).
    OpAttributes attrs;
    auto gmmOp = blade::ops::tiled_gmm(attrs, tX, tW, tScaleB, tScaleA, tGroupList);
    gmmOp.pool(MemoryPool::External).addr(dC);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan(graph, compileOpts);
    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        auto &h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.updateTensorAddress("X", dX);
    bufferManager.updateTensorAddress("W", dW);
    bufferManager.updateTensorAddress("antiquantScale", dScaleB);
    bufferManager.updateTensorAddress("perTokenScale", dScaleA);
    bufferManager.updateTensorAddress("groupList", dGroupList);
    bufferManager.bindOpHandles();

    aclError launchErr = aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(), 24, 1, stream,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true);
    if (launchErr != ACL_SUCCESS) {
        std::cerr << "aclrtLaunchMega failed: " << launchErr << std::endl;
        ACL_CHECK(aclrtFree(dX)); ACL_CHECK(aclrtFree(dW)); ACL_CHECK(aclrtFree(dC));
        ACL_CHECK(aclrtFree(dScaleA)); ACL_CHECK(aclrtFree(dScaleB)); ACL_CHECK(aclrtFree(dGroupList));
        return 1;
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));

    std::vector<op::bfloat16> hostC(M * N);
    ACL_CHECK(aclrtMemcpy(hostC.data(), sizeC, dC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));

    auto errors = CompareData(hostC, td.golden);
    std::cout << "\n=== NPU vs CPU (First 10) ===" << std::endl;
    for (int i = 0; i < 10 && i < (int)hostC.size(); i++)
        std::cout << "  [" << i << "] NPU:" << (float)hostC[i] << " CPU:" << td.golden[i] << std::endl;
    std::cout << "=== NPU vs CPU (Last 10) ===" << std::endl;
    for (int i = std::max(0, (int)hostC.size() - 10); i < (int)hostC.size(); i++)
        std::cout << "  [" << i << "] NPU:" << (float)hostC[i] << " CPU:" << td.golden[i] << std::endl;

    // 统计并打印 NPU 结果为 0 的元素 (排除 golden 也为 0 的真零, 避免误报).
    int zeroHits = 0, zeroHitsPrinted = 0;
    for (uint64_t i = 0; i < hostC.size(); i++) {
        float a = (float)hostC[i], e = td.golden[i];
        if (a == 0.0f && std::fabs(e) > 1e-3f) {
            if (zeroHitsPrinted < 10)
                std::cout << "  [NPU=0] idx:" << i << " (m=" << (i / N) << ", n=" << (i % N)
                          << ") NPU:0 CPU:" << e << std::endl;
            zeroHitsPrinted++;
            zeroHits++;
        }
    }
    if (zeroHits > 0) std::cerr << "WARNING: NPU==0 but CPU!=0 count = " << zeroHits << " (shown " << zeroHitsPrinted << ")" << std::endl;
    else std::cout << "OK: no NPU==0 element with non-zero golden." << std::endl;
    if (errors.empty()) std::cout << "Compare success !!!!!" << std::endl;
    else {
        std::cerr << "Compare failed. Error count: " << errors.size() << std::endl;
        for (size_t i = 0; i < std::min(errors.size(), (size_t)10); i++)
            std::cout << "Idx:" << errors[i] << " npu:" << (float)hostC[errors[i]]
                      << " cpu:" << td.golden[errors[i]] << std::endl;
    }
    ACL_CHECK(aclrtFree(dX)); ACL_CHECK(aclrtFree(dW)); ACL_CHECK(aclrtFree(dC));
    ACL_CHECK(aclrtFree(dScaleA)); ACL_CHECK(aclrtFree(dScaleB)); ACL_CHECK(aclrtFree(dGroupList));
    return errors.empty() ? 0 : 1;
}

int main()
{
    using namespace blade;
    const char *devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    int failures = 0;
    {
        // K=256, N=4096: N%BLOCK_CUBE=0, K%C0=0 ✓ (NZ fractal 对齐).
        // coreNum 此处仅用于打印; 实际分核由 register 侧固定 coreNum=1 单核串行.
        const int M = 256, K = 6144, N = 512, numGroups = 16, coreNum = 16;
        std::vector<int64_t> groupSizes(numGroups, M / numGroups);
        failures += runGmmTest(M, K, N, numGroups, coreNum, groupSizes, stm);
    }
    std::cout << "\n============================================" << std::endl;
    std::cout << (failures == 0 ? "ALL TESTS PASSED" : std::to_string(failures) + " TEST(S) FAILED") << std::endl;
    std::cout << "============================================" << std::endl;
    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return failures;
}
