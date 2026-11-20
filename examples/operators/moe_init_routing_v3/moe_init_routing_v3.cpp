#include "blade.h"
#include "megakernel.h"
#include "logger.h"

namespace mk::operators {
struct MoeInitRoutingOpArgs;
}

#include "register_moe_init_routing_v3.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "bfloat16.h"
using bfloat16 = op::bfloat16;
using namespace std;

// CPU-side FP8_E4M3FN converter (same one used by the proven dynamic_mx_quant test).
#define FP8_CONVERSION_HOST
#include "../common/fp8_conversion.h"

// ---------------------------------------------------------------------------
// Small BF16 helpers (round-to-nearest-even, matching the Ascend bf16 <-> fp32
// widening / vector bf16 Mul semantics used inside the moe kernel).
// ---------------------------------------------------------------------------
static inline float bf16_to_float(uint16_t raw)
{
    uint32_t bits = static_cast<uint32_t>(raw) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

static inline uint16_t float_to_bf16(float v)
{
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(v));
    uint32_t lo = bits & 0x0000FFFFu;
    uint16_t raw = static_cast<uint16_t>(bits >> 16);
    if (lo > 0x8000u || (lo == 0x8000u && (raw & 1))) raw++;
    return raw;
}

// ---------------------------------------------------------------------------
// Golden for moe_init_routing_v3 gather + MXFP8-E4M3 quantization, replicating
// the integer BF16-bit algorithm in MoeGatherOutMxfp8Quant (see
// register/op_kernel/moe_v3_gather_mxfp8_quant.h).
//
// x            : [n, cols] bf16 bit patterns (raw uint16)
// rowIdxValue  : [n*k] per-expanded-output source-row index values; the kernel
//                computes srcRow = rowIdxValue[i] / k
// ex           : out [n*k, cols]  fp8_e4m3 bytes
// esc          : out [n*k, scaleCols(CeilAlign2(CeilDiv(cols,32)))] e8m0 bytes
// ---------------------------------------------------------------------------
static void goldenMoeGatherMxfp8(const std::vector<uint16_t> &x, int64_t n, int64_t k, int64_t cols,
                                 const std::vector<int32_t> &rowIdxValue,
                                 std::vector<uint8_t> &ex, std::vector<uint8_t> &esc)
{
    constexpr int64_t MX_BLOCK = 32;
    constexpr uint16_t BF16_EXP_MASK = 0x7f80;
    constexpr uint16_t E4M3_EMAX = 8;          // fp8Emax for E4M3
    constexpr uint16_t BF16_INF = 0x7f80;

    int64_t nk = n * k;
    int64_t numBlocks = (cols + MX_BLOCK - 1) / MX_BLOCK;
    int64_t scaleCols = ((numBlocks + 1) / 2) * 2; // CeilAlign(numBlocks, 2), each row has this many e8m0
    ex.assign(nk * cols, 0);
    esc.assign(nk * scaleCols, 0);

    for (int64_t r = 0; r < nk; r++) {
        int64_t srcRow = rowIdxValue[r] / k; // kernel: srcIdx = idx/k
        for (int64_t b = 0; b < numBlocks; b++) {
            int64_t start = b * MX_BLOCK;
            int64_t end = std::min(start + MX_BLOCK, cols);

            // 1. scaleAlg=0 takes the maximum BF16 exponent in the block.
            uint16_t amax = 0;
            for (int64_t c = start; c < end; c++) {
                uint16_t av = x[srcRow * cols + c] & BF16_EXP_MASK;
                if (av > amax) amax = av;
            }

            // 2. E8M0 scale, identical to npu_dynamic_mx_quant OCP.
            uint16_t expBits = amax >> 7;
            uint16_t lowExp = (expBits <= E4M3_EMAX) ? 1 : 0;
            uint16_t roundedScale = expBits - E4M3_EMAX;
            if (lowExp) roundedScale = 0;
            uint8_t mxScale = static_cast<uint8_t>(roundedScale);
            if (amax >= BF16_INF) mxScale = 0x00ff; // inf/nan -> e8m0 nan (not expected)
            if (amax == 0) mxScale = 0;
            esc[r * scaleCols + b] = mxScale;

            // 3. invScale as bf16 = 2^(-roundedScale) represented in bf16 exp bits.
            // Replicate the kernel EXACTLY (moe_v3_gather_mxfp8_quant.h vfComputeRoundScale):
            //   invExp  = 0x00FE - roundedScale
            //   invScale = (uint16)(invExp << 7)
            uint16_t invExp = static_cast<uint16_t>(0x00FE - roundedScale);
            uint16_t invScaleBits = static_cast<uint16_t>(invExp << 7);
            if (roundedScale == 0x00fe) invScaleBits = 0x0040; // exponent underflow (not expected)
            float inv = bf16_to_float(invScaleBits);

            // 4. quantize: bf16 Mul (round to bf16) then bf16->fp32->fp8 (RINT)
            for (int64_t c = start; c < end; c++) {
                float val = bf16_to_float(x[srcRow * cols + c]);
                float prod = val * inv;
                float prodBf16 = bf16_to_float(float_to_bf16(prod));
                ex[r * cols + c] = fp8::cpu_fp32_to_fp8_e4m3(prodBf16);
            }
        }
    }
}

int main()
{
    using namespace mk;

    const char *devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t numTokens = 8;   // n
    int64_t numExperts = 256;
    int64_t k = 8;           // top-k
    int64_t hiddenSize = 6144;
    int64_t activeRows = numTokens;
    int64_t nk = numTokens * k;
    int64_t scaleCols = ((hiddenSize + 31) / 32 + 1) / 2 * 2; // CeilAlign(CeilDiv(cols,32),2) = 192 here

    // --- Declare the 4 schema inputs (x, expertIdx, expandedRowIdx, sortExpertAndTokenCount) ---
    GraphTensor x = gb.tensor("x", {numTokens, hiddenSize}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor expertx = gb.tensor("expertIdx", {numTokens, k}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor expandedRowIdx = gb.tensor("expandedRowIdx", {nk}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor sortScratch =
        gb.tensor("sortExpertAndTokenCount", {4096}, DType::I32).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["active_rows"] = std::vector<int64_t>{activeRows};

    auto op_result = gb.addOpWithShapeInfer("moe_init_routing_v3", "moe_init_routing_v3",
        {x.id(), expertx.id(), expandedRowIdx.id(), sortScratch.id()}, attrs);
    int expanded_x_id = op_result.output(0);
    int expanded_scale_id = op_result.output(1);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    // -----------------------------------------------------------------------
    // Generate host inputs in C++ (no file I/O)
    // -----------------------------------------------------------------------
    int64_t xSize = numTokens * hiddenSize;
    std::vector<uint16_t> hostX(xSize);                               // bf16 bit patterns
    for (int64_t i = 0; i < xSize; i++) {
        float fv = std::sin(i * 0.031f) * 3.0f + (float)(i % 7 - 3) * 0.6f;
        hostX[i] = float_to_bf16(fv);
    }

    std::vector<int32_t> hostExpertIdx(nk);
    std::vector<int32_t> hostExpandedRowIdx(nk);
    for (int64_t i = 0; i < nk; i++) {
        hostExpertIdx[i] = static_cast<int32_t>((i * 3) % numExperts); // unused by gather kernel
        // SCATTER(rowIdxType=1): kernel reads per-output source index from here,
        // srcRow = expandedRowIdx[i]/k. i=0..63 -> srcRow 0..7 (within n=8).
        hostExpandedRowIdx[i] = static_cast<int32_t>(i);
    }

    // sortExpertAndTokenCount is read by the kernel at fixed offsets.
    //   Align(nk,4)   = 64 : (GATHER mode only) per-output source-row index values start here
    //   Align(nk,4)*2 + Align(actualExpertNum,4) = 128 + 256 = 384:
    //                       expertTotalCount (= nk) is read here via GetValue(0)
    // rowIdxType=1(SCATTER): the per-output source indices are read from the
    //   expandedRowIdx input, NOT from this scratch region.
    int64_t alignIdx = (nk * 4 + 31) / 32 * 32 / 4; // Align(nk,4) = 64
    int64_t actualExpertNum = 256; // must match tiling (DoOpTiling writes expertNum=256)
    int64_t countOffset =
        alignIdx * 2 + (actualExpertNum * 4 + 31) / 32 * 32 / 4; // + Align(actualExpertNum,4) = 256 -> 384
    std::vector<int32_t> hostScratch(4096, 0);
    for (int64_t i = 0; i < nk; i++) {
        hostScratch[alignIdx + i] = static_cast<int32_t>(i); // GATHER-mode value (unused in SCATTER)
    }
    hostScratch[countOffset] = static_cast<int32_t>(nk); // expertTotalCount

    // -----------------------------------------------------------------------
    // Golden (gather + MXFP8-E4M3 quant), computed in C++
    // -----------------------------------------------------------------------
    std::vector<uint8_t> goldenX(nk * hiddenSize);
    std::vector<uint8_t> goldenScale(nk * scaleCols);
    std::vector<int32_t> rowIdxValue(nk);
    for (int64_t i = 0; i < nk; i++) rowIdxValue[i] = hostExpandedRowIdx[i]; // SCATTER mode source
    goldenMoeGatherMxfp8(hostX, numTokens, k, hiddenSize, rowIdxValue, goldenX, goldenScale);

    // -----------------------------------------------------------------------
    // Allocate, copy inputs, launch
    // -----------------------------------------------------------------------
    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", reinterpret_cast<const bfloat16 *>(hostX.data()));
    bufferManager.copyToTensor("expertIdx", hostExpertIdx.data());
    bufferManager.copyToTensor("expandedRowIdx", hostExpandedRowIdx.data());
    bufferManager.copyToTensor("sortExpertAndTokenCount", hostScratch.data());

    // DIAGNOSTIC: pre-fill BOTH output GM buffers with a sentinel before launch, so
    // after launch we can tell whether the kernel wrote AT ALL to these exact addresses:
    //   * all bytes still 0xAB  -> kernel never wrote here (wrong addr / no dispatch)
    //   * all bytes now 0x00    -> kernel actively wrote zeros (compute path zeroing)
    //   * mix                   -> partial write
    const uint8_t SENTINEL = 0xAB;
    std::vector<uint8_t> sentinelX(nk * hiddenSize, SENTINEL);
    std::vector<uint8_t> sentinelScale(nk * scaleCols, SENTINEL);
    bufferManager.copyToTensor(expanded_x_id, sentinelX.data());
    bufferManager.copyToTensor(expanded_scale_id, sentinelScale.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);

    aclrtSynchronizeStream(stm);

    std::vector<uint8_t> hostExpandedX(nk * hiddenSize);
    std::vector<uint8_t> hostExpandedScale(nk * scaleCols);
    bufferManager.copyFromTensor(hostExpandedX.data(), expanded_x_id);
    bufferManager.copyFromTensor(hostExpandedScale.data(), expanded_scale_id);

    // DIAGNOSTIC REPORT: how many output bytes were touched (= changed from sentinel).
    int64_t untouchedX = 0, nonzeroX = 0;
    for (size_t i = 0; i < hostExpandedX.size(); i++) {
        if (hostExpandedX[i] == SENTINEL) untouchedX++;
        if (hostExpandedX[i] != 0) nonzeroX++;
    }
    int64_t untouchedScale = 0, nonzeroScale = 0;
    for (size_t i = 0; i < hostExpandedScale.size(); i++) {
        if (hostExpandedScale[i] == SENTINEL) untouchedScale++;
        if (hostExpandedScale[i] != 0) nonzeroScale++;
    }
    std::cout << "[DIAG] expandedX: size=" << hostExpandedX.size() << " untouched(" << (int)SENTINEL
              << ")=" << untouchedX << " nonzero=" << nonzeroX << std::endl;
    std::cout << "[DIAG] expandedScale: size=" << hostExpandedScale.size() << " untouched(" << (int)SENTINEL
              << ")=" << untouchedScale << " nonzero=" << nonzeroScale << std::endl;
    std::cout << "[DIAG] expandedX[0..3]=" << (int)hostExpandedX[0] << "," << (int)hostExpandedX[1] << ","
              << (int)hostExpandedX[2] << "," << (int)hostExpandedX[3] << " expandedScale[0..3]="
              << (int)hostExpandedScale[0] << "," << (int)hostExpandedScale[1] << "," << (int)hostExpandedScale[2]
              << "," << (int)hostExpandedScale[3] << std::endl;

    std::cout << "=== MoeInitRoutingV3 Test Results ===" << std::endl;
    std::cout << "Shape: numTokens=" << numTokens << ", numExperts=" << numExperts
              << ", k=" << k << ", hiddenSize=" << hiddenSize << std::endl;

    // ---- DIAGNOSTIC: dump golden block-0 intermediates + back out kernel's invScale ----
    {
        const int64_t MX_BVALID = 32;
        uint16_t amax = 0;
        for (int64_t c = 0; c < MX_BVALID && c < (int64_t)hostX.size(); c++) {
            uint16_t av = hostX[0 * hiddenSize + c] & 0x7f80;
            if (av > amax) amax = av;
        }
        uint16_t ebits = amax >> 7;
        uint16_t rscale = ebits - 8;
        if (ebits <= 8) rscale = 0;
        // golden invScale now replicates kernel's (0x00FE - rscale) << 7
        uint16_t kInvBits = static_cast<uint16_t>((uint16_t)(0x00fe - rscale) << 7);
        // reference: 2^(-rscale) as bf16, exponent field 127 - rscale -> (0x7f-rscale)<<7
        uint16_t cInvBits = static_cast<uint16_t>((uint16_t)(0x007f - rscale) << 7);
        std::cout << "[DIAG] row0 blk0: amax=0x" << std::hex << amax << " expBits=" << std::dec << ebits
                  << " rscale=" << rscale << "\n";
        std::cout << "[DIAG] invScale bits: kernel/golden(0xfe-r)<<7=0x" << std::hex << kInvBits
                  << " correct(0x7f-r)<<7=0x" << cInvBits << std::dec << "\n";
        std::cout << "[DIAG] first8: idx got(X) golden(B) xbits(srcRow0)\n";
        for (int i = 0; i < 8 && i < (int)hostExpandedX.size(); i++) {
            uint16_t xb = hostX[i]; // srcRow = rowIdxValue[i]/k; here i<k -> srcRow 0, col i
            std::cout << "[DIAG]   " << i << " X=" << (int)hostExpandedX[i] << " G=" << (int)goldenX[i]
                      << " x=0x" << std::hex << xb << std::dec << "\n";
        }
    }

    int err_cnt = 0;
    int fail_cnt = 0;
    for (size_t i = 0; i < hostExpandedX.size(); i++) {
        if (hostExpandedX[i] != goldenX[i]) {
            if (err_cnt < 10) {
                std::cout << "err: " << i << ", " << (int)hostExpandedX[i] << ", " << (int)goldenX[i]
                          << " got=" << fp8::fp8_e4m3_to_float(hostExpandedX[i])
                          << " exp=" << fp8::fp8_e4m3_to_float(goldenX[i]) << std::endl;
            }
            err_cnt++;
        }
    }

    if (!err_cnt) {
        std::cout << "norm: " << 0 << ", " << (int)hostExpandedX[0] << ", " << (int)goldenX[0] << std::endl;
        std::cout << "norm: " << 1 << ", " << (int)hostExpandedX[1] << ", " << (int)goldenX[1] << std::endl;
        std::cout << "hostExpandedX Successed" << std::endl;
    } else {
        std::cout << "Total hostExpandedX error count is " << err_cnt << std::endl;
    }
    fail_cnt += err_cnt;

    err_cnt = 0;
    for (size_t i = 0; i < hostExpandedScale.size(); i++) {
        if (hostExpandedScale[i] != goldenScale[i]) {
            if (err_cnt < 10) {
                std::cout << "err: " << i << ", " << (int)hostExpandedScale[i] << ", " << (int)goldenScale[i]
                          << std::endl;
            }
            err_cnt++;
        }
    }

    if (!err_cnt) {
        std::cout << "norm: " << 0 << ", " << (int)hostExpandedScale[0] << ", " << (int)goldenScale[0] << std::endl;
        std::cout << "norm: " << 1 << ", " << (int)hostExpandedScale[1] << ", " << (int)goldenScale[1] << std::endl;
        std::cout << "hostExpandedScale Successed" << std::endl;
    } else {
        std::cout << "Total hostExpandedScale error count is " << err_cnt << std::endl;
    }
    fail_cnt += err_cnt;

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return fail_cnt ? 1 : 0;
}
