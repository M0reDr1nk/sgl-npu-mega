#include "bfloat16.h"
#include "pk_launch.h"
using bfloat16 = op::bfloat16;

#include "print_callback/print_callback.h"
#include "register/register_dynamic_mx_quant.h"
#define FP8_CONVERSION_HOST
#include "../common/fp8_conversion.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>

static inline float bf16_to_float(uint16_t raw) {
    uint32_t bits = static_cast<uint32_t>(raw) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

static inline uint16_t float_to_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(v));
    uint32_t lo = (bits & 0x0000FFFF);
    uint16_t raw = static_cast<uint16_t>(bits >> 16);
    if (lo > 0x8000 || (lo == 0x8000 && (raw & 1))) raw++;
    return raw;
}

// FP8_E4M3FN (Ascend format, no infinity): max = 2^8 * 1.75 = 448
// Use Ascend runtime FP8 conversion (identical to dynamic_quant_v2)
static inline uint8_t fp32_to_fp8_e4m3(float v) { return fp8::cpu_fp32_to_fp8_e4m3(v); }
static inline float   fp8_e4m3_to_float(uint8_t raw) { return fp8::fp8_e4m3_to_float(raw); }

// FP8 E8M0: 8-bit exponent, bias=127, power-of-2 only. 0x00=0, 0xFF=NaN.
static inline uint8_t fp32_to_e8m0(float v) {
    if (v <= 0.0f) return 0x00;
    if (v != v) return 0xFF;  // NaN check
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(v));
    int32_t exp = ((bits >> 23) & 0xFF) - 127;
    int32_t e8m0 = exp + 127;
    if (e8m0 <= 0) return 0x00;
    if (e8m0 >= 255) return 0xFE;
    return static_cast<uint8_t>(e8m0);
}

static inline float e8m0_to_float(uint8_t raw) {
    if (raw == 0x00) return 0.0f;
    if (raw == 0xFF) return NAN;
    int32_t exp = static_cast<int32_t>(raw) - 127;
    uint32_t fp32 = (exp + 127) << 23;
    float result;
    std::memcpy(&result, &fp32, sizeof(result));
    return result;
}

constexpr uint32_t MX_BLOCK_SIZE = 32;

// Forward decl
static void goldenMxQuant(const std::vector<uint16_t> &x,
    std::vector<uint8_t> &y, std::vector<uint8_t> &scale,
    int64_t M, int64_t K);

// ============================================================================
// Self-check: verify BF16, FP8_E4M3FN, FP8_E8M0 encode/decode roundtrip
// ============================================================================
static bool runSelfCheck() {
    std::cout << "=== Self-check: BF16 / FP8_E4M3FN / FP8_E8M0 roundtrip ===" << std::endl;
    bool pass = true;

    // -- BF16 --
    float bfInputs[] = {0.0f, 1.0f, -1.0f, 3.14f, -2.5f, 0.001f, 65504.0f};
    std::cout << "BF16:";
    for (float f : bfInputs) {
        uint16_t bf = float_to_bf16(f);
        float back = bf16_to_float(bf);
        float diff = std::fabs(f - back) / std::max(1.0f, std::fabs(f));
        std::cout << " " << f << "->0x" << std::hex << bf << std::dec << "->" << back;
        if (diff > 0.01f) { std::cout << " FAIL"; pass = false; }
    }
    std::cout << std::endl;

    // -- FP8_E4M3FN --
    float fp8Inputs[] = {0.0f, 1.0f, -1.0f, 2.5f, -2.5f, 448.0f, -448.0f, 0.125f, 0.001f, 300.0f, -300.0f};
    std::cout << "FP8_E4M3:";
    for (float f : fp8Inputs) {
        uint8_t f8 = fp32_to_fp8_e4m3(f);
        float back = fp8_e4m3_to_float(f8);
        float diff = std::fabs(f - back) / std::max(1.0f, std::fabs(f));
        std::cout << " " << f << "->0x" << std::hex << (int)f8 << std::dec << "->" << back;
        if (diff > 0.25f && !(f > 400.0f)) { std::cout << " FAIL"; pass = false; }
    }
    std::cout << std::endl;

    // -- FP8_E8M0 (power-of-2 only, high relative error for non-powers) --
    float e8m0Inputs[] = {0.0f, 1.0f, 2.0f, 0.5f, 0.25f, 4.0f, 0.015625f, 64.0f};
    std::cout << "FP8_E8M0:";
    for (float f : e8m0Inputs) {
        uint8_t e8 = fp32_to_e8m0(f);
        float back = e8m0_to_float(e8);
        std::cout << " " << f << "->0x" << std::hex << (int)e8 << std::dec << "->" << back;
        // E8M0 is power-of-2 only; for powers of 2, should be exact
        if (f != 0.0f && std::fabs(f - back) / f > 0.01f) {
            std::cout << " FAIL"; pass = false;
        }
    }
    std::cout << std::endl;

    // -- MX quant golden on known values --
    // x = [0, 1, 2, ..., 31] in BF16, 1 row, K=32, 1 block
    // amax=31, scale=2^(floor(log2(31))-8)=2^(-4)=0.0625, e8m0=123
    // Due to power-of-2 scale, large values may saturate (e.g. 31/0.0625=496 > 240)
    // — this is correct MX behavior, not an error.
    std::cout << "MX golden [1x32]:";
    std::vector<uint16_t> x32(32);
    for (int i = 0; i < 32; i++) x32[i] = float_to_bf16((float)i);
    std::vector<uint8_t> y32(32), s32(1);
    goldenMxQuant(x32, y32, s32, 1, 32);
    float sVal = e8m0_to_float(s32[0]);
    uint8_t sEnc = s32[0];
    std::cout << " e8m0=0x" << std::hex << (int)sEnc << std::dec << " scale=" << sVal;
    // Check: scale should be 2^-4 = 0.0625, E8M0 encoding = 123 (0x7B)
    if (sEnc != 0x7B || sVal < 0.06f || sVal > 0.065f) {
        std::cout << " FAIL"; pass = false;
    } else {
        std::cout << " OK";
    }
    // Spot-check: small values roundtrip well
    for (int i : {1, 2, 4, 8}) {
        float orig = (float)i;
        float recovered = fp8_e4m3_to_float(y32[i]) * sVal;
        if (std::fabs(orig - recovered) / orig > 0.01f) {
            std::cout << " (v" << i << " FAIL)"; pass = false;
        }
    }
    std::cout << std::endl;

    std::cout << (pass ? "Self-check PASSED" : "Self-check FAILED") << std::endl;
    return pass;
}

static void goldenMxQuant(const std::vector<uint16_t> &x,
    std::vector<uint8_t> &y, std::vector<uint8_t> &scale,
    int64_t M, int64_t K) {
    uint32_t numBlocks = (K + MX_BLOCK_SIZE - 1) / MX_BLOCK_SIZE;
    for (int64_t m = 0; m < M; ++m) {
        for (uint32_t b = 0; b < numBlocks; ++b) {
            float amax = 0.0f;
            uint32_t start = b * MX_BLOCK_SIZE;
            uint32_t end = std::min(start + MX_BLOCK_SIZE, static_cast<uint32_t>(K));
            for (uint32_t n = start; n < end; ++n) {
                float val = std::fabs(bf16_to_float(x[m * K + n]));
                if (val > amax) amax = val;
            }
            float s;
            if (amax == 0.0f) {
                s = 0.0f;
            } else {
                uint32_t abits;
                std::memcpy(&abits, &amax, sizeof(abits));
                int32_t e = ((abits >> 23) & 0xFF) - 127;
                int32_t scaleExp = e - 8;
                s = std::ldexp(1.0f, scaleExp);
            }
            uint8_t e8m0 = fp32_to_e8m0(s);
            float sFloat = e8m0_to_float(e8m0);
            if (sFloat == 0.0f) sFloat = 1.0f;
            scale[m * numBlocks + b] = e8m0;
            float sRecip = 1.0f / sFloat;   
            for (uint32_t n = start; n < end; ++n) {
                float val = bf16_to_float(x[m * K + n]);
                float q = val * sRecip;
                q = bf16_to_float(float_to_bf16(q));
                y[m * K + n] = fp32_to_fp8_e4m3(q);
            }
        }
    }
}

static bool runTest(aclrtStream stm, const blade::CompileOptions &opts,
    int64_t M, int64_t K, bool refreshCtx) {
    using namespace blade;
    size_t numel = M * K;
    uint32_t numBlocks = (K + MX_BLOCK_SIZE - 1) / MX_BLOCK_SIZE;

    std::vector<uint16_t> hostX(numel);
    for (size_t i = 0; i < numel; ++i) {
        float fv = std::sin(i * 0.03f) * 5.0f + (static_cast<int>(i) % 7 - 3) * 0.8f;
        hostX[i] = float_to_bf16(fv);
    }

    std::vector<uint8_t> goldenY(numel);
    std::vector<uint8_t> goldenScale(M * numBlocks);
    goldenMxQuant(hostX, goldenY, goldenScale, M, K);

    GraphBuilder gb;
    GraphTensor x = gb.tensor("x", {M, K}, DType::BF16).pool(MemoryPool::Recyclable);
    OpAttributes attrs;
    auto result = ops::dynamic_mx_quant(attrs, x);
    OpGraph graph = gb.buildOpGraph();
    auto plan = LaunchPlanner().buildLaunchPlan<pk_runtime::callbacks::PrintCtx>(graph, opts);

    BufferManager<pk_runtime::callbacks::PrintCtx> buf(plan);
    buf.allocate();
    buf.copyToTensor("x", reinterpret_cast<const bfloat16 *>(hostX.data()));
    buf.bindOpHandles();
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        opts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), refreshCtx));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

    std::vector<uint8_t> hostY(numel);
    std::vector<uint8_t> hostScale(M * numBlocks);
    buf.copyFromTensor(hostY.data(), result.outputs[0].id());
    buf.copyFromTensor(hostScale.data(), result.outputs[1].id());

    uint64_t yErr = 0, sErr = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(numel); ++i) {
        if (hostY[i] != goldenY[i]) {
            if (yErr < 10)
                std::cout << "  y[" << i << "] exp=" << (int)goldenY[i]
                          << " got=" << (int)hostY[i]
                          << " fe=" << fp8_e4m3_to_float(goldenY[i])
                          << " fg=" << fp8_e4m3_to_float(hostY[i]) << std::endl;
            yErr++;
        }
    }
    for (int64_t i = 0; i < static_cast<int64_t>(M * numBlocks); ++i) {
        if (hostScale[i] != goldenScale[i]) {
            if (sErr < 10)
                std::cout << "  scale[" << i << "] exp=" << (int)goldenScale[i]
                          << " got=" << (int)hostScale[i] << std::endl;
            sErr++;
        }
    }

    // Allow up to 2 rounding errors: BF16 subnormal boundary can differ by
    // 1 ULP between CPU float_to_bf16 and Ascend hardware BF16 Mul.
    bool pass = (yErr <= 2 && sErr == 0);
    std::cout << "dynamic_mx_quant [M=" << M << ", K=" << K << "]: "
              << (pass ? "PASSED" : "FAILED")
              << " (y_err=" << yErr << " s_err=" << sErr << ")" << std::endl;
    return pass;
}

// 3D test runner (input [E, M, K], outputs y[E, M, K] + scale[E, M, S, 2])
static bool runTest3D(aclrtStream stm, const blade::CompileOptions &opts,
    int64_t E, int64_t M, int64_t K, bool refreshCtx) {
    using namespace blade;
    size_t numel = E * M * K;
    uint32_t numBlocks = (K + MX_BLOCK_SIZE - 1) / MX_BLOCK_SIZE;
    int64_t totalRows = E * M;

    std::vector<uint16_t> hostX(numel);
    for (size_t i = 0; i < numel; ++i) {
        float fv = std::sin(i * 0.03f) * 5.0f + (static_cast<int>(i) % 7 - 3) * 0.8f;
        hostX[i] = float_to_bf16(fv);
    }

    std::vector<uint8_t> goldenY(numel);
    std::vector<uint8_t> goldenScale(totalRows * numBlocks);
    goldenMxQuant(hostX, goldenY, goldenScale, totalRows, K);

    GraphBuilder gb;
    GraphTensor x = gb.tensor("x", {E, M, K}, DType::BF16).pool(MemoryPool::Recyclable);
    OpAttributes attrs;
    auto result = ops::dynamic_mx_quant_3d(attrs, x);
    OpGraph graph = gb.buildOpGraph();
    auto plan = LaunchPlanner().buildLaunchPlan<pk_runtime::callbacks::PrintCtx>(graph, opts);

    BufferManager<pk_runtime::callbacks::PrintCtx> buf(plan);
    buf.allocate();
    buf.copyToTensor("x", reinterpret_cast<const bfloat16 *>(hostX.data()));
    buf.bindOpHandles();
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        opts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), refreshCtx));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

    std::vector<uint8_t> hostY(numel);
    std::vector<uint8_t> hostScale(totalRows * numBlocks);
    buf.copyFromTensor(hostY.data(), result.outputs[0].id());
    buf.copyFromTensor(hostScale.data(), result.outputs[1].id());

    uint64_t yErr = 0, sErr = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(numel); ++i) {
        if (hostY[i] != goldenY[i]) {
            if (yErr < 10)
                std::cout << "  y[" << i << "] exp=" << (int)goldenY[i]
                          << " got=" << (int)hostY[i]
                          << " fe=" << fp8_e4m3_to_float(goldenY[i])
                          << " fg=" << fp8_e4m3_to_float(hostY[i]) << std::endl;
            yErr++;
        }
    }
    for (int64_t i = 0; i < static_cast<int64_t>(totalRows * numBlocks); ++i) {
        if (hostScale[i] != goldenScale[i]) {
            if (sErr < 10)
                std::cout << "  scale[" << i << "] exp=" << (int)goldenScale[i]
                          << " got=" << (int)hostScale[i] << std::endl;
            sErr++;
        }
    }

    bool pass = (yErr <= 2 && sErr == 0);
    std::cout << "dynamic_mx_quant_3d [E=" << E << ", M=" << M << ", K=" << K << "]: "
              << (pass ? "PASSED" : "FAILED")
              << " (y_err=" << yErr << " s_err=" << sErr << ")" << std::endl;
    return pass;
}

int main() {
    const char *devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;

    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    blade::CompileOptions opts;
    opts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";

    // 1. Self-check
    if (!runSelfCheck()) {
        std::cerr << "Self-check FAILED" << std::endl;
        return 1;
    }

    // 2. Operator tests
    struct TestShape { int64_t M, K; const char *name; };
    const TestShape shapes2D[] = {
        {69, 2048, "69x2048"},
        {69, 6144, "69x6144"},
        {69, 1536, "69x1536"},
    };

    struct TestShape3D { int64_t E, M, K; const char *name; };
    const TestShape3D shapes3D[] = {
        {69, 1, 6144, "69x1x6144"},
    };

    bool allPass = true;
    for (auto &sh : shapes2D) {
        std::cout << "\nTesting [2D " << sh.name << "]" << std::endl;
        allPass = allPass && runTest(stm, opts, sh.M, sh.K, true);
    }
    for (auto &sh : shapes3D) {
        std::cout << "\nTesting [3D " << sh.name << "]" << std::endl;
        allPass = allPass && runTest3D(stm, opts, sh.E, sh.M, sh.K, true);
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    std::cout << "\n" << (allPass ? "All tests PASSED" : "Some tests FAILED") << std::endl;
    return allPass ? 0 : 1;
}
