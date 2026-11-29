/**
 * dynamic_quant_v2 - Test entry
 *
 * Per-token dynamic quantization: BF16 to FP8_E4M3FN
 *
 * Symmetric:  scale = absmax / 448.0,  y = round(x / scale) to FP8
 * Asymmetric: scale = (max-min) / 896.0, offset = 448 - max/scale,
 *             y = round(x/scale + offset) to FP8
 */

#include "bfloat16.h"
#include "pk_launch.h"
using bfloat16 = op::bfloat16;

#include "print_callback/print_callback.h"
#include "register/register_dynamic_quant_v2.h"
#define FP8_CONVERSION_HOST
#include "../common/fp8_conversion.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>

// ---- Manual BF16 encode / decode --------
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
    if (lo > 0x8000 || (lo == 0x8000 && (raw & 1))) {
        raw++;
    }
    return raw;
}

// ============================================================================
// Self-check: verify BF16 and FP8 encode/decode roundtrip independently
// ============================================================================
static bool runSelfCheck() {
    std::cout << "=== Self-check: BF16 / FP8 roundtrip ===" << std::endl;
    bool pass = true;

    // -- BF16 --
    float bfInputs[] = {0.0f, 1.0f, -1.0f, 3.14f, -2.5f, 0.001f, 65504.0f};
    std::cout << "BF16:";
    for (float f : bfInputs) {
        uint16_t bf = float_to_bf16(f);
        float back = bf16_to_float(bf);
        float diff = std::fabs(f - back) / std::max(1.0f, std::fabs(f));
        std::cout << " " << f << "->0x" << std::hex << bf << std::dec
                  << "->" << back;
        if (diff > 0.01f) {
            std::cout << " FAIL";
            pass = false;
        }
    }
    std::cout << std::endl;

    // -- FP8 --
    float fp8Inputs[] = {0.0f, 1.0f, -1.0f, 2.5f, -2.5f, 448.0f, -448.0f, 0.125f, 0.001f, 300.0f, -300.0f};
    std::cout << "FP8:";
    for (float f : fp8Inputs) {
        uint8_t f8 = fp8::cpu_fp32_to_fp8_e4m3(f);
        float back = fp8::fp8_e4m3_to_float(f8);
        float diff = std::fabs(f - back) / std::max(1.0f, std::fabs(f));
        std::cout << " " << f << "->0x" << std::hex << (int)f8 << std::dec
                  << "->" << back;
        if (diff > 0.25f && !(f > 400.0f)) {
            std::cout << " FAIL";
            pass = false;
        } // FP8 has low precision
    }
    std::cout << std::endl;
    std::cout << (pass ? "Self-check PASSED" : "Self-check FAILED") << std::endl;
    return pass;
}

static void goldenAsym(const std::vector<uint16_t> &x,
    std::vector<float> &scale, std::vector<float> &offset,
    std::vector<uint8_t> &y, int64_t M, int64_t D) {
    for (int64_t m = 0; m < M; ++m) {
        float rmax = -1e10f, rmin = 1e10f;
        for (int64_t n = 0; n < D; ++n) {
            float v = bf16_to_float(x[m * D + n]);
            if (v > rmax)
                rmax = v;
            if (v < rmin)
                rmin = v;
        }
        float rng = rmax - rmin;
        float inv896 = 1.0f / 896.0f;
        float s = (rng > 0.0f) ? (rng * inv896) : 1.0f;
        float o = fp8::FP8_E4M3_MAX_VALUE - rmax / s;
        scale[m] = s;
        offset[m] = o;
        for (int64_t nn = 0; nn < D; ++nn) {
            float v = bf16_to_float(x[m * D + nn]);
            float q = v / s + o;
            y[m * D + nn] = fp8::cpu_fp32_to_fp8_e4m3(q);
        }
    }
}

static void goldenSym(const std::vector<uint16_t> &x,
    std::vector<float> &scale,
    std::vector<uint8_t> &y, int64_t M, int64_t D) {
    for (int64_t m = 0; m < M; ++m) {
        float amax = 0.0f;
        for (int64_t n = 0; n < D; ++n) {
            float v = std::fabs(bf16_to_float(x[m * D + n]));
            if (v > amax)
                amax = v;
        }
        float s = (amax > 0.0f) ? (amax * (1.0f / fp8::FP8_E4M3_MAX_VALUE)) : 1.0f;
        scale[m] = s;
        for (int64_t nn = 0; nn < D; ++nn) {
            float v = bf16_to_float(x[m * D + nn]);
            float q = v / s;
            y[m * D + nn] = fp8::cpu_fp32_to_fp8_e4m3(q);
        }
    }
}

// ============================================================================
// Test runner
// ============================================================================
static bool runTest(aclrtStream stm, const blade::CompileOptions &opts,
    bool isSym, int64_t M, int64_t D, bool refreshCtx) {
    using namespace blade;
    size_t numel = M * D;

    // Generate test data
    std::vector<uint16_t> hostX(numel);
    for (size_t i = 0; i < numel; ++i) {
        float fv = std::sin(i * 0.03f) * 5.0f + (static_cast<int>(i) % 7 - 3) * 0.8f;
        hostX[i] = float_to_bf16(fv);
    }
    // Golden
    std::vector<float> goldenScale(M), goldenOffset(M);
    std::vector<uint8_t> goldenY(numel);
    if (isSym) {
        goldenSym(hostX, goldenScale, goldenY, M, D);
        std::fill(goldenOffset.begin(), goldenOffset.end(), 0.0f);
    } else {
        goldenAsym(hostX, goldenScale, goldenOffset, goldenY, M, D);
    }

    // Build graph & launch
    GraphBuilder gb;
    GraphTensor x = gb.tensor("x", {M, D}, DType::BF16).pool(MemoryPool::Recyclable);
    OpAttributes attrs;
    attrs.items["is_symmetrical"] = static_cast<int64_t>(isSym ? 1 : 0);
    auto result = ops::dynamic_quant_v2(attrs, x);
    OpGraph graph = gb.buildOpGraph();
    auto plan = LaunchPlanner().buildLaunchPlan<pk_runtime::callbacks::PrintCtx>(graph, opts);

    BufferManager<pk_runtime::callbacks::PrintCtx> buf(plan);
    buf.allocate();
    buf.copyToTensor("x", reinterpret_cast<const bfloat16 *>(hostX.data()));
    buf.bindOpHandles();
    PK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(
                                    plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
                                    opts.mega_kernel_home + "/libprint_callback.so",
                                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), refreshCtx));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

    // Read outputs
    std::vector<uint8_t> hostY(numel);
    std::vector<float> hostScale(M), hostOffset(M);
    buf.copyFromTensor(hostY.data(), result.outputs[0].id());
    buf.copyFromTensor(hostScale.data(), result.outputs[1].id());
    buf.copyFromTensor(hostOffset.data(), result.outputs[2].id());

    // Compare FP8 y as raw uint8 (bit-exact)
    uint64_t yErr = 0, sErr = 0, zErr = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(numel); ++i) {
        if (hostY[i] != goldenY[i]) {
            if (yErr < 10) {
                float fGot = fp8::fp8_e4m3_to_float(hostY[i]);
                float fExp = fp8::fp8_e4m3_to_float(goldenY[i]);
                std::cout << "  y[" << i << "] exp=" << (int)goldenY[i]
                          << " got=" << (int)hostY[i]
                          << " fExp=" << fExp << " fGot=" << fGot << std::endl;
            }
            yErr++;
        }
    }
    for (int64_t m = 0; m < M; ++m) {
        if (hostScale[m] != goldenScale[m]) {
            if (sErr < 5)
                std::cout << "  scale[" << m << "] exp=" << goldenScale[m]
                          << " got=" << hostScale[m] << std::endl;
            sErr++;
        }
        if (hostOffset[m] != goldenOffset[m]) {
            if (zErr < 5)
                std::cout << "  offset[" << m << "] exp=" << goldenOffset[m]
                          << " got=" << hostOffset[m] << std::endl;
            zErr++;
        }
    }

    bool pass = (yErr == 0 && sErr == 0 && zErr == 0);
    const char *mode = isSym ? "SYM " : "ASYM";
    std::cout << "dynamic_quant_v2 " << mode << " [M=" << M << ", D=" << D << "]: "
              << (pass ? "PASSED" : "FAILED")
              << " (y_err=" << yErr << " s_err=" << sErr << " z_err=" << zErr << ")" << std::endl;
    return pass;
}

// ============================================================================
int main() {
    const char *devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;

    PK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    PK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    blade::CompileOptions opts;
    opts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";

    // 1. Self-check
    if (!runSelfCheck()) {
        std::cerr << "Self-check FAILED" << std::endl;
        return 1;
    }

    // 2. Operator tests
    struct TestShape {
        int64_t M;
        const char *name;
    };
    const TestShape shapes[] = {
        {8, "8x128"},
        {69, "69x128"},
        {256, "256x128"},
        {2208, "2208x128"},
    };
    constexpr int64_t D = 128;

    bool allPass = true;
    for (auto &sh : shapes) {
        std::cout << "\n--- Testing shape [" << sh.name << "] ---" << std::endl;
        std::cout << "[SYM]  M=" << sh.M << " D=" << D << std::endl;
        bool s = runTest(stm, opts, true, sh.M, D, true);
        std::cout << "[ASYM] M=" << sh.M << " D=" << D << std::endl;
        bool a = runTest(stm, opts, false, sh.M, D, true);
        allPass = allPass && s && a;
    }

    PK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    PK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    PK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    std::cout << "\n"
              << (allPass ? "All tests PASSED" : "Some tests FAILED") << std::endl;
    return allPass ? 0 : 1;
}
