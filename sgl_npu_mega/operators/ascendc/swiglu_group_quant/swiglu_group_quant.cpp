#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
using namespace std;
#include "register_swiglu_group_quant.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>
#include <random>
#include <cstdio>
#include <fstream>
#include "fp8.h"
#define FP8_CONVERSION_HOST
#include "../common/fp8_conversion.h"
using fp8_e4m3fn_t = fp8_e4m3;
using fp8_e8m0_t = fp8_e8m0;

template <class T>
void read_file(const std::string &filePath, std::vector<T> &out) {
    std::ifstream file(filePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "错误：无法打开二进制文件 " << filePath << std::endl;
    }    
    std::streamsize fileSize = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<float> buf(out.size());
    file.read(reinterpret_cast<char*>(buf.data()), fileSize);
    for (uint32_t i = 0; i < out.size(); ++i) {
        out[i] = (T)buf[i];
    }
}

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

// NaN matches NaN, and infinities match only when the sign is the same.
// A finite value does not match NaN or Inf.
bool values_match(float got, float exp, float tol) {
    if (std::isnan(got) && std::isnan(exp)) {
        return true;
    }
    if (std::isinf(got) && std::isinf(exp) && std::signbit(got) == std::signbit(exp)) {
        return true;
    }
    if (!std::isfinite(got) || !std::isfinite(exp)) {
        return false;
    }
    return std::fabs(got - exp) <= tol;
}

// float8_e4m3fn -> float
// 1 sign, 4 exponent, 3 mantissa, bias=7, NaN=0b11111111 (所有e和m全1)
float fp8_e4m3_to_float(fp8_e4m3fn_t v) {
    uint8_t bits = (uint8_t)v;
    uint8_t sign = (bits >> 7) & 0x1;
    uint8_t exponent = (bits >> 3) & 0xF;  // 4 bits
    uint8_t mantissa = bits & 0x7;          // 3 bits

    if (exponent == 0) {
        // 0 或 subnormal
        if (mantissa == 0) return 0.0f;
        // subnormal: exponent = -6
        float val = (float)mantissa / 8.0f * powf(2.0f, -6.0f);
        return sign ? -val : val;
    }
    if (exponent == 0xF) {
        // NaN 或 Inf (e4m3fn: 只有全1是 NaN)
        return NAN;
    }
    // normal: bias=7
    float val = (1.0f + (float)mantissa / 8.0f) * powf(2.0f, (int)exponent - 7);
    return sign ? -val : val;
}

// float8_e8m0fnu -> float
// 8 exponent, 0 mantissa, unsigned, bias=127, 0x00=0, NaN=无
float fp8_e8m0_to_float(fp8_e8m0_t v) {
    uint8_t bits = (uint8_t)v;
    if (bits == 0) return 0.0f;
    // 2^(bits - 127), bias=127
    return ldexpf(1.0f, (int)bits - 127);  // ldexp 比 powf 快且精确
}


int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;
    int64_t row = 1;
    int64_t col = 512;
    int64_t hasWeight = 0;
    int64_t ubSize = 253952;
    int64_t quantMode = 1;
    int64_t coreNum = 1;
    double clampLimit = 0.0;
    int64_t numGroups = 1;  // single expert for test
    GraphTensor x = gb.tensor("x", {row, col}, DType::BF16).pool(MemoryPool::Recyclable);
    // groupList: cumsum of per-expert row counts. Single expert with all rows.
    GraphTensor groupList = gb.tensor("groupList", {numGroups}, DType::I64);
    // expert_depend: dummy dependency signal from previous op.
    GraphTensor expertDepend = gb.tensor("expert_depend", {numGroups}, DType::I64);

    OpAttributes attrs;
    attrs.items["hasWeight"] = static_cast<int64_t>(hasWeight);
    attrs.items["ubSize"] = static_cast<int64_t>(ubSize);
    attrs.items["quantMode"] = static_cast<int64_t>(quantMode);
    attrs.items["coreNum"] = static_cast<int64_t>(coreNum);
    attrs.items["clampLimit"] = static_cast<double>(clampLimit);

    auto op_result = ops::swiglu_group_quant(attrs, x, groupList, expertDepend);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    size_t x_size = row * col;
    size_t y_size = row * col / 2;
    size_t y_scale_size = row * 4 * 2;
    size_t y_origin_size = row * col / 2;

    std::vector<bfloat16> hostX(x_size);
    std::vector<fp8_e4m3fn_t> hostY(y_size);
    std::vector<fp8_e8m0_t> hostYScale(y_scale_size);
    std::vector<bfloat16> hostYOrigin(y_origin_size);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (size_t i = 0; i < x_size; ++i) {
        hostX[i] = bfloat16(dist(rng));
    }

    std::vector<fp8_e4m3fn_t> hostYGolden(y_size);
    std::vector<fp8_e8m0_t> hostYScaleGolden(y_scale_size);
    std::vector<bfloat16> hostYOriginGolden(y_origin_size);

    // CPU Golden: SwiGLU (silu(x0) * x1) -> BF16 yOrigin -> OCP MXFP8 (E4M3 + E8M0)
    const int64_t D = col / 2;
    const int64_t blockSize = 32;
    const int64_t numScaleBlocks = D / blockSize;
    for (int64_t r = 0; r < row; ++r) {
        for (int64_t d = 0; d < D; ++d) {
            float x0 = static_cast<float>(hostX[r * col + d]);
            float x1 = static_cast<float>(hostX[r * col + D + d]);
            float silu = x0 / (1.0f + std::exp(-x0));
            hostYOriginGolden[r * D + d] = bfloat16(silu * x1);
        }

        for (int64_t blk = 0; blk < numScaleBlocks; ++blk) {
            uint16_t maxExp = 0;
            for (int64_t k = 0; k < blockSize; ++k) {
                uint16_t bits = 0;
                bfloat16 val = hostYOriginGolden[r * D + blk * blockSize + k];
                std::memcpy(&bits, &val, sizeof(uint16_t));
                uint16_t expBits = bits & 0x7F80;
                if (expBits > maxExp) {
                    maxExp = expBits;
                }
            }

            uint8_t e8m0 = 0;
            float invScale = 0.0f;
            if (maxExp > 0) {
                constexpr uint16_t kLowerBoundMaxExp = 0x0400; // 8 << 7 (E4M3 max normal exp = 8)
                uint16_t clampedMaxExp = std::max(maxExp, kLowerBoundMaxExp);
                uint16_t sharedExp = clampedMaxExp - kLowerBoundMaxExp;
                e8m0 = static_cast<uint8_t>(sharedExp >> 7);
                invScale = std::ldexp(1.0f, 127 - static_cast<int>(e8m0));
            }
            hostYScaleGolden[r * numScaleBlocks + blk] = fp8_e8m0_t(e8m0);

            for (int64_t k = 0; k < blockSize; ++k) {
                float originVal = static_cast<float>(hostYOriginGolden[r * D + blk * blockSize + k]);
                uint8_t q = fp8::cpu_fp32_to_fp8_e4m3(originVal * invScale);
                hostYGolden[r * D + blk * blockSize + k] = fp8_e4m3fn_t(q);
            }
        }
    }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    // Set groupList: single expert covering all rows (cumsum = [row])
    std::vector<int64_t> hostGroupList = {row};
    bufferManager.copyToTensor("groupList", hostGroupList.data());
    // Set expert_depend: dummy signal (all ones)
    std::vector<int64_t> hostExpertDepend = {1};
    bufferManager.copyToTensor("expert_depend", hostExpertDepend.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    1, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());

    aclrtSynchronizeStream(stm);

    int y = op_result.output(0).id();
    int y_scale = op_result.output(1).id();
    int y_origin = op_result.output(2).id();

    std::cout << "y=" << y << " y_scale=" << y_scale << std::endl;
    bufferManager.copyFromTensor(hostY.data(), y);
    bufferManager.copyFromTensor(hostYScale.data(), y_scale);
    bufferManager.copyFromTensor(hostYOrigin.data(), y_origin);

    std::cout << "=== SwigluGroupQuant Test Results ===" << std::endl;
    std::cout << "hostY.size=" << hostY.size() << " hostYScale.size=" << hostYScale.size() << std::endl;
    std::cout << "hostYGolden.size=" << hostYGolden.size() << " hostYScaleGolden.size=" << hostYScaleGolden.size() << std::endl;

    int err_cnt = 0;
    int total_err_cnt = 0;
    for (uint32_t i = 0; i < hostY.size(); ++i) {
        uint32_t blk = i / 32;
        float got = fp8_e4m3_to_float(hostY[i]) * fp8_e8m0_to_float(hostYScale[blk]);
        float exp = fp8_e4m3_to_float(hostYGolden[i]) * fp8_e8m0_to_float(hostYScaleGolden[blk]);
        float tol = 1e-2f + 0.125f * std::fabs(exp);
        if (!values_match(got, exp, tol)) {
            if (err_cnt < 10) {
                std::cout << "y err: " << i << ", got=" << got << " exp=" << exp << std::endl;
            }
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "y Successed" << std::endl;
    }
    else{
        std::cout << "The value is " << (float)hostY[0] << std::endl;
        std::cout << "Total error count is " << err_cnt << std::endl;
    }
    total_err_cnt += err_cnt;

    err_cnt = 0;
    for(uint32_t i = 0; i < hostYScale.size(); ++i){
        int gotScale = static_cast<int>(static_cast<uint8_t>(hostYScale[i]));
        int expScale = static_cast<int>(static_cast<uint8_t>(hostYScaleGolden[i]));
        if(std::abs(gotScale - expScale) > 1) {
            if(err_cnt<10) {
            std::cout << "scale err: " << i << ", " << gotScale << ", " << expScale << std::endl;
            }
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "y scale Successed" << std::endl;
    }
    else{
        std::cout << "The value is " << (float)hostYScale[0] << std::endl;
        std::cout << "Total error count is " << err_cnt << std::endl;
    }

    total_err_cnt += err_cnt;
    err_cnt = 0;
    for(uint32_t i = 0; i < hostYOrigin.size(); ++i){
        float got = static_cast<float>(hostYOrigin[i]);
        float exp = static_cast<float>(hostYOriginGolden[i]);
        float tol = 1e-2f + 1e-2f * std::fabs(exp);
        if (!values_match(got, exp, tol)) {
            if(err_cnt < 10) {
                std::cout << "yOrigin err: " << i << ", "
                          << got << ", " << exp
                          << std::endl;
            }
            err_cnt++;
        }
    }
    if(!err_cnt){
        std::cout << "y origin Successed" << std::endl;
    }
    else{
        std::cout << "y origin total error count is " << err_cnt << std::endl;
    }
    total_err_cnt += err_cnt;
    if (total_err_cnt == 0) {
        std::cout << "swiglu_group_quant PASSED!" << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (total_err_cnt) ? 1 : 0;
}
