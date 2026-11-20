// AscendC AddRMSNorm — torch wrapper implementation.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <tuple>

#include "add_rms_norm.h"
#include "add_rms_norm_tiling.h"
#include "runtime/runtime/rt.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace {

std::string get_kernel_binary_path()
{
    const char* artifact_home = std::getenv("MEGA_KERNEL_HOME");
    if (artifact_home != nullptr && artifact_home[0] != '\0') {
        const std::string candidate =
            std::string(artifact_home) +
            "/examples/operators/add_rms_norm/add_rms_norm.o";
        FILE* file = std::fopen(candidate.c_str(), "rb");
        if (file != nullptr) {
            std::fclose(file);
            return candidate;
        }
    }

    const char* ld_path = std::getenv("LD_LIBRARY_PATH");
    if (ld_path == nullptr || std::strlen(ld_path) == 0) {
        std::printf("[WARN] LD_LIBRARY_PATH not set\n");
        return "";
    }

    std::string copy(ld_path);
    size_t start = 0;
    while (start <= copy.size()) {
        const size_t separator = copy.find(':', start);
        std::string directory = separator == std::string::npos
                                    ? copy.substr(start)
                                    : copy.substr(start, separator - start);
        if (!directory.empty() && directory.back() != '/') {
            directory += '/';
        }
        const std::string candidate = directory + "add_rms_norm.o";
        FILE* file = std::fopen(candidate.c_str(), "rb");
        if (file != nullptr) {
            std::fclose(file);
            return candidate;
        }
        if (separator == std::string::npos) {
            break;
        }
        start = separator + 1;
    }

    std::printf("[ERROR] add_rms_norm.o not found in LD_LIBRARY_PATH: %s\n",
                ld_path);
    return "";
}

char* read_kernel_binary(const std::string& path, uint32_t* out_size)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::printf("[ERROR] Cannot open kernel binary: %s\n", path.c_str());
        return nullptr;
    }

    file.seekg(0, std::ios::end);
    const size_t size = file.tellg();
    file.seekg(0, std::ios::beg);

    char* buffer = new char[size];
    file.read(buffer, static_cast<std::streamsize>(size));
    *out_size = static_cast<uint32_t>(size);
    return buffer;
}

}  // namespace

extern "C" void launch_add_rms_norm_kernel(
    uint32_t block_dim, void* stream,
    uint64_t x1, uint64_t x2, uint64_t gamma, uint64_t y,
    uint64_t x, uint64_t rstd, uint64_t tiling_gm)
{
    static const std::string kernel_binary_path = get_kernel_binary_path();
    if (kernel_binary_path.empty()) {
        std::printf("[ERROR] Kernel binary not found, aborting launch\n");
        return;
    }

    uint32_t bin_size = 0;
    char* bin_data = read_kernel_binary(kernel_binary_path, &bin_size);
    if (bin_data == nullptr) {
        std::printf("[ERROR] Failed to read kernel binary\n");
        return;
    }

    rtDevBinary_t binary;
    binary.data = bin_data;
    binary.length = bin_size;
    binary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    binary.version = 0;

    void* bin_handle = nullptr;
    rtError_t rt_ret = rtDevBinaryRegister(&binary, &bin_handle);
    if (rt_ret != RT_ERROR_NONE) {
        std::printf("[ERROR] rtDevBinaryRegister failed: %d\n", rt_ret);
        delete[] bin_data;
        return;
    }

    rt_ret = rtFunctionRegister(
        bin_handle, "add_rms_norm", "add_rms_norm", (void*)"add_rms_norm", 0);
    if (rt_ret != RT_ERROR_NONE) {
        std::printf("[ERROR] rtFunctionRegister failed: %d\n", rt_ret);
        delete[] bin_data;
        return;
    }

    struct KernelArgs {
        void* x1;
        void* x2;
        void* gamma;
        void* y;
        void* x;
        void* rstd;
        void* tiling_gm;
    } args;
    args.x1 = reinterpret_cast<void*>(x1);
    args.x2 = reinterpret_cast<void*>(x2);
    args.gamma = reinterpret_cast<void*>(gamma);
    args.y = reinterpret_cast<void*>(y);
    args.x = reinterpret_cast<void*>(x);
    args.rstd = reinterpret_cast<void*>(rstd);
    args.tiling_gm = reinterpret_cast<void*>(tiling_gm);

    rtArgsEx_t args_info = {};
    args_info.args = &args;
    args_info.argsSize = sizeof(args);

    rtTaskCfgInfo_t config = {};
    config.localMemorySize = 192 * 1024;

    rt_ret = rtKernelLaunchWithFlagV2(
        (void*)"add_rms_norm", block_dim, &args_info, nullptr,
        stream, 0, &config);
    if (rt_ret != RT_ERROR_NONE) {
        std::printf("[ERROR] rtKernelLaunchWithFlagV2 failed: %d\n", rt_ret);
    }

    delete[] bin_data;
}

namespace {

// constexpr uint32_t UB_FACTOR_B16 = 12288;
// constexpr uint32_t UB_FACTOR_B32 = 10240;
// constexpr uint32_t DTYPE_KEY_FP16 = 1;
// constexpr uint32_t DTYPE_KEY_FP32 = 2;
// constexpr uint32_t DTYPE_KEY_BF16 = 3;
// constexpr uint32_t DTYPE_KEY_WEIGHT = 10;
constexpr uint32_t DEFAULT_BLOCK_FACTOR = 16;

uint32_t dtype_key(at::ScalarType st)
{
    switch (st) {
        case at::kHalf:      return DTYPE_KEY_FP16;
        case at::kFloat:     return DTYPE_KEY_FP32;
        case at::kBFloat16:  return DTYPE_KEY_BF16;
        default:             return DTYPE_KEY_FP16;
    }
}

void compute_tiling_impl(const at::Tensor& x1, const at::Tensor& x2,
                         const at::Tensor& gamma, double epsilon,
                         AddRmsNormForwardTilingData& t)
{
    int64_t numRow = 1;
    for (int64_t i = 0; i < x1.dim() - 1; ++i) {
        numRow *= x1.size(i);
    }
    t.numRow = static_cast<uint32_t>(numRow);
    t.numCol = static_cast<uint32_t>(gamma.size(-1));

    auto st = x1.scalar_type();
    uint32_t dk = dtype_key(st);
    t.ubFactor = (dk == DTYPE_KEY_FP32) ? UB_FACTOR_B32 : UB_FACTOR_B16;
    t.epsilon = static_cast<float>(epsilon);
    t.avgFactor = (t.numCol == 0) ? 0.0f : 1.0f / t.numCol;

    uint32_t blockFactor = DEFAULT_BLOCK_FACTOR;
    if (blockFactor > t.numRow) blockFactor = t.numRow;
    if (blockFactor == 0) blockFactor = 1;
    t.blockFactor = blockFactor;
    t.rowFactor = 64;

    uint32_t splitD = (t.numCol > t.ubFactor) ? 1u : 0u;
    t.tilingkey = dk * DTYPE_KEY_WEIGHT + splitD;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
launch(const at::Tensor& x1, const at::Tensor& x2,
       const at::Tensor& gamma, AddRmsNormForwardTilingData& host_tiling)
{
    auto y = at::empty_like(x1);
    auto x = at::empty_like(x1);
    auto rstd = at::empty({static_cast<int64_t>(host_tiling.numRow), 1},
                          x1.options().dtype(at::kFloat));

    auto npu_tiling = at::empty(
        {static_cast<int64_t>(sizeof(AddRmsNormForwardTilingData))}, c10::kByte);
    std::memcpy(npu_tiling.data_ptr(), &host_tiling, sizeof(AddRmsNormForwardTilingData));
    npu_tiling = npu_tiling.to(x1.device());

    uint32_t totalTiles = (host_tiling.numRow + host_tiling.blockFactor - 1)
                          / host_tiling.blockFactor;
    uint32_t block_dim = std::min(totalTiles, 32u);
    if (block_dim == 0) block_dim = 1;

    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_add_rms_norm_kernel(
        block_dim, stream,
        reinterpret_cast<uint64_t>(x1.data_ptr()),
        reinterpret_cast<uint64_t>(x2.data_ptr()),
        reinterpret_cast<uint64_t>(gamma.data_ptr()),
        reinterpret_cast<uint64_t>(y.data_ptr()),
        reinterpret_cast<uint64_t>(x.data_ptr()),
        reinterpret_cast<uint64_t>(rstd.data_ptr()),
        reinterpret_cast<uint64_t>(npu_tiling.data_ptr()));

    return std::make_tuple(y, x, rstd);
}

}  // namespace

namespace ascendc_ops {

std::tuple<at::Tensor, at::Tensor, at::Tensor>
add_rms_norm(const at::Tensor& x1, const at::Tensor& x2,
             const at::Tensor& gamma, double epsilon)
{
    TORCH_CHECK(x1.device().is_privateuseone(),
        "add_rms_norm requires NPU device");
    TORCH_CHECK(x2.device().is_privateuseone(),
        "add_rms_norm x2 requires NPU device");
    TORCH_CHECK(gamma.device().is_privateuseone(),
        "add_rms_norm gamma requires NPU device");
    TORCH_CHECK(x1.dim() >= 1 && gamma.dim() == 1,
        "add_rms_norm: x1 must have >=1 dims, gamma must be 1-D");
    TORCH_CHECK(x1.sizes() == x2.sizes(),
        "add_rms_norm: x1 and x2 must have same shape");
    TORCH_CHECK(x1.size(-1) == gamma.size(-1),
        "add_rms_norm: x1.size(-1) != gamma.size(-1)");

    AddRmsNormForwardTilingData host_tiling;
    compute_tiling_impl(x1, x2, gamma, epsilon, host_tiling);
    return launch(x1, x2, gamma, host_tiling);
}

at::Tensor add_rms_norm_tiling(const at::Tensor& x1, const at::Tensor& x2,
                               const at::Tensor& gamma, double epsilon)
{
    TORCH_CHECK(x1.dim() >= 1 && gamma.dim() == 1,
        "add_rms_norm_tiling: x1 must have >=1 dims, gamma must be 1-D");
    TORCH_CHECK(x1.sizes() == x2.sizes(),
        "add_rms_norm_tiling: x1 and x2 must have same shape");
    TORCH_CHECK(x1.size(-1) == gamma.size(-1),
        "add_rms_norm_tiling: x1.size(-1) != gamma.size(-1)");

    AddRmsNormForwardTilingData host_tiling;
    compute_tiling_impl(x1, x2, gamma, epsilon, host_tiling);

    auto cpu_tiling = at::empty(
        {static_cast<int64_t>(sizeof(AddRmsNormForwardTilingData))},
        c10::kByte);
    std::memcpy(cpu_tiling.data_ptr(), &host_tiling, sizeof(host_tiling));

    return cpu_tiling;
}

namespace meta {

std::tuple<at::Tensor, at::Tensor, at::Tensor>
add_rms_norm_meta(const at::Tensor& x1, const at::Tensor& x2,
                  const at::Tensor& gamma, double /*epsilon*/)
{
    auto rstd = at::empty({x1.size(0), 1}, x1.options().dtype(at::kFloat));
    return std::make_tuple(at::empty_like(x1), at::empty_like(x1), rstd);
}

}  // namespace meta
}  // namespace ascendc_ops
