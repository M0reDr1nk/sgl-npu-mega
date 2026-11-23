// AscendC matmul — torch wrapper implementation.
// Supports n-D A by deriving M = prod(A.shape[:-1]).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>

#include "matmul_tiling.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
// #include "toolchain/prof_api.h"
#include "runtime/runtime/rt.h"

#ifndef GM_ADDR
#define GM_ADDR void*
#endif

// ── Kernel binary path ──────────────────────────────────────────────────────
// The .o file is produced by ccec (--cce-aicore-only).  It is normally placed
// under the directory pointed to by LD_LIBRARY_PATH (e.g. …/mega_triton/lib).
static std::string get_kernel_binary_path() {
    const char* ld_path = getenv("LD_LIBRARY_PATH");
    if (!ld_path || strlen(ld_path) == 0) {
        printf("[WARN] LD_LIBRARY_PATH not set\n");
        return "";
    }
    
    std::string copy(ld_path);
    size_t start = 0;
    while (start <= copy.size()) {
        size_t sep = copy.find(':', start);
        std::string dir = (sep == std::string::npos)
                              ? copy.substr(start)
                              : copy.substr(start, sep - start);
        if (!dir.empty() && dir.back() != '/') dir += '/';
        std::string candidate = dir + "matmul.o";
        
        // 使用 fopen 检查文件是否存在
        FILE* f = fopen(candidate.c_str(), "rb");
        if (f) {
            fclose(f);
            printf("[INFO] Found matmul.o at: %s\n", candidate.c_str());
            return candidate;
        }
        start = (sep == std::string::npos) ? copy.size() : sep + 1;
    }
    
    printf("[ERROR] matmul.o not found in LD_LIBRARY_PATH: %s\n", ld_path);
    return "";
}

// ───────────────────────────────────────────────────────────────
// 读取 .o 文件（接收路径作为参数）
// ───────────────────────────────────────────────────────────────
static char* read_kernel_binary(const std::string& path, uint32_t* out_size) {
    // 使用传入的 path 参数，而不是全局变量
    std::ifstream fstr(path, std::ios::binary);
    if (!fstr) {
        printf("[ERROR] Cannot open kernel binary: %s\n", path.c_str());
        return nullptr;
    }
    
    fstr.seekg(0, std::ios::end);
    size_t size = fstr.tellg();
    fstr.seekg(0, std::ios::beg);
    
    char* buffer = new char[size];
    if (!buffer) {
        printf("[ERROR] Cannot malloc buffer for kernel binary\n");
        return nullptr;
    }
    
    fstr.read(buffer, static_cast<std::streamsize>(size));
    *out_size = static_cast<uint32_t>(size);
    fstr.close();
    
    return buffer;
}
// ───────────────────────────────────────────────────────────────
// Launch Kernel（对外接口）
// ───────────────────────────────────────────────────────────────
extern "C" void launch_matmul_kernel_w4a8(
    uint32_t block_dim, void* stream,
    uint64_t A, uint64_t B, uint64_t C, uint64_t tiling_gm)
{
    // 静态局部变量：第一次调用时才初始化
    static std::string kernel_binary_path = get_kernel_binary_path();
    
    if (kernel_binary_path.empty()) {
        printf("[ERROR] Kernel binary not found, aborting launch\n");
        return;
    }
    
    // 读取二进制（传入路径）
    uint32_t bin_size = 0;
    char* bin_data = read_kernel_binary(kernel_binary_path, &bin_size);
    if (!bin_data) {
        printf("[ERROR] Failed to read kernel binary\n");
        return;
    }
    
    // 注册 binary
    rtDevBinary_t binary;
    binary.data = bin_data;
    binary.length = bin_size;
    binary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    binary.version = 0;
    
    void* bin_handle = nullptr;
    rtError_t rtRet = rtDevBinaryRegister(&binary, &bin_handle);
    if (rtRet != RT_ERROR_NONE) {
        printf("[ERROR] rtDevBinaryRegister failed: %d\n", rtRet);
        delete[] bin_data;
        return;
    }
    
    // 注册 kernel 函数
    rtRet = rtFunctionRegister(bin_handle, "matmul", "matmul", (void*)"matmul", 0);
    if (rtRet != RT_ERROR_NONE) {
        printf("[ERROR] rtFunctionRegister failed: %d\n", rtRet);
        delete[] bin_data;
        return;
    }
    printf("[INFO] rtFunctionRegister Success: matmul\n");
    
    // 准备参数
    struct KernelArgs {
        void* A;
        void* B;
        void* C;
        void* tiling_gm;
    } args;
    args.A = reinterpret_cast<void*>(A);
    args.B = reinterpret_cast<void*>(B);
    args.C = reinterpret_cast<void*>(C);
    args.tiling_gm = reinterpret_cast<void*>(tiling_gm);
    
    rtArgsEx_t argsInfo = {};
    argsInfo.args = &args;
    argsInfo.argsSize = sizeof(args);
    
    rtTaskCfgInfo_t cfgInfo = {};
    cfgInfo.localMemorySize = 192 * 1024;
    
    // Launch kernel
    rtRet = rtKernelLaunchWithFlagV2(
        (void*)"matmul",
        block_dim,
        &argsInfo,
        nullptr,
        stream,
        0,
        &cfgInfo);
    
    if (rtRet != RT_ERROR_NONE) {
        printf("[ERROR] rtKernelLaunchWithFlagV2 failed: %d\n", rtRet);
    }
    
    delete[] bin_data;
}

namespace {

/// Compute M = total elements of A / last dim (i.e. product of all dims except the last).
int64_t flatten_batch_dims(const at::Tensor& A) {
    return A.numel() / A.size(-1);
}

/// Build output shape: copy all batch dims from A, replace last dim with N.
at::Tensor make_output(const at::Tensor& A, int64_t N) {
    auto shape = A.sizes().vec();
    shape.back() = N;
    return at::empty(shape, A.options());
}

void compute_tiling_impl(const at::Tensor& A, const at::Tensor& B,
                         MatmulTilingData& t)
{
    t.M = static_cast<uint64_t>(flatten_batch_dims(A));
    t.N = static_cast<uint64_t>(B.size(0));
    t.K = static_cast<uint64_t>(A.size(-1));

    // Default tile sizes matching the general L1TileShape (128×256).
    t.TM = 128;
    t.TN = 256;

    if (t.TM > t.M) t.TM = t.M;
    if (t.TN > t.N) t.TN = t.N;
}

at::Tensor launch(const at::Tensor& A, const at::Tensor& B,
                  MatmulTilingData& host_tiling)
{
    auto M = static_cast<int64_t>(host_tiling.M);
    auto N = static_cast<int64_t>(host_tiling.N);
    auto C = make_output(A, N);

    auto npu_tiling = at::empty(
        {static_cast<int64_t>(sizeof(MatmulTilingData))}, c10::kByte);
    std::memcpy(npu_tiling.data_ptr(), &host_tiling, sizeof(MatmulTilingData));
    npu_tiling = npu_tiling.to(A.device());

    uint16_t numRows    = static_cast<uint16_t>((host_tiling.M + host_tiling.TM - 1) / host_tiling.TM);
    uint16_t numCols    = static_cast<uint16_t>((host_tiling.N + host_tiling.TN - 1) / host_tiling.TN);
    uint32_t totalTiles = numRows * numCols;
    uint32_t block_dim  = std::min(totalTiles, 32u);
    if (block_dim == 0) block_dim = 1;

    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_matmul_kernel_w4a8(
        block_dim, stream,
        reinterpret_cast<uint64_t>(A.data_ptr()),
        reinterpret_cast<uint64_t>(B.data_ptr()),
        reinterpret_cast<uint64_t>(C.data_ptr()),
        reinterpret_cast<uint64_t>(npu_tiling.data_ptr()));

    return C;
}

}  // namespace

namespace ascendc_ops {

at::Tensor matmul_w4a8(const at::Tensor& A, const at::Tensor& B)
{
    TORCH_CHECK(A.device().is_privateuseone(),
        "matmul requires NPU device");
    TORCH_CHECK(B.device().is_privateuseone(),
        "matmul B requires NPU device");
    TORCH_CHECK(A.dim() >= 1 && B.dim() == 2,
        "matmul requires A: n-D (..., K), B: 2-D (N, K)");
    TORCH_CHECK(A.size(-1) == B.size(1),
        "matmul inner dim mismatch: A.size(-1)=", A.size(-1),
        " vs B.size(1)=", B.size(1));

    MatmulTilingData host_tiling;
    compute_tiling_impl(A, B, host_tiling);
    return launch(A, B, host_tiling);
}

at::Tensor matmul_w4a8_tiling(const at::Tensor& A, const at::Tensor& B)
{
    TORCH_CHECK(A.dim() >= 1 && B.dim() == 2,
        "matmul requires A: n-D (..., K), B: 2-D (N, K)");

    MatmulTilingData host_tiling;
    compute_tiling_impl(A, B, host_tiling);

    auto cpu_tiling = at::empty(
        {static_cast<int64_t>(sizeof(MatmulTilingData))},
        c10::kByte);
    std::memcpy(cpu_tiling.data_ptr(), &host_tiling, sizeof(host_tiling));

    return cpu_tiling;
}

namespace meta {

at::Tensor matmul_w4a8_meta(const at::Tensor& A, const at::Tensor& B)
{
    auto M = flatten_batch_dims(A);
    auto N = B.size(0);
    return at::empty({M, N}, A.options());
}

}  // namespace meta
}  // namespace ascendc_ops
