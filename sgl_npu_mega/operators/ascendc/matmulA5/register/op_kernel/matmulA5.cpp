#include "pk_kernel_args.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "tla/layout.hpp"

#include "matmulA5.h"

using namespace Catlass;
using namespace tla;

template<typename LayoutTagB>
struct L1ConfigN16K256 {
    static constexpr uint32_t TN = 16;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN16K1024 {
    static constexpr uint32_t TN = 16;
    static constexpr uint32_t TK = 1024;
    static constexpr uint32_t L0K = 512;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN16K2048 {
    static constexpr uint32_t TN = 16;
    static constexpr uint32_t TK = 2048;
    static constexpr uint32_t L0K = 512;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN16K3072 {
    static constexpr uint32_t TN = 16;
    static constexpr uint32_t TK = 3072;
    static constexpr uint32_t L0K = 512;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN32K256 {
    static constexpr uint32_t TN = 32;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN32K1024 {
    static constexpr uint32_t TN = 32;
    static constexpr uint32_t TK = 1024;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN32K2048 {
    static constexpr uint32_t TN = 32;
    static constexpr uint32_t TK = 2048;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN64 {
    static constexpr uint32_t TN = 64;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 64;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN128 {
    static constexpr uint32_t TN = 128;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 64;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};
template<typename LayoutTagB>
struct L1ConfigN192K512 {
    static constexpr uint32_t TN = 192;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 64;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN192K256 {
    static constexpr uint32_t TN = 192;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 64;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN256 {
    static constexpr uint32_t TN = 256;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 64;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN304 {
    static constexpr uint32_t TN = 304;
    static constexpr uint32_t TK = 384;
    static constexpr uint32_t L0K = 48;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN320 {
    static constexpr uint32_t TN = 320;
    static constexpr uint32_t TK = 384;
    static constexpr uint32_t L0K = 48;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigN608 {
    static constexpr uint32_t TN = 608;
    static constexpr uint32_t TK = 128;
    static constexpr uint32_t L0K = 16;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigBalanced {
    static constexpr uint32_t TN = 128;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    // M-tile must be 16 like every other config: the host tiling derives its
    // tile grid from TM/TN, and the kernel block grid must stay identical,
    // so the M-tile has to match the TM the register side is allowed to pick.
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};


// Block scheduler with a pure row-major taskIdx -> (mIdx, nIdx) mapping.
//
// The megakernel Regular tiling assigns tile t to the row-major output region
// t (tile t covers rows [t / gridN * TM, ...) and columns [t % gridN * TN, ...)),
// and exact tile dependencies are derived from that mapping. The kernel must
// therefore enumerate its blocks in the same row-major order.
// GemmIdentityBlockSwizzle<3, 1> reverses mIdx inside odd tile blocks whenever
// gridM >= 2, which breaks that contract for M > 16 (prefill) and makes exact
// dependency consumers (add_rms_norm / fused_all_reduce / moe_finalize...)
// wait on the wrong producer tiles.
struct RowMajorBlockScheduler {
    GemmCoord problemShape;
    MatrixCoord tileMN;
    MatrixCoord loopsMN;

    CATLASS_DEVICE
    RowMajorBlockScheduler()
    {}

    CATLASS_DEVICE
    RowMajorBlockScheduler(GemmCoord const& problemShape_, MatrixCoord tileMN_)
        : problemShape(problemShape_), tileMN(tileMN_)
    {
        loopsMN = CeilDiv(MatrixCoord(problemShape.GetCoordMN()), tileMN);
    }

    CATLASS_DEVICE
    uint32_t GetCoreLoops() const
    {
        return loopsMN.row() * loopsMN.column();
    }

    CATLASS_DEVICE
    GemmCoord GetBlockCoord(uint32_t taskIdx) const
    {
        uint32_t mIdx = taskIdx / loopsMN.column();
        uint32_t nIdx = taskIdx % loopsMN.column();
        return GemmCoord{mIdx, nIdx, 0};
    }

    CATLASS_DEVICE
    GemmCoord GetActualBlockShape(GemmCoord blockCoord) const
    {
        uint32_t mActual =
            (blockCoord.m() == (loopsMN.row() - 1)) ? (problemShape.m() - blockCoord.m() * tileMN.row()) : tileMN.row();
        uint32_t nActual = (blockCoord.n() == (loopsMN.column() - 1)) ?
                               (problemShape.n() - blockCoord.n() * tileMN.column()) :
                               tileMN.column();
        uint32_t kActual = problemShape.k();
        return GemmCoord{mActual, nActual, kActual};
    }
};

template<typename LayoutTagB, typename L1Config, class ElementA, class ElementB, class ElementC>
__aicore__ inline void tiled_matmul_impl(
    __gm__ uint8_t* ios,
    __gm__ uint8_t* args,
    uint16_t tId,
    uint16_t tCnt,
    const pk_runtime::NativeSystemArgs *sysArgs
){
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *deviceA = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *deviceB = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *deviceC = (__gm__ uint8_t*)(ios_ptr[2]);

    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);

    GemmCoord problemShape{m, n, k};

    using ElementBias = void;
    using ElementBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;

    using LayoutTagA = layout::RowMajor;
    using LayoutTagC = layout::RowMajor;
    
    LayoutTagA tagA = LayoutTagA::template MakeLayout<ElementA>(m, k);
    LayoutTagB tagB = LayoutTagB::template MakeLayout<ElementB>(k, n);
    LayoutTagC tagC = LayoutTagC::template MakeLayout<ElementC>(m, n);

    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    constexpr bool useHF32 = false;
    constexpr bool enableL1Resident = false;
    constexpr uint32_t l0CStages = 1;
    constexpr uint32_t l1AStages = 2;
    constexpr uint32_t l1BStages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    
    using DispatchPolicy = Gemm::MmadPingpong<
        ArchTag, enableUnitFlag, useHF32, l0CStages, enableL1Resident, 
        l1AStages, l1BStages, l0AStages, l0BStages>;

    using L1TileShape = typename L1Config::L1TileShape;
    using L0TileShape = typename L1Config::L0TileShape;

    auto layoutA = tla::MakeLayout<ElementA, LayoutTagA>(m, k);
    auto layoutB = tla::MakeLayout<ElementB, LayoutTagB>(k, n);
    auto layoutC = tla::MakeLayout<ElementC, LayoutTagC>(m, n);

    using TileCopy = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC, ElementBias>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, ElementBias, TileCopy>;
    using BlockEpilogue = void;

    using BlockScheduler = RowMajorBlockScheduler;

    using MatmulKernel = Gemm::Kernel::BasicMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;
    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Params params{
        problemShape,
        (uint32_t)tId, (uint32_t)tCnt,
        deviceA, layoutA,
        deviceB, layoutB,
        deviceC, layoutC
    };

    MatmulKernel matmulOp;
    pk_runtime::OperatorWait(sysArgs);
    matmulOp(params);
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmulA5_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    tiled_matmul_impl<layout::RowMajor, L1ConfigBalanced<layout::RowMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
}

extern "C" __global__ __aicore__ void tiled_matmulA5(){
    __gm__ uint8_t* null_ptr = nullptr;
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        tiled_matmulA5_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
    }
}


//入口函数

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmul_columnmajorA5_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);
    uint32_t tm = (uint32_t)(args_ptr[3]);
    uint32_t tn = (uint32_t)(args_ptr[4]);
    
    if (tn == 16) {
        if (k <= 256) {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigN16K256<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 3072 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN16K3072<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 2048 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN16K2048<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 1024 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN16K1024<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN16K1024<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 32) {
        if (k <= 256) {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigN32K256<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 2048 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN32K2048<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 1024 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN32K1024<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN32K1024<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 64) {
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigN64<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
    } else if (tn == 128) {
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigN128<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
    } else if (tn == 192) {
        if (k <= 256) {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigN192K256<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 512 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN192K512<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 256 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN192K256<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN192K512<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 256) {
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigN256<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
    } else if (tn == 320) {
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigN320<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
    } else if (tn == 608) {
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigN608<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
    } else if (tn < 16) {
        // N < 16 (TN was clamped by N): every M-tile-16 config yields a single
        // N block, so the kernel grid still matches the host tile grid.
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigN128<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt, sysArgs);
    } else {
        // Divisibility-based fallbacks (tn % 608 == 0, tn % 320 == 0, ...)
        // silently selected a config whose TN != host tn. That desynchronized
        // the kernel block grid from the host tile grid and broke exact tile
        // dependencies. The register-side TN clamp now keeps tn within the
        // exact-match set, so tn >= 16 here is unsupported.
        ascendc_assert(tn!=tn, "[tiled_matmul_columnmajorA5_impl]tile size tn:%d not support!", tn); // 不支持的规模直接断言退出
    }
}

extern "C" __global__ __aicore__ void tiled_matmul_columnmajorA5(){
    __gm__ uint8_t* null_ptr = nullptr;
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        tiled_matmul_columnmajorA5_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
    }
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmulA5_f32_bf16_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);
    uint32_t tm = (uint32_t)(args_ptr[3]);
    uint32_t tn = (uint32_t)(args_ptr[4]);
    

    // 应该以实际tile大小选kernel进行分发
    if (tn == 16) {
        if (k <= 256) {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigN16K256<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 3072 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN16K3072<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 1024 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN16K1024<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN16K1024<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 32) {
        if (k <= 256) {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigN32K256<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 2048 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN32K2048<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 1024 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN32K1024<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN32K1024<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 64) {
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigN64<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
    } else if (tn == 128) {
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigN128<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
    } else if (tn == 192) {
        if (k <= 256) {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigN192K256<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 512 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN192K512<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 256 == 0) {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN192K256<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmul_impl<layout::ColumnMajor, L1ConfigN192K512<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 256) {
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigN256<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
    } else if (tn == 320) {
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigN320<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
    } else if (tn < 16) {
        // N < 16 (TN was clamped by N): every M-tile-16 config yields a single
        // N block, so the kernel grid still matches the host tile grid.
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigN128<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt, sysArgs);
    } else {
        // Divisibility-based fallbacks (tn % 320 == 0, tn % 256 == 0, ...)
        // silently selected a config whose TN != host tn. That desynchronized
        // the kernel block grid from the host tile grid and broke exact tile
        // dependencies. The register-side TN clamp now keeps tn within the
        // exact-match set, so tn >= 16 here is unsupported.
        ascendc_assert(tn!=tn, "[tiled_matmulA5_f32_bf16_impl]tile size tn:%d not support!", tn); // 不支持的规模直接断言退出
    }
}
 
extern "C" __global__ __aicore__ void tiled_matmulA5_f32_bf16(){
    __gm__ uint8_t* null_ptr = nullptr;
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        tiled_matmulA5_f32_bf16_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
    }
}