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
#include "logger.h"
#include "matmulA5_fp8_2d_tla.hpp"

using namespace Catlass;
using namespace tla;

struct L1ConfigN16K256 {
    static constexpr uint32_t TN = 16;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN16K512 {
    static constexpr uint32_t TN = 16;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN16K1024 {
    static constexpr uint32_t TN = 16;
    static constexpr uint32_t TK = 1024;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN16K2048 {
    static constexpr uint32_t TN = 16;
    static constexpr uint32_t TK = 2048;
    static constexpr uint32_t L0K = 512;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};


struct L1ConfigN24K256 {
    static constexpr uint32_t TN = 24;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN24K512 {
    static constexpr uint32_t TN = 24;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN24K1024 {
    static constexpr uint32_t TN = 24;
    static constexpr uint32_t TK = 1024;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN24K2048 {
    static constexpr uint32_t TN = 24;
    static constexpr uint32_t TK = 2048;
    static constexpr uint32_t L0K = 512;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};


struct L1ConfigN32K256 {
    static constexpr uint32_t TN = 32;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN32K512 {
    static constexpr uint32_t TN = 32;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN32K1024 {
    static constexpr uint32_t TN = 32;
    static constexpr uint32_t TK = 1024;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN32K2048 {
    static constexpr uint32_t TN = 32;
    static constexpr uint32_t TK = 2048;
    static constexpr uint32_t L0K = 512;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN48K256 {
    static constexpr uint32_t TN = 48;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN48K512 {
    static constexpr uint32_t TN = 48;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN48K1024 {
    static constexpr uint32_t TN = 48;
    static constexpr uint32_t TK = 1024;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN48K2048 {
    static constexpr uint32_t TN = 48;
    static constexpr uint32_t TK = 2048;
    static constexpr uint32_t L0K = 512;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN64K256 {
    static constexpr uint32_t TN = 64;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN64K512 {
    static constexpr uint32_t TN = 64;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN64K1024 {
    static constexpr uint32_t TN = 64;
    static constexpr uint32_t TK = 1024;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN64K2048 {
    static constexpr uint32_t TN = 64;
    static constexpr uint32_t TK = 2048;
    static constexpr uint32_t L0K = 512;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN96K256 {
    static constexpr uint32_t TN = 96;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN96K512 {
    static constexpr uint32_t TN = 96;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN96K1024 {
    static constexpr uint32_t TN = 96;
    static constexpr uint32_t TK = 1024;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};


struct L1ConfigN128K256 {
    static constexpr uint32_t TN = 128;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN128K512 {
    static constexpr uint32_t TN = 128;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN128K1024 {
    static constexpr uint32_t TN = 128;
    static constexpr uint32_t TK = 1024;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN192K256 {
    static constexpr uint32_t TN = 192;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN192K512 {
    static constexpr uint32_t TN = 192;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN256K256 {
    static constexpr uint32_t TN = 256;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigN256K512 {
    static constexpr uint32_t TN = 256;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

// tile_count=16 且 N=6144 的算子（wq_b/gate_up_proj）tiling 会产生 tn=384。
// 没有此分支时会落入整除兜底链（384%192==0 -> N192K512），
// kernel 内部 block 网格（ceil(6144/192)=32）与 host tile 网格（16）不一致。
// TK 固定用 256：B-tile = 384*256 = 96KB，不超出已验证的 128KB 包络
// （N256K512/N64K2048），且对 K=256/1536/2048 均整除，无 partial-K。
struct L1ConfigN384K256 {
    static constexpr uint32_t TN = 384;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 64;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename L1Config>
__aicore__ inline void  tiled_matmulA5_fp8_2d_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt, const pk_runtime::NativeSystemArgs *sysArgs
    // __gm__ uint8_t*& ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt
){
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *deviceA = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *deviceB = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *deviceMxScaleA = (__gm__ uint8_t*)(ios_ptr[2]);
    __gm__ uint8_t *deviceMxScaleB = (__gm__ uint8_t*)(ios_ptr[3]);
    __gm__ uint8_t *deviceC = (__gm__ uint8_t*)(ios_ptr[4]);

    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);
    uint32_t mxScaleK = CeilDiv<MX_SCALE_GROUP_NUM>(k);

    GemmCoord problemShape{m, n, k};

    using ElementA = float8_e4m3_t;
    using ElementB = float8_e4m3_t;
    using ElementMxScale = float8_e8m0_t;
    using ElementC = bfloat16_t;
    // if no bias, set ElementBias to void
    using ElementBias = void;


    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::ColumnMajor;
    using LayoutTagC = layout::RowMajor;
    LayoutTagA tagA = LayoutTagA::MakeLayout<ElementA>(m, k);
    LayoutTagB tagB = LayoutTagB::MakeLayout<ElementB>(k, n);
    LayoutTagC tagC = LayoutTagC::MakeLayout<ElementC>(m, n);


    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    using DispatchPolicy = Gemm::MmadMx<ArchTag, enableUnitFlag, 16>;
    using L1TileShape = typename L1Config::L1TileShape;
    using L0TileShape = typename L1Config::L0TileShape;

    auto layoutA = tla::MakeLayout<ElementA, LayoutTagA>(m, k);
    auto layoutB = tla::MakeLayout<ElementB, LayoutTagB>(k, n);
    auto layoutC = tla::MakeLayout<ElementC, LayoutTagC>(m, n);
    auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScale, LayoutTagA, false>(m, mxScaleK);
    auto layoutMxScaleB = tla::MakeMxScaleLayout<ElementMxScale, LayoutTagB, true>(mxScaleK, n);

    using TileCopy = Gemm::Tile::PackedMxTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementMxScale, decltype(layoutMxScaleA), ElementMxScale,
        decltype(layoutMxScaleB), ElementC, LayoutTagC, void>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, void, TileCopy>;
    using BlockEpilogue = void;

    if (m > n) {
        using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
        using MatmulKernel = Gemm::Kernel::MxMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;
        using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

        typename MatmulKernel::Params params{
                problemShape,
                (uint32_t)tId, (uint32_t)tCnt,
                deviceA, layoutA,
                deviceB, layoutB,
                deviceMxScaleA, layoutMxScaleA,
                deviceMxScaleB, layoutMxScaleB,
                deviceC, layoutC};

        MatmulKernel matmulOp;
        pk_runtime::OperatorWait(sysArgs);
        matmulOp(params);
    } else {
        using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;
        using MatmulKernel = Gemm::Kernel::MxMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;
        using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

        typename MatmulKernel::Params params{
                problemShape,
                (uint32_t)tId, (uint32_t)tCnt,
                deviceA, layoutA,
                deviceB, layoutB,
                deviceMxScaleA, layoutMxScaleA,
                deviceMxScaleB, layoutMxScaleB,
                deviceC, layoutC};

        MatmulKernel matmulOp;
        pk_runtime::OperatorWait(sysArgs);
        matmulOp(params);
    }
}
extern "C" __attribute__((noinline)) __aicore__ void tiled_matmulA5_fp8_transB_matmul_impl_v2(__gm__ const uint64_t *packedArgs,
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
            tiled_matmulA5_fp8_2d_impl<L1ConfigN16K256>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 2048 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN16K2048>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 1024 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN16K1024>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 512 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN16K512>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN16K1024>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 24) {
        if (k <= 256) {
            tiled_matmulA5_fp8_2d_impl<L1ConfigN24K256>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 2048 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN24K2048>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 1024 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN24K1024>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 512 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN24K512>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN24K1024>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 32) {
        if (k <= 256) {
            tiled_matmulA5_fp8_2d_impl<L1ConfigN32K256>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 2048 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN32K2048>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 1024 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN32K1024>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 512 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN32K512>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN32K1024>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 48) {
        if (k <= 256) {
            tiled_matmulA5_fp8_2d_impl<L1ConfigN48K256>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 2048 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN48K2048>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 1024 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN48K1024>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 512 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN48K512>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN48K1024>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 64) {
        if (k <= 256) {
            tiled_matmulA5_fp8_2d_impl<L1ConfigN64K256>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 2048 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN64K2048>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 1024 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN64K1024>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 512 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN64K512>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN64K1024>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 96) {
        if (k <= 256) {
            tiled_matmulA5_fp8_2d_impl<L1ConfigN96K256>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 1024 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN96K1024>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 512 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN96K512>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN96K1024>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 128) {
        if (k <= 256) {
            tiled_matmulA5_fp8_2d_impl<L1ConfigN128K256>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 1024 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN128K1024>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 512 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN128K512>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN128K512>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 192) {
        if (k <= 256) {
            tiled_matmulA5_fp8_2d_impl<L1ConfigN192K256>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 512 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN192K512>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN192K512>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 256) {
        if (k <= 256) {
            tiled_matmulA5_fp8_2d_impl<L1ConfigN256K256>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 512 == 0) {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN256K512>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmulA5_fp8_2d_impl<L1ConfigN256K512>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 384) {
        // tile_count=16 且 N=6144 的算子（wq_b / gate_up_proj）tiling 产生 tn=384。
        // TK=256 对 K=256/1536/2048 全部整除，无 partial-K。
        if (k <= 256) {
            tiled_matmulA5_fp8_2d_impl<L1ConfigN384K256>(ios, args, tId, tCnt, sysArgs);
        } else {
            tiled_matmulA5_fp8_2d_impl<L1ConfigN384K256>(ios, args, tId, tCnt, sysArgs);
        }
    } else {
        ascendc_assert(tn!=tn, "[tiled_matmulA5_fp8_transB_matmul_impl]tile size tn:%d not support!", tn); // 不支持的规模直接断言退出
        // if (tn % 256 == 0){
        //     tiled_matmulA5_fp8_2d_impl<L1ConfigN256K512>(ios, args, tId, tCnt, sysArgs);
        // } else if (tn % 192 == 0) {
        //     tiled_matmulA5_fp8_2d_impl<L1ConfigN192K512>(ios, args, tId, tCnt, sysArgs);
        // } else if (tn % 128 == 0) {
        //     tiled_matmulA5_fp8_2d_impl<L1ConfigN128K512>(ios, args, tId, tCnt, sysArgs);
        // } else if (tn % 64 == 0) {
        //     tiled_matmulA5_fp8_2d_impl<L1ConfigN64K512>(ios, args, tId, tCnt, sysArgs);
        // } else if (tn % 16 == 0) {
        //     tiled_matmulA5_fp8_2d_impl<L1ConfigN16K512>(ios, args, tId, tCnt, sysArgs);
        // } else {
        //     tiled_matmulA5_fp8_2d_impl<L1ConfigN256K512>(ios, args, tId, tCnt, sysArgs);
        // }
    }
}


extern "C" __global__ __aicore__ void tiled_matmulA5_fp8_transB_matmul(){
    __gm__ uint8_t* null_ptr = nullptr;
   {
       const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
       tiled_matmulA5_fp8_transB_matmul_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
   }
}

