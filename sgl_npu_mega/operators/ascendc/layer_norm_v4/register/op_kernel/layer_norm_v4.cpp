/*!
 * \file layer_norm_v4.cpp
 * \brief layer_norm_v4 kernel entry (Common path).
 *
 * The kernel implementation is taken directly from ops-nn
 * (KernelLayerNormBasic + block/subblock/tile helpers).  The entry function
 * follows the mega-kernel convention: it receives ios/args/tId/tCnt and
 * dispatches by tilingKey.  Because Blade mega-kernels use tId as the core
 * index, we pass tId into KernelLayerNormBasic::Arguments.blockIdx instead of
 * relying on GetBlockIdx().
 */
#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "../op_host/layer_norm_v4_tiling.h"
#include "block/block_layer_norm_copy_in_x.h"
#include "block/block_layer_norm_copy_out.h"
#include "kernel/kernel_layer_norm.h"
#include "subblock/sub_block_layer_norm_copy_in_x.h"
#include "subblock/sub_block_layer_norm_copy_out.h"
#include "subblock/sub_block_empty.h"
#include "tile/tile_copy.h"
#include "tile/tile_copy_out.h"

using namespace AscendC; 

template <typename Tfm, typename Tweight>
__aicore__ inline void LaunchLayerNormV4Common(
    GM_ADDR x, GM_ADDR normalized_shape, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR mean, GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling,
    uint16_t tId)
{
    TPipe pipe;
    using TileCopy = NormTile::TileCopy;
    using SubBlock = NormSubBlock::SubBlockLayerNormCopyInX<TileCopy>;
    using SelfSubBlock = NormSubBlock::SubBlockEmpty;
    using CopyInBlock = NormBlock::BlockLayerNormCopyInX<SubBlock, SelfSubBlock>;
    using TileCopyOut = NormTile::TileCopyOut;
    using SubBlockOut = NormSubBlock::SubBlockLayerNormCopyOut<TileCopyOut>;
    using CopyOutBlock = NormBlock::BlockLayerNormCopyOut<SubBlockOut, SelfSubBlock>;
    using Kernel = NormKernel::KernelLayerNormBasic<
        CopyInBlock, CopyInBlock, CopyInBlock,
        CopyOutBlock, CopyOutBlock, CopyOutBlock,
        Tfm, Tweight>;

    typename Kernel::Arguments arguments{x, normalized_shape, gamma, beta, y, mean, rstd,
        workspace, tiling, &pipe, static_cast<uint32_t>(tId)};

    Kernel kernel;
    kernel.ToUnderlyingArguments(arguments);
    kernel();
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_layer_norm_v4_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    (void)tCnt;

    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)ios;
    GM_ADDR x = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR normalized_shape = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR gamma = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR beta = (GM_ADDR)(ios_ptr[3]);
    GM_ADDR y = (GM_ADDR)(ios_ptr[4]);
    GM_ADDR mean = (GM_ADDR)(ios_ptr[5]);
    GM_ADDR rstd = (GM_ADDR)(ios_ptr[6]);
    GM_ADDR workspace = nullptr;
    GM_ADDR tiling = (GM_ADDR)args;

    __gm__ LayerNormV4CommonTilingData* tilingData = (__gm__ LayerNormV4CommonTilingData*)args;
    uint64_t key = tilingData->tilingKey;

    if (key == 700) {
        pk_runtime::OperatorWait(sysArgs);
        LaunchLayerNormV4Common<float, float>(x, normalized_shape, gamma, beta, y, mean, rstd, workspace, tiling, tId);
        return;
    } else if (key == 701) {
        pk_runtime::OperatorWait(sysArgs);
        LaunchLayerNormV4Common<half, half>(x, normalized_shape, gamma, beta, y, mean, rstd, workspace, tiling, tId);
        return;
    } else if (key == 702) {
        pk_runtime::OperatorWait(sysArgs);
        LaunchLayerNormV4Common<bfloat16_t, bfloat16_t>(x, normalized_shape, gamma, beta, y, mean, rstd, workspace, tiling, tId);
        return;  
    } else if (key == 710) {
        pk_runtime::OperatorWait(sysArgs);
        LaunchLayerNormV4Common<bfloat16_t, float>(x, normalized_shape, gamma, beta, y, mean, rstd, workspace, tiling, tId);
        return;  
    } 
}

extern "C" __global__ __aicore__ void tiled_layer_norm_v4()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_layer_norm_v4_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
