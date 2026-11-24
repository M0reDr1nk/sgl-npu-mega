#include "pk_kernel_args.h"
#include "rms_norm_rope_scatter.h"
#include "../op_host/rms_norm_rope_scatter_tiling.h"

using namespace rmsNormRope;

extern "C" __attribute__((noinline)) __aicore__ void rms_norm_rope_scatter_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *X = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *Gamma = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *Sin = (__gm__ uint8_t*)(ios_ptr[2]);
    __gm__ uint8_t *Cos = (__gm__ uint8_t*)(ios_ptr[3]);
    __gm__ uint8_t *KvKrCache = (__gm__ uint8_t*)(ios_ptr[4]);
    __gm__ uint8_t *CacheIndex = (__gm__ uint8_t*)(ios_ptr[5]);
    __gm__ uint8_t *OutKvKrCache = (__gm__ uint8_t*)(ios_ptr[6]);

    __gm__ RmsNormRopeSctterTilingData* tilingData = (__gm__ RmsNormRopeSctterTilingData*)args;
    uint32_t row = tilingData->row;
    uint32_t rowTile = tilingData->rowTile;
    uint32_t rmsNormHeadSize = tilingData->rmsNormHeadSize;
    uint32_t ropeHeadSize = tilingData->ropeHeadSize;

    uint32_t startRow = tId / 2 * rowTile;
    if (startRow >= row) {
        return;
    }
    uint32_t numRows = rowTile;
    if (row - startRow < rowTile) {
        numRows = row - startRow;
    }

    if (tId % 2 == 0) {
        // rms_norm_scatter
        RmsNormScatterParam rmsNormScatterParam;
        rmsNormScatterParam.reciprocal = tilingData->reciprocal;
        rmsNormScatterParam.epsilon = tilingData->epsilon;
        rmsNormScatterParam.row = numRows;
        rmsNormScatterParam.rowStride = rmsNormHeadSize + ropeHeadSize;
        rmsNormScatterParam.col = rmsNormHeadSize;
        rmsNormScatterParam.isScaleEnable = 0;
        // scatter
        rmsNormScatterParam.dTileSize = 656;
        rmsNormScatterParam.scaleOffset = rmsNormHeadSize + ropeHeadSize * sizeof(bfloat16_t);

        PerTileQuantParams perTileQuantParam;
        perTileQuantParam.row = 1;
        perTileQuantParam.col = rmsNormHeadSize;
        perTileQuantParam.tileSize = 128;

        __gm__ uint8_t *tilePtrX = X + startRow * (rmsNormHeadSize + ropeHeadSize) * sizeof(float);
        __gm__ uint8_t *tilePtrCacheIndex = CacheIndex + startRow * sizeof(int64_t);
        __gm__ uint8_t *tilePtrOutKvCache = OutKvKrCache;
        TPipe pipe;
        RmsNormPerTileQuantScatter rmsNormPerTileQuantScatter(&pipe);
        rmsNormPerTileQuantScatter.Init(tilePtrOutKvCache, tilePtrX, Gamma, tilePtrOutKvCache, tilePtrCacheIndex, rmsNormHeadSize);
        pk_runtime::OperatorWait(sysArgs);
        rmsNormPerTileQuantScatter.Process(rmsNormScatterParam, perTileQuantParam);
    } else {
        // rope_scatter
        RopeScatterParams ropeScatterParam;
        ropeScatterParam.row = numRows;
        ropeScatterParam.rowStride = rmsNormHeadSize + ropeHeadSize;
        ropeScatterParam.col = ropeHeadSize;
        ropeScatterParam.dTileSize = 656;

        __gm__ uint8_t *tilePtrX = X + rmsNormHeadSize * sizeof(float) + startRow * (rmsNormHeadSize + ropeHeadSize) * sizeof(float);
        __gm__ uint8_t *tilePtrSin = Sin + startRow * ropeHeadSize * sizeof(bfloat16_t);
        __gm__ uint8_t *tilePtrCos = Cos + startRow * ropeHeadSize * sizeof(bfloat16_t);
        __gm__ uint8_t *tilePtrCacheIndex = CacheIndex + startRow * sizeof(int64_t);
        __gm__ uint8_t *tilePtrOutKrCache = OutKvKrCache + rmsNormHeadSize;
        TPipe pipe;
        RopeScatter ropeScatter(&pipe);
        ropeScatter.Init(tilePtrOutKrCache, tilePtrX, tilePtrSin, tilePtrCos, tilePtrOutKrCache, tilePtrCacheIndex, numRows, ropeHeadSize);
        pk_runtime::OperatorWait(sysArgs);
        ropeScatter.Process(ropeScatterParam);
    }
}

extern "C" __global__ __aicore__ void rms_norm_rope_scatter() {
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    rms_norm_rope_scatter_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
