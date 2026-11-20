#include "rms_norm_dynamic_mxfp8.h"
#include "../op_host/rms_norm_dynamic_mxfp8_tiling.h"

using namespace rmsNormDynamicMxQuant;

extern "C" __attribute__((noinline)) __aicore__ void rms_norm_dynamic_mxfp8_impl(
    __gm__ uint8_t *ios, __gm__ uint8_t *args, uint16_t tId, uint16_t tCnt) {
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *X = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *Gamma = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *Out = (__gm__ uint8_t*)(ios_ptr[2]);
    __gm__ uint8_t *OutScale = (__gm__ uint8_t*)(ios_ptr[3]);

    __gm__ RmsNormDynamicMxfp8TilingData* tilingData = (__gm__ RmsNormDynamicMxfp8TilingData*)args;
    uint32_t row = tilingData->row;
    uint32_t col = tilingData->col;
    uint32_t rowTile = tilingData->rowTile;
    uint32_t colTile = tilingData->colTile;
    if (colTile != col) {
        return;
    }

    uint32_t startRow = tId * rowTile;
    if (startRow >= row) {
        return;
    }
    uint32_t numRows = rowTile;
    if (row - startRow < rowTile) {
        numRows = row - startRow;
    }
    RmsNormParam rmsNormParam;
    rmsNormParam.reciprocal = tilingData->reciprocal;
    rmsNormParam.epsilon = tilingData->epsilon;
    rmsNormParam.row = numRows;
    rmsNormParam.col = col;
    rmsNormParam.isScaleEnable = 0;

    __gm__ uint8_t *tilePtrX = X + startRow * col * sizeof(float);
    __gm__ uint8_t *tilePtrOut = Out + startRow * col;
    __gm__ uint8_t *tilePtrOutScale = OutScale + startRow * col / FP8_E4M3_BLOCK_SIZE;
    TPipe pipe;
    RmsNormDynamicMxfp8 rmsNormDynamicMxfp8(&pipe);
    rmsNormDynamicMxfp8.Init(tilePtrOut, tilePtrOutScale, tilePtrX, Gamma, numRows, col);
    rmsNormDynamicMxfp8.Process(rmsNormParam);
}

extern "C" __global__ __aicore__ void rms_norm_dynamic_mxfp8() {
    rms_norm_dynamic_mxfp8_impl(nullptr, nullptr, 0, 0);
}
