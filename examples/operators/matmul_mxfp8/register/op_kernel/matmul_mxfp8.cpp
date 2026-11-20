#include "matmul_mxfp8.h"

using namespace matmulQuant;

extern "C" __attribute__((noinline)) __aicore__ void matmul_mxfp8_impl(
    __gm__ uint8_t *ios, __gm__ uint8_t *args, uint16_t tId, uint16_t tCnt) {
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *DequantScaleA = (__gm__ uint8_t*)(ios_ptr[2]);
    __gm__ uint8_t *DequantScaleB = (__gm__ uint8_t*)(ios_ptr[3]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(ios_ptr[4]);

    unsigned int m = (unsigned int)(args_ptr[0]);
    unsigned int n = (unsigned int)(args_ptr[1]);
    unsigned int k = (unsigned int)(args_ptr[2]);
    unsigned int tm = (unsigned int)(args_ptr[3]);
    unsigned int tn = (unsigned int)(args_ptr[4]);

    unsigned int numRows = (m + tm - 1) / tm;
    unsigned int numCols = (n + tn - 1) / tn;
    unsigned int startRow = tId / numCols * tm;
    unsigned int startCol = tId % numCols * tn;
    MMParams mmParam;
    mmParam.m = startRow + tm < m ? tm : m - startRow;
    mmParam.n = startCol + tn < n ? tn : n - startCol;
    mmParam.k = k;
    mmParam.needSetOrgShape = 1;
    mmParam.orgM = mmParam.m;
    mmParam.orgN = mmParam.n;
    mmParam.orgKa = mmParam.k;
    mmParam.orgKb = mmParam.k;
    mmParam.orgKc = n;
    mmParam.baseK = 256; // 128KB / (128 max baseN * 4 stepK * sizeof(type))
    mmParam.baseN = 64;
    mmParam.stepK = 4;
    if ((mmParam.k / mmParam.baseK) % mmParam.stepK != 0) {
        mmParam.stepK = 3; // support k = 7680, mmInputType int8, no tail
    }
    mmParam.kL1StepSize = mmParam.baseK * mmParam.stepK;
    mmParam.kScale = mmParam.k / FP8_E4M3_BLOCK_SIZE;

    __gm__ uint8_t *tilePtrA = A + startRow * k;
    __gm__ uint8_t *tilePtrB = B + k * startCol;    // nz
    __gm__ uint8_t *tileDequantScaleA = DequantScaleA + startRow * k / 32;
    __gm__ uint8_t *tileDequantScaleB = DequantScaleB + k / 32 * startCol;
    __gm__ uint8_t *tilePtrC = C + startCol * sizeof(float);
    TPipe pipe;
    MatmulQuant<FP8E4M3, float, FP8E8M0> matmulMxfp8Kernel(&pipe);
    matmulMxfp8Kernel.Init(tilePtrC, tilePtrA, tilePtrB, tileDequantScaleA, tileDequantScaleB);
    matmulMxfp8Kernel.Process(mmParam);
}

extern "C" __global__ __aicore__ void matmul_mxfp8() {
    matmul_mxfp8_impl(nullptr, nullptr, 0, 0);
}