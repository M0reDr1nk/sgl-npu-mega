#include "pk_kernel_args.h"
#include "matmul_mxfp8.h"

using namespace matmulQuant;

extern "C" __attribute__((noinline)) __aicore__ void matmul_mxfp8_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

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
    // Half of each L1-B slot is reserved for scales. A wider N block
    // therefore uses two K256 stages, preserving the K accumulation order.
    const uint32_t requestedBaseN = args_ptr[5];
    const uint32_t wideN = 128;
    const uint64_t scaleBytes = static_cast<uint64_t>(k / FP8_E4M3_BLOCK_SIZE) *
        (Align(mmParam.m, BLOCK_CUBE_SIZE) + wideN);
    if (requestedBaseN == wideN && mmParam.m <= 8 && mmParam.n >= wideN &&
        k % (2 * mmParam.baseK) == 0 && scaleBytes <= L1_B_SIZE / 2) {
        mmParam.baseN = wideN;
        mmParam.stepK = 2;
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
    pk_runtime::OperatorWait(sysArgs);
    matmulMxfp8Kernel.Process(mmParam);
}

extern "C" __global__ __aicore__ void matmul_mxfp8() {
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    matmul_mxfp8_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}