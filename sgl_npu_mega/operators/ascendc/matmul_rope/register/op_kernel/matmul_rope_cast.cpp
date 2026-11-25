// matmul_rope_cast: AIV-only cast half of matmul_rope.
//
// Converts the matmul part of X (FP32, per-head [*, matmulK] columns) into the
// BF16 workSpace consumed by the matmul half. Splitting the cast into its own
// operator lets the tile graph order cast -> matmul; the old in-tile
// CrossCoreSet/WaitFlag handshake does not work under the persistent
// task-loop model.
//
// workSpace schema is rank-3 [B*S, numHead, matmulK]; contiguous storage is
// still B*S rows of numHead*matmulK. Tile (startT, startN) owns heads
// [startN, startN+m) of rows [startT, startT+bs).
#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "matmul_rope.h"
#include "../op_host/matmul_rope_tiling.h"

using namespace matmulRope;

extern "C" __attribute__((noinline)) __aicore__ void matmul_rope_cast_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    // ios: [X, W, workSpace] — W is a shape source only (see the schema).
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR X = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR workSpace = (GM_ADDR)(ios_ptr[2]);

    __gm__ MatmulRopeTilingData *tilingData = (__gm__ MatmulRopeTilingData *)args;
    unsigned int bs = tilingData->bs;
    unsigned int numHead = tilingData->numHead;
    unsigned int matmulK = tilingData->matmulK;
    unsigned int ropeK = tilingData->ropeK;
    unsigned int tBs = tilingData->tBs;
    unsigned int tNumHead = tilingData->tNumHead;

    // Wait upstream before any early return: the sync also reports this tile's
    // completion, so a skipped wait would stall the dependency bookkeeping.
    pk_runtime::OperatorWait(sysArgs);

    if (tBs == 0 || tNumHead == 0) {
        return;
    }

    unsigned int numN = (numHead + tNumHead - 1) / tNumHead;
    unsigned int startT = tId / numN * tBs;
    unsigned int startN = tId % numN * tNumHead;
    if (startT >= bs || startN >= numHead) {
        return;
    }

    MMParams mmParam;
    mmParam.bs = startT + tBs < bs ? tBs : bs - startT;
    mmParam.m = startN + tNumHead < numHead ? tNumHead : numHead - startN;
    if (mmParam.bs == 0 || mmParam.m == 0) {
        return;
    }
    mmParam.k = matmulK;
    mmParam.stepM = mmParam.m;
    mmParam.mInStride = matmulK + ropeK;
    mmParam.tokenInStride = numHead * mmParam.mInStride;
    mmParam.wsTokenStride = numHead * matmulK;
    mmParam.aColStep = matmulK;

    __gm__ uint8_t *tileX = X + (startT * mmParam.tokenInStride + startN * mmParam.mInStride) * sizeof(float);
    __gm__ uint8_t *tileWorkSpace =
        workSpace + (startT * numHead * matmulK + startN * matmulK) * sizeof(bfloat16_t);

    TPipe pipe;
    Matmul matmul(&pipe);
    matmul.InitCastOnly(tileWorkSpace, tileX);
    matmul.CastX(mmParam);
}

extern "C" __global__ __aicore__ void matmul_rope_cast()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    matmul_rope_cast_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
