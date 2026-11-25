#include "pk_kernel_args.h"
#include "matmul_rope.h"
#include "../op_host/matmul_rope_tiling.h"

using namespace matmulRope;

extern "C" __attribute__((noinline)) __aicore__ void matmul_rope_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint8_t *X = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *W = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *Sin = (__gm__ uint8_t*)(ios_ptr[2]);
    __gm__ uint8_t *Cos = (__gm__ uint8_t*)(ios_ptr[3]);
    // ios: [X, W, Sin, Cos, workSpace, Y] — workSpace is a real graph tensor
    // produced by matmul_rope_cast (inputs first, then the output).
    __gm__ uint8_t *Out = (__gm__ uint8_t*)(ios_ptr[5]);
    __gm__ uint8_t *WorkSpace = (__gm__ uint8_t*)(ios_ptr[4]);

    __gm__ MatmulRopeTilingData* tilingData = (__gm__ MatmulRopeTilingData*)args;
    unsigned int bs = tilingData->bs;                    // 1
    unsigned int numHead = tilingData->numHead;          // 8
    unsigned int matmulN = tilingData->matmulN;          // 512
    unsigned int matmulK = tilingData->matmulK;          // 192
    unsigned int ropeK = tilingData->ropeK;              // 64
    unsigned int tBs = tilingData->tBs;                  // 1
    unsigned int tNumHead = tilingData->tNumHead;        // 1
    unsigned int tMatmulN = tilingData->tMatmulN;        // 512

    // Wait upstream before any early return: the sync also reports this tile's
    // completion, so a skipped wait would stall the dependency bookkeeping.
    pk_runtime::OperatorWait(sysArgs);

    if (matmulN != tMatmulN || tBs == 0 || tNumHead == 0) {
        return;
    }

    unsigned int numN = (numHead + tNumHead - 1) / tNumHead;
    unsigned int startT = tId / numN * tBs;
    unsigned int startN = tId % numN * tNumHead;
    // Extra / mis-bound tiles must not compute a unsigned under-flowed
    // tileBs (= bs - startT) and then OOB into GM (507015).
    if (startT >= bs || startN >= numHead) {
        return;
    }
    unsigned int tileBs = startT + tBs < bs ? tBs : bs - startT;
    unsigned int tileM = startN + tNumHead < numHead ? tNumHead : numHead - startN;
    if (tileBs == 0 || tileM == 0) {
        return;
    }

    // MIX group = 1 AIC + 2 AIV (vectorsPerGroup=2). GetSubBlockIdx() is
    // per-engine: AIC returns 0 and AIV0/AIV1 return 0/1 — it is NOT a
    // 0/1/2 group index. Dispatch on the engine first, then on the vector
    // sub-core. Comparing the sub-block index to 0 alone sent AIV0 into the
    // cube branch, where Process's ASCEND_IS_AIC guard made it a no-op, so
    // AIV0's token half was never written (observed as all-zero RoPE output
    // from token tokPerAiv onward once tBs > 1).
    if ASCEND_IS_AIC {
        // matmul half (AIC). Cast lives in matmul_rope_cast and is ordered
        // by the tile graph.
        MMParams mmParam;
        mmParam.bs = tileBs;
        mmParam.m = tileM;
        mmParam.n = matmulN;
        mmParam.k = matmulK;
        mmParam.baseN = 128;
        mmParam.baseK = 128;
        mmParam.stepK = 1;
        if ((mmParam.k > mmParam.baseK) && (mmParam.k % mmParam.baseK != 0)) {
            mmParam.baseK = 64;
            mmParam.stepK = 3; // support D = 192
        }
        mmParam.kL1StepSize = mmParam.baseK * mmParam.stepK;
        mmParam.stepM = mmParam.m;
        mmParam.mInStride = matmulK + ropeK;
        mmParam.mOutStride = matmulN + ropeK;
        mmParam.tokenInStride = numHead * mmParam.mInStride;
        mmParam.tokenOutStride = numHead * mmParam.mOutStride;
        mmParam.tokenInStrideContinue = numHead * matmulK;
        // workSpace schema is rank-3 [B*S, numHead, matmulK]; contiguous
        // storage is still B*S rows of numHead*matmulK. Tile (startT, startN)
        // owns heads [startN, startN+m) of rows [startT, startT+bs).
        mmParam.wsTokenStride = numHead * matmulK;
        // Packed workSpace: consecutive heads are matmulK apart.
        mmParam.aColStep = matmulK;
        __gm__ uint8_t *tileX = X + (startT * mmParam.tokenInStride + startN * mmParam.mInStride) * sizeof(float);
        __gm__ uint8_t *tileW = W + (startN * matmulN * matmulK) * sizeof(bfloat16_t);
        __gm__ uint8_t *tileWorkSpace =
            WorkSpace + (startT * numHead * matmulK + startN * matmulK) * sizeof(bfloat16_t);
        __gm__ uint8_t *tileOut = Out + (startT * mmParam.tokenOutStride + startN * mmParam.mOutStride) * sizeof(bfloat16_t);
        TPipe pipe;
        Matmul matmul(&pipe);
        matmul.Init(tileOut, tileX, tileW, tileWorkSpace);
        matmul.Process(mmParam);
    } else {
        // Rope on AIV0/AIV1: split the tile's tokens evenly. On an AIV lane
        // GetSubBlockIdx() is the lane index (AIV0 -> 0, AIV1 -> 1).
        const uint32_t aivIdx = static_cast<uint32_t>(GetSubBlockIdx());          // 0 or 1
        const uint32_t aivNum = 2;                   // vectorsPerGroup
        const uint32_t tokPerAiv = (tileBs + aivNum - 1) / aivNum;
        const uint32_t tokenBegin = aivIdx * tokPerAiv;
        if (tokenBegin >= tileBs) {
            return;
        }
        const uint32_t tokenCount = (tokenBegin + tokPerAiv < tileBs)
            ? tokPerAiv : (tileBs - tokenBegin);

        RopeScatterParams ropeScatterParam;
        ropeScatterParam.bs = tileBs;
        ropeScatterParam.tokenBegin = tokenBegin;
        ropeScatterParam.tokenCount = tokenCount;
        ropeScatterParam.row = tileM;
        ropeScatterParam.col = ropeK;
        ropeScatterParam.rowStride = matmulK + ropeK;
        ropeScatterParam.rowOutStride = matmulN + ropeK;
        ropeScatterParam.tokenInStride = numHead * ropeScatterParam.rowStride;
        ropeScatterParam.tokenOutStride = numHead * ropeScatterParam.rowOutStride;

        // tileX points at token 0's rope columns; Process adds tokenBegin.
        __gm__ uint8_t *tileX = X + (startT * ropeScatterParam.tokenInStride + startN * ropeScatterParam.rowStride + matmulK) * sizeof(float);
        __gm__ uint8_t *tileSin = Sin + (startT * ropeK) * sizeof(bfloat16_t);
        __gm__ uint8_t *tileCos = Cos + (startT * ropeK) * sizeof(bfloat16_t);
        __gm__ uint8_t *tileOut = Out + (startT * ropeScatterParam.tokenOutStride + startN * (matmulN + ropeK) + matmulN) * sizeof(bfloat16_t);
        TPipe pipe;
        RopeScatter ropeScatter(&pipe);
        ropeScatter.Init(tileOut, tileX, tileSin, tileCos, tokenCount,
            ropeScatterParam.row, ropeScatterParam.col);
        ropeScatter.Process(ropeScatterParam);
    }
}

extern "C" __global__ __aicore__ void matmul_rope() {
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    matmul_rope_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
