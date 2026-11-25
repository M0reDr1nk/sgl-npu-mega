// matmul_rope_fine: fine-grained single-op path (MK_MATMUL_ROPE_CAST_IN_PREV=1).
//
// X is already BF16 (q_b_proj out_dtype=1 fixpipe cast). Cube loads each
// head's matmul columns straight from X's interleaved [qc|qr] layout; rope
// reads X's rope columns. No cast op, no workSpace, no CrossCore — the two
// halves write disjoint Y columns and run on AIC/AIV of the same MIX tile.
//
// ios: [X, W, Sin, Cos, Y]
#include "pk_kernel_args.h"
#include "matmul_rope.h"
#include "../op_host/matmul_rope_tiling.h"

using namespace matmulRope;

extern "C" __attribute__((noinline)) __aicore__ void matmul_rope_fine_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    __gm__ uint8_t *X = (__gm__ uint8_t *)(ios_ptr[0]);
    __gm__ uint8_t *W = (__gm__ uint8_t *)(ios_ptr[1]);
    __gm__ uint8_t *Sin = (__gm__ uint8_t *)(ios_ptr[2]);
    __gm__ uint8_t *Cos = (__gm__ uint8_t *)(ios_ptr[3]);
    __gm__ uint8_t *Out = (__gm__ uint8_t *)(ios_ptr[4]);

    __gm__ MatmulRopeTilingData *tilingData = (__gm__ MatmulRopeTilingData *)args;
    unsigned int bs = tilingData->bs;
    unsigned int numHead = tilingData->numHead;
    unsigned int matmulN = tilingData->matmulN;
    unsigned int matmulK = tilingData->matmulK;
    unsigned int ropeK = tilingData->ropeK;
    unsigned int tBs = tilingData->tBs;
    unsigned int tNumHead = tilingData->tNumHead;
    unsigned int tMatmulN = tilingData->tMatmulN;

    // Wait upstream before any early return: the sync also reports this tile's
    // completion, so a skipped wait would stall the dependency bookkeeping.
    pk_runtime::OperatorWait(sysArgs);

    if (matmulN != tMatmulN || tBs == 0 || tNumHead == 0) {
        return;
    }

    unsigned int numN = (numHead + tNumHead - 1) / tNumHead;
    unsigned int startT = tId / numN * tBs;
    unsigned int startN = tId % numN * tNumHead;
    if (startT >= bs || startN >= numHead) {
        return;
    }
    unsigned int tileBs = startT + tBs < bs ? tBs : bs - startT;
    unsigned int tileM = startN + tNumHead < numHead ? tNumHead : numHead - startN;
    if (tileBs == 0 || tileM == 0) {
        return;
    }

    // MIX group = 1 AIC + 2 AIV (vectorsPerGroup=2). GetSubBlockIdx() is 0 on
    // the AIC AND on AIV0, 1 on AIV1 — the cube half must be selected with
    // ASCEND_IS_AIC, never by sub-block index (same fix as 290e833f2 for the
    // dual path; an index-based dispatch sent AIV0 — also index 0 — into the
    // cube branch where InitFine/Process's ASCEND_IS_AIC guards made it a
    // no-op, and AIV1 alone covered only the first half of the tile's
    // tokens). On the AIV lanes GetSubBlockIdx() IS the lane index (0/1).
    if ASCEND_IS_AIC {
        // Cube half (AIC): A = X's interleaved matmul columns (BF16).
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
            mmParam.stepK = 3;
        }
        mmParam.kL1StepSize = mmParam.baseK * mmParam.stepK;
        mmParam.stepM = mmParam.m;
        mmParam.mInStride = matmulK + ropeK;
        mmParam.mOutStride = matmulN + ropeK;
        mmParam.tokenInStride = numHead * mmParam.mInStride;
        mmParam.tokenOutStride = numHead * mmParam.mOutStride;
        mmParam.tokenInStrideContinue = numHead * matmulK;
        // Interleaved X: per-token row is numHead*(matmulK+ropeK); consecutive
        // heads are mInStride apart (matmulK columns, then ropeK skip).
        mmParam.wsTokenStride = numHead * mmParam.mInStride;
        mmParam.aColStep = mmParam.mInStride;
        __gm__ uint8_t *tileX =
            X + (startT * mmParam.tokenInStride + startN * mmParam.mInStride) * sizeof(bfloat16_t);
        __gm__ uint8_t *tileW = W + (startN * matmulN * matmulK) * sizeof(bfloat16_t);
        __gm__ uint8_t *tileOut =
            Out + (startT * mmParam.tokenOutStride + startN * mmParam.mOutStride) * sizeof(bfloat16_t);
        TPipe pipe;
        Matmul matmul(&pipe);
        matmul.InitFine(tileOut, tileX, tileW);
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
        __gm__ uint8_t *tileX = X + (startT * ropeScatterParam.tokenInStride +
                                     startN * ropeScatterParam.rowStride + matmulK) * sizeof(bfloat16_t);
        __gm__ uint8_t *tileSin = Sin + (startT * ropeK) * sizeof(bfloat16_t);
        __gm__ uint8_t *tileCos = Cos + (startT * ropeK) * sizeof(bfloat16_t);
        __gm__ uint8_t *tileOut = Out + (startT * ropeScatterParam.tokenOutStride +
                                         startN * (matmulN + ropeK) + matmulN) * sizeof(bfloat16_t);
        TPipe pipe;
        RopeScatter ropeScatter(&pipe);
        // Each AIV only gathers tokenCount tokens of sin/cos — size UB by
        // the AIV's own slice, not the full tile.
        ropeScatter.InitBf16(tileOut, tileX, tileSin, tileCos,
            tokenCount, ropeScatterParam.row, ropeScatterParam.col);
        ropeScatter.Process(ropeScatterParam);
    }
}

extern "C" __global__ __aicore__ void matmul_rope_fine() {
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    matmul_rope_fine_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
