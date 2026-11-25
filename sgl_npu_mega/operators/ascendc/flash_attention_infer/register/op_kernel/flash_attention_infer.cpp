// MegaKernel wrapper for the FAI (Flash Attention Inference) kernel.
//
// The original FAI kernel (tiled_fai_op.cpp) uses a 3-param signature:
//   tiled_fai_impl(args, tileIdx, tileCnt)
//
// But the MegaKernel aicore.cpp dispatcher always calls kernels with 4 params:
//   func(ios, args, tileId, tileCnt)
//
// args (tilingData) contains FaiOpArgs: batch, numHeadsTotal, q_seq_len

#include "pk_kernel_args.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "fai_kernel.cpp"

#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "../op_host/common_type.hpp"

using namespace Catlass;

using ArchTag = Arch::AtlasA2;
using ElementQ = bfloat16_t;
using LayoutQ = layout::RowMajor;
using ElementK = bfloat16_t;
using LayoutK = layout::ColumnMajor;
using ElementV = bfloat16_t;
using LayoutV = layout::RowMajor;
using ElementS = float;
using LayoutS = layout::RowMajor;
using ElementP = bfloat16_t;
using LayoutP = layout::RowMajor;
using ElementO = bfloat16_t;
using LayoutO = layout::RowMajor;
using ElementMask = bfloat16_t;
using LayoutMask = layout::RowMajor;
using ElementOTmp = float;
using LayoutOTmp = layout::RowMajor;
using ElementUpdate = float;
using LayoutUpdate = layout::RowMajor;

using L1TileShape = GemmShape<128, 128, 128>;
using L0TileShape = L1TileShape;

using DispatchPolicyQK = Gemm::MmadAtlasA2FAIQK<true, false>;
using QType = Gemm::GemmType<ElementQ, LayoutQ>;
using KType = Gemm::GemmType<ElementK, LayoutK>;
using SType = Gemm::GemmType<ElementS, LayoutS>;
using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShape, L0TileShape, QType, KType, SType>;

using DispatchPolicyQKTail = Gemm::MmadAtlasA2FAITailQK<true, false>;
using BlockMmadQKTail = Gemm::Block::BlockMmad<DispatchPolicyQKTail, L1TileShape, L0TileShape, QType, KType, SType>;

using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueAtlasA2OnlineSoftmax;
using PType = Gemm::GemmType<ElementP, LayoutP>;
using maskType = Gemm::GemmType<ElementMask, LayoutMask>;
using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, maskType>;

using DispatchPolicyPV = Gemm::MmadAtlasA2FAIPV<true, false>;
using VType = Gemm::GemmType<ElementV, LayoutV>;
using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShape, L0TileShape, PType, VType, OTmpType>;

using DispatchPolicyPVTail = Gemm::MmadAtlasA2FAITailPV<true, false>;
using BlockMmadPVTail = Gemm::Block::BlockMmad<DispatchPolicyPVTail, L1TileShape, L0TileShape, PType, VType, OTmpType>;

using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA2RescaleO;
using OType = Gemm::GemmType<ElementO, LayoutO>;
using OUpdateType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, OType, OTmpType, OUpdateType>;

using FAInfer = FAInferKernel<BlockMmadQK, BlockMmadPV, BlockMmadQKTail, BlockMmadPVTail, EpilogueOnlineSoftmax, EpilogueRescaleO, true>;

// 4-param entry point matching MegaKernel aicore.cpp dispatcher convention.
//
// args = tilingData region (FaiOpArgs: batch, numHeadsTotal, q_seq_len)
// tileId/tileCnt = tile index/count for multi-AICore parallelism
extern "C" __attribute__((noinline)) __aicore__ void tiled_fai_mk_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileId = sysArgs->blockIdx;
    const uint16_t tileCnt = sysArgs->blockDim;

    // ios region: io[0..15] — order matches schema inputs then outputs
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint8_t *q              = (__gm__ uint8_t*)(ios_ptr[0]);  // input 0
    __gm__ uint8_t *k              = (__gm__ uint8_t*)(ios_ptr[1]);  // input 1
    __gm__ uint8_t *v              = (__gm__ uint8_t*)(ios_ptr[2]);  // input 2
    __gm__ uint8_t *mask           = (__gm__ uint8_t*)(ios_ptr[3]);  // input 3
    __gm__ uint8_t *blockTables    = (__gm__ uint8_t*)(ios_ptr[4]);  // input 4
    __gm__ uint8_t *actualQseqlen  = (__gm__ uint8_t*)(ios_ptr[5]);  // input 5
    __gm__ uint8_t *actualKvseqlen = (__gm__ uint8_t*)(ios_ptr[6]);  // input 6
    __gm__ uint8_t *s              = (__gm__ uint8_t*)(ios_ptr[7]);  // input 7 (workspace_s)
    __gm__ uint8_t *p              = (__gm__ uint8_t*)(ios_ptr[8]);  // input 8 (workspace_p)
    __gm__ uint8_t *oTemp          = (__gm__ uint8_t*)(ios_ptr[9]);  // input 9 (workspace_o)
    __gm__ uint8_t *oUpdate        = (__gm__ uint8_t*)(ios_ptr[10]); // input 10 (workspace_oUpdate)
    // io[11] = tilingDevice buffer (not used — FATilingData read from args)
    __gm__ uint8_t *o              = (__gm__ uint8_t*)(ios_ptr[12]); // output 0

    // args region: FaiOpArgs struct
    // FaiOpArgs layout: batch(u64), numHeadsTotal(u64), q_seq_len(u64),
    //   numHeadsInTile(u64), kvHeadsInTile(u64), headDim(u64), faTilingData(FATilingData)
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    unsigned int batch = (unsigned int)(args_ptr[0]);
    unsigned int numHeadsInTile    = (unsigned int)(args_ptr[3]);
    unsigned int kvHeadsInTile     = (unsigned int)(args_ptr[4]);
    unsigned int embeddingSize     = (unsigned int)(args_ptr[5]);

    // FATilingData is at offset 6 * sizeof(uint64_t) = 48 bytes in args
    __gm__ FATilingData* faTilingData = (__gm__ FATilingData*)(&args_ptr[6]);
    unsigned int totalQOHead = faTilingData->numHeadsTotal;
    unsigned int totalKVHead = faTilingData->kvHeadsTotal;
    unsigned int groupSize = totalQOHead / totalKVHead;
    int tilePerBatch = totalQOHead / faTilingData->numHeads;
    int batchId = tileId / tilePerBatch;
    int headTId  = tileId % tilePerBatch;

    unsigned int kvHeadIdx = headTId * kvHeadsInTile;
    unsigned int qoHeadIdx = headTId * numHeadsInTile;

    AscendC::GlobalTensor<int32_t> gActualKvseqlen;
    gActualKvseqlen.SetGlobalBuffer((__gm__ int32_t *)(actualKvseqlen));
    int maxKvSeqLen = -1;
    for(int i = 0; i < (int)batch; i++){
        maxKvSeqLen = maxKvSeqLen > gActualKvseqlen.GetValue(i) ? maxKvSeqLen : gActualKvseqlen.GetValue(i);
    }
    faTilingData->maxKvSeqlen = maxKvSeqLen;

    int blockIdx = get_block_idx();

    __gm__ uint8_t *qTile = q + qoHeadIdx * embeddingSize * sizeof(uint16_t);
    __gm__ uint8_t *oTile = o + qoHeadIdx * embeddingSize * sizeof(uint16_t);
    __gm__ uint8_t *kTile = k + kvHeadIdx * embeddingSize * sizeof(uint16_t);
    __gm__ uint8_t *vTile = v + kvHeadIdx * embeddingSize * sizeof(uint16_t);
    __gm__ uint8_t *sTile = s + blockIdx * 131072 * sizeof(float) * 3;
    __gm__ uint8_t *pTile = p + blockIdx * 131072 * sizeof(uint16_t) * 3;
    __gm__ uint8_t *oTempTile = oTemp + blockIdx * 131072 * sizeof(float) * 3;
    __gm__ uint8_t *oUpdateTile = oUpdate + blockIdx * 131072 * sizeof(float) * 3;

    FAInfer::Params params{qTile, kTile, vTile, mask, blockTables, actualQseqlen, actualKvseqlen,
                            oTile, sTile, pTile, oTempTile, oUpdateTile, (__gm__ uint8_t*)faTilingData, batchId};

    FAInfer flashAttnInfer;
    pk_runtime::OperatorWait(sysArgs);
    flashAttnInfer(params);
}

extern "C" __global__ __aicore__ void tiled_fai_mk(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_fai_mk_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
