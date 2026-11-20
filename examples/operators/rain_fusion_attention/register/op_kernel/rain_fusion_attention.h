
#ifndef ASCEND_OPS_RAIN_FUSION_ATTENTION_MK_H_
#define ASCEND_OPS_RAIN_FUSION_ATTENTION_MK_H_
 
#include "kernel_operator.h"
#include "../op_host/rain_fusion_attention_tiling.h"
#include "kernel_common.hpp"
 
using namespace AscendC;
using namespace NpuArch;
using namespace RfaKenelCommon;
 
namespace Mega {
 
struct RainFusionMkParams {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR selectIdx;
    GM_ADDR selectNumIdx;
    GM_ADDR blockShape;
    GM_ADDR actualQSeqLen;
    GM_ADDR actualKvSeqLen;

    GM_ADDR workspaceS;
    GM_ADDR workspaceP;
    GM_ADDR workspaceOTmp;
    GM_ADDR workspaceOUpdate;
    GM_ADDR blockTable;

    GM_ADDR debugBuf;
    
    GM_ADDR y;
    GM_ADDR mask;
};

struct DebugRecord {
    uint32_t magic;
    uint32_t phase;
    uint32_t tileId;
    uint32_t rawCoreIdx;
    uint32_t blockIdx;
    uint32_t subIdx;
    uint32_t kvSIdx;
    uint32_t stackSeqCount;
    uint32_t curStackTileMod;
    uint32_t line;
    uint32_t reserved0;
    uint32_t reserved1;
};
 
template <
    class BlockMmadQK,
    class BlockMmadPV,
    class EpilogueOnlineSoftmax,
    class EpilogueRescaleO,
    bool PAGED_CACHE_FLAG = false,
    uint32_t QUERY_LAYOUT = 0,
    uint32_t KV_CACHE_LAYOUT = 0>
class RainFusionAttentionMkKernel {
public:
    using ArchTag = typename BlockMmadQK::ArchTag;
    using ElementQ = typename BlockMmadQK::ElementA;
    using LayoutQ = typename BlockMmadQK::LayoutA;
    using ElementK = typename BlockMmadQK::ElementB;
    using LayoutK = typename BlockMmadQK::LayoutB;
    using ElementS = typename BlockMmadQK::ElementC;
    using LayoutS = typename BlockMmadQK::LayoutC;
 
    using ElementP = typename BlockMmadPV::ElementA;
    using LayoutP = typename BlockMmadPV::LayoutA;
    using ElementV = typename BlockMmadPV::ElementB;
    using LayoutV = typename BlockMmadPV::LayoutB;
 
    using ElementO = typename EpilogueRescaleO::ElementOutput;
    using LayoutO = typename EpilogueRescaleO::LayoutOutput;
    using ElementOTmp = typename EpilogueRescaleO::ElementInput;
    using LayoutOTmp = typename EpilogueRescaleO::LayoutInput;
    using ElementLse = typename EpilogueRescaleO::ElementLse;
    using LayoutLse = typename EpilogueRescaleO::LayoutLse;
    using ElementUpdate = typename EpilogueRescaleO::ElementUpdate;
    using LayoutUpdate = typename EpilogueRescaleO::LayoutUpdate;
 
    __aicore__ inline RainFusionAttentionMkKernel() {}
 
    
    __aicore__ inline void ProcessOneTile(
        const RainFusionMkParams &params,
        const RainFusionForwardTilingData &tiling,
        uint32_t tileId,
        uint32_t tileNum)
    {
    
        uint32_t qHeads = tiling.numHeads;
        uint32_t kvHeads = tiling.numKvHeads;
        uint32_t embed = tiling.headDim;
        uint32_t totalQToken = tiling.totalQToken;
        uint32_t totalKvToken = tiling.totalKvToken;
    
        uint32_t pagedBlockSize = BASIC_BLOCK_SIZE;
        uint32_t maxKvBlockNum = tiling.maxKvBlockNum;
        uint32_t qBlockX = tiling.blockShapeX;
        uint32_t qBlockY = tiling.blockShapeY;
        uint32_t qBlockInX = (qBlockX + BASIC_BLOCK_SIZE - 1) / BASIC_BLOCK_SIZE;
    
        ElementS scaleValue = static_cast<ElementS>(BitsToFloat(tiling.scaleValueBits));
    
        GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ *)params.q);
        GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK *)params.k);
        GlobalTensor<ElementV> gV;
        gV.SetGlobalBuffer((__gm__ ElementV *)params.v);
    
        GlobalTensor<int64_t> gSelectIdx;
        gSelectIdx.SetGlobalBuffer((__gm__ int64_t *)params.selectIdx);
        GlobalTensor<int64_t> gSelectNumIdx;
        gSelectNumIdx.SetGlobalBuffer((__gm__ int64_t *)params.selectNumIdx);
    
        GlobalTensor<int32_t> gBlockTable;
        gBlockTable.SetGlobalBuffer((__gm__ int32_t *)params.blockTable);
    
        GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO *)params.y);
        uint32_t rawCoreIdx = GetBlockIdx();

        #ifdef __DAV_C220_VEC__
        // rawCoreIdx = GetBlockIdx() / GetSubBlockNum();
        uint32_t blockIdx = GetBlockIdx();
        uint32_t subNum = GetSubBlockNum();
        uint32_t subIdx = blockIdx % subNum;

        rawCoreIdx = blockIdx / subNum;
        #endif
        
        GM_ADDR workspaceS =
            params.workspaceS +
            static_cast<uint64_t>(rawCoreIdx) * WORKSPACE_BLOCK_SIZE_DB * (PRE_LAUNCH + 1) * sizeof(ElementS);
        GM_ADDR workspaceP =
            params.workspaceP +
            static_cast<uint64_t>(rawCoreIdx) * WORKSPACE_BLOCK_SIZE_DB * (PRE_LAUNCH + 1) * sizeof(ElementP);
        GM_ADDR workspaceOTmp =
            params.workspaceOTmp +
            static_cast<uint64_t>(rawCoreIdx) * WORKSPACE_BLOCK_SIZE_DB * (PRE_LAUNCH + 1) * sizeof(ElementOTmp);
        GM_ADDR workspaceOUpdate =
            params.workspaceOUpdate +
            static_cast<uint64_t>(rawCoreIdx) * WORKSPACE_BLOCK_SIZE_DB * (PRE_LAUNCH + 1) * sizeof(ElementUpdate);
        
        GlobalTensor<ElementS> gS;
        gS.SetGlobalBuffer((__gm__ ElementS *)workspaceS);
        
        GlobalTensor<ElementP> gP;
        gP.SetGlobalBuffer((__gm__ ElementP *)workspaceP);
        
        GlobalTensor<ElementOTmp> gOTmp;
        gOTmp.SetGlobalBuffer((__gm__ ElementOTmp *)workspaceOTmp);
        
        GlobalTensor<ElementUpdate> gOUpdate;
        gOUpdate.SetGlobalBuffer((__gm__ ElementUpdate *)workspaceOUpdate);
        
    #ifdef __DAV_C220_CUBE__
        SetCubeFlags();
        static constexpr uint32_t L1_QK_SIZE =
            BlockMmadQK::L1TileShape::M * BlockMmadQK::L1TileShape::K * sizeof(ElementQ) +
            BlockMmadQK::L1TileShape::N * BlockMmadQK::L1TileShape::K * sizeof(ElementK) * 2;
        BlockMmadQK blockMmadQK(resource);
        BlockMmadPV blockMmadPV(resource, L1_QK_SIZE);
    #endif
    
    #ifdef __DAV_C220_VEC__
        SetVectorFlags();
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, scaleValue);
        EpilogueRescaleO epilogueRescaleO(resource);
    #endif
    
        uint32_t coreIdx = GetBlockIdx();
    #ifdef __DAV_C220_VEC__
        coreIdx = GetBlockIdx() / GetSubBlockNum();
    #endif
        
        // 相邻token偏移多少
        uint64_t strideQO = static_cast<uint64_t>(qHeads) * embed;
        uint64_t strideKV = static_cast<uint64_t>(kvHeads) * embed;
        uint32_t embedRound = AlignUp<uint32_t>(embed, BLOCK_SIZE);
        uint32_t groupSize = qHeads / kvHeads;
    
        // Framework regular tiling for y: [totalQToken, qHeads, embed]
        // TileSize must be [128, 1, embed], so D tile count is 1.
        //dim 不切
        uint32_t qSBlockIdx = tileId / qHeads;
        uint32_t qHeadIdx = tileId - qSBlockIdx * qHeads;

        // 当前所在token位
        uint32_t qSeqOffset = qSBlockIdx * BASIC_BLOCK_SIZE;
        if (qSeqOffset >= totalQToken) {
            return;
        }
    
        uint32_t qSBlockSize = totalQToken - qSeqOffset;
        if (qSBlockSize > BASIC_BLOCK_SIZE) {
            qSBlockSize = BASIC_BLOCK_SIZE;
        }

        // qXIdx 表示位于第几个大块中
        uint32_t qXIdx = qSBlockIdx / qBlockInX;
        //qXInnerIdx余下几个小块
        uint32_t qXInnerIdx = qSBlockIdx - qXIdx * qBlockInX;
        (void)qXInnerIdx;
    
        uint32_t kvHeadIdx = qHeadIdx / groupSize;
        uint32_t qNBlockSize = 1;
        uint32_t rowNum = qSBlockSize * qNBlockSize; // qtoken数 *  qhead数 [rowNum,headdim] 表示参与计算的行数
    
        // select_idx shape is [QBigBlockCount, qHeads, maxKvBlockNum].
        uint32_t curSelectIdx = qXIdx * qHeads + qHeadIdx;
        uint32_t curSelectNum = static_cast<uint32_t>(gSelectNumIdx.GetValue(curSelectIdx));
        if (curSelectNum == 0) {
            return;
        }

        //处理k方向
        uint32_t kvSeqlen = totalKvToken;
        uint32_t kvYBlockNum = (kvSeqlen + qBlockY - 1) / qBlockY;

        //Q block选中的对应的最后一个KV block的编号
        uint32_t lastSelectIdx = static_cast<uint32_t>(
            static_cast<int32_t>(gSelectIdx.GetValue(curSelectIdx * maxKvBlockNum + curSelectNum - 1)));

        // 最后一个块 大小可能不能填满qBlockY
        uint32_t curKvSeqLen = (lastSelectIdx == kvYBlockNum - 1 && kvSeqlen % qBlockY != 0)
            ? qBlockY * (curSelectNum - 1) + kvSeqlen % qBlockY
            : qBlockY * curSelectNum;
    
        uint64_t gmOffsetQ = static_cast<uint64_t>(qSeqOffset) * strideQO + qHeadIdx * embed;
        uint64_t gmOffsetO = static_cast<uint64_t>(qSeqOffset) * strideQO + qHeadIdx * embed;
        // 所以单个 token 内、第 kvHeadIdx 个 head 的数据起始位置就是该 token 行内的 kvHeadIdx * embed 偏移
        uint64_t gmOffsetK = kvHeadIdx * embed;
        uint64_t gmOffsetV = kvHeadIdx * embed;

        // 当前选中的kv token包含多少个 kv小块
        uint32_t kvSLoopNumTotal = (curKvSeqLen + pagedBlockSize - 1) / pagedBlockSize;
        //每次最多处理多少个 kv block
        uint32_t blockStackNum = MAX_KV_STACK_LEN / pagedBlockSize;
        //用于layout中 kv token长度 = MAX_KV_STACK_LEN
        uint32_t stackSeqTilePad = blockStackNum * pagedBlockSize;
        uint32_t preKVNum = PRE_LAUNCH * blockStackNum;
        int32_t stackSeqCount = 0;
    
    #ifdef __DAV_C220_CUBE__
        LayoutQ layoutQTemp(rowNum, embed);
        LayoutK layoutKTemp(strideKV, blockStackNum * pagedBlockSize);
        LayoutV layoutVTemp(blockStackNum * pagedBlockSize, strideKV);
        blockMmadQK.loadQGM(gQ[gmOffsetQ], layoutQTemp, rowNum, qNBlockSize, strideQO);
    #endif
    
        for (uint32_t kvSIdx = 0; kvSIdx < kvSLoopNumTotal + preKVNum; kvSIdx += blockStackNum) {
            if (kvSIdx < kvSLoopNumTotal) {
                //stackSeqTile当前这一次循环（当前 stack）要处理的 KV 长度
                uint32_t stackSeqTile = curKvSeqLen - kvSIdx * pagedBlockSize;
                if (stackSeqTile >= pagedBlockSize * blockStackNum) {
                    stackSeqTile = pagedBlockSize * blockStackNum;
                }
                // stackSeqCount记录大循环次数，用于计算应该写进环形缓存的哪一个槽位。环形缓冲区大小是 (PRE_LAUNCH + 1)
                uint32_t curStackTileMod = stackSeqCount % (PRE_LAUNCH + 1);
                // uint64_t workspaceBase =
                //     static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB * (PRE_LAUNCH + 1);
                //QK 输出写入位置
                uint64_t gmOffsetS = static_cast<uint64_t>(curStackTileMod) * WORKSPACE_BLOCK_SIZE_DB;

                // M N K
                GemmCoord actualBlockShapeQK{rowNum, stackSeqTile, embed};
                LayoutS layOutS(rowNum, stackSeqTile, stackSeqTilePad);
    
    #ifdef __DAV_C220_CUBE__
                // WriteTrace(params.debugBuf, 10, tileId, rawCoreIdx, kvSIdx, stackSeqCount, curStackTileMod, __LINE__);
                blockMmadQK(gQ[gmOffsetQ],
                    gK[gmOffsetK],
                    gS[gmOffsetS],
                    gBlockTable[0],
                    gSelectIdx[curSelectIdx * maxKvBlockNum],
                    layoutQTemp,
                    layoutKTemp,
                    layOutS,
                    actualBlockShapeQK,
                    kvSIdx,
                    kvSLoopNumTotal,
                    pagedBlockSize,
                    strideKV,
                    qBlockY,
                    curSelectNum,
                    kvYBlockNum,
                    kvSeqlen);
                // WriteTrace(params.debugBuf, 11, tileId, rawCoreIdx, kvSIdx, stackSeqCount, curStackTileMod, __LINE__);
                NpuArch::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
                // WriteTrace(params.debugBuf, 12, tileId, rawCoreIdx, kvSIdx, stackSeqCount, curStackTileMod, __LINE__);

    #endif
    
    #ifdef __DAV_C220_VEC__
                LayoutP layOutP(rowNum, stackSeqTile, stackSeqTilePad);
                uint64_t gmOffsetP = gmOffsetS;

                // WriteTrace(params.debugBuf, 20, tileId, rawCoreIdx, kvSIdx, stackSeqCount, curStackTileMod, __LINE__);

                NpuArch::Arch::CrossCoreWaitFlag(qkReady);

                // WriteTrace(params.debugBuf, 21, tileId, rawCoreIdx, kvSIdx, stackSeqCount, curStackTileMod, __LINE__);
                epilogueOnlineSoftmax(gP[gmOffsetP],
                    gS[gmOffsetS],
                    layOutP,
                    layOutS,
                    actualBlockShapeQK,
                    (stackSeqCount == 0),
                    0,
                    qSBlockSize,
                    qNBlockSize,
                    curStackTileMod);
                // WriteTrace(params.debugBuf, 22, tileId, rawCoreIdx, kvSIdx, stackSeqCount, curStackTileMod, __LINE__);
                NpuArch::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
                // WriteTrace(params.debugBuf, 23, tileId, rawCoreIdx, kvSIdx, stackSeqCount, curStackTileMod, __LINE__);
                

    #endif
            }
    
            if (kvSIdx >= preKVNum) {
                uint32_t nowkvSIdx = kvSIdx - preKVNum;
                uint32_t stackSeqTile = curKvSeqLen - nowkvSIdx * pagedBlockSize;
                if (stackSeqTile >= pagedBlockSize * blockStackNum) {
                    stackSeqTile = pagedBlockSize * blockStackNum;
                }
                //生产者写在前面的槽，消费者读在落后 PRE_LAUNCH 步的那个槽，靠取模让槽位号循环复用，同时通过这个偏移量保证消费者读到的永远是"已经被生产者填好"的数据，不会读到尚未写入或者被未来写覆盖的位置。
                uint32_t curStackTileMod = (stackSeqCount - PRE_LAUNCH) % (PRE_LAUNCH + 1);
                // uint64_t workspaceBase =
                //     static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB * (PRE_LAUNCH + 1);
                uint64_t gmOffsetOTmp = static_cast<uint64_t>(curStackTileMod) * WORKSPACE_BLOCK_SIZE_DB;
                //M N K
                GemmCoord actualBlockShapePV{rowNum, embed, stackSeqTile};
                LayoutOTmp layoutOTmp(rowNum, embed, embedRound);
    
    #ifdef __DAV_C220_CUBE__
                LayoutP layoutPTemp(rowNum, stackSeqTile, stackSeqTilePad);
                uint64_t gmOffsetP = static_cast<uint64_t>(curStackTileMod) * WORKSPACE_BLOCK_SIZE_DB;
                
                // WriteTrace(params.debugBuf, 30, tileId, rawCoreIdx, nowkvSIdx, stackSeqCount, curStackTileMod, __LINE__);
                blockMmadPV(gP[gmOffsetP],
                    gV[gmOffsetV],
                    gOTmp[gmOffsetOTmp],
                    gBlockTable[0],
                    gSelectIdx[curSelectIdx * maxKvBlockNum],
                    layoutPTemp,
                    layoutVTemp,
                    layoutOTmp,
                    actualBlockShapePV,
                    nowkvSIdx,
                    kvSLoopNumTotal,
                    pagedBlockSize,
                    kvSeqlen,
                    strideKV,
                    blockStackNum,
                    softmaxReady,
                    qBlockY,
                    curSelectNum,
                    kvYBlockNum);
                // WriteTrace(params.debugBuf, 31, tileId, rawCoreIdx, nowkvSIdx, stackSeqCount, curStackTileMod, __LINE__);
                NpuArch::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
                // WriteTrace(params.debugBuf, 32, tileId, rawCoreIdx, nowkvSIdx, stackSeqCount, curStackTileMod, __LINE__);


    #endif
    
    #ifdef __DAV_C220_VEC__
                LayoutO layoutO(totalQToken, qHeads * embed);
                LayoutUpdate layoutUpdate(rowNum, embed, embedRound);
                uint64_t gmOffsetUpdate =0;

                // WriteTrace(params.debugBuf, 40, tileId, rawCoreIdx, nowkvSIdx, stackSeqCount, curStackTileMod, __LINE__);
                NpuArch::Arch::CrossCoreWaitFlag(pvReady);
                // WriteTrace(params.debugBuf, 41, tileId, rawCoreIdx, nowkvSIdx, stackSeqCount, curStackTileMod, __LINE__);

                epilogueRescaleO(gO[gmOffsetO],
                    gOTmp[gmOffsetOTmp],
                    gOUpdate[gmOffsetUpdate],
                    layoutO,
                    layoutOTmp,
                    layoutUpdate,
                    actualBlockShapePV,
                    qSBlockSize,
                    qNBlockSize,
                    (stackSeqCount - PRE_LAUNCH == 0),
                    nowkvSIdx + blockStackNum >= kvSLoopNumTotal,
                    curStackTileMod);
                // WriteTrace(params.debugBuf, 42, tileId, rawCoreIdx, nowkvSIdx, stackSeqCount, curStackTileMod, __LINE__);
               
    #endif
            }
    
            ++stackSeqCount;
        }
#ifdef __DAV_C220_CUBE__
        WaitCubeFlags();
#endif

#ifdef __DAV_C220_VEC__
        WaitVectorFlags();
#endif
    
        PipeBarrier<PIPE_ALL>();
    }
 
private:

    __aicore__ inline void WriteTrace(
        GM_ADDR debugBuf,
        uint32_t phase,
        uint32_t tileId,
        uint32_t rawCoreIdx,
        uint32_t kvSIdx,
        uint32_t stackSeqCount,
        uint32_t curStackTileMod,
        uint32_t line)
    {
        if (debugBuf == nullptr) {
            return;
        }

        uint32_t blockIdx = AscendC::GetBlockIdx();

        uint32_t subIdx = 0;
    #ifdef __DAV_C220_VEC__
        subIdx = AscendC::GetSubBlockIdx();
    #endif

        // 每个 tile/core/phase 写固定位置，避免 atomic。
        uint32_t idx =
            (tileId % 64) * 64 +
            (rawCoreIdx % 24) * 2 +
            (phase % 2);

        __gm__ DebugRecord *records =
            reinterpret_cast<__gm__ DebugRecord *>(debugBuf);

        records[idx].magic = 0x5A5AA5A5;
        records[idx].phase = phase;
        records[idx].tileId = tileId;
        records[idx].rawCoreIdx = rawCoreIdx;
        records[idx].blockIdx = blockIdx;
        records[idx].subIdx = subIdx;
        records[idx].kvSIdx = kvSIdx;
        records[idx].stackSeqCount = stackSeqCount;
        records[idx].curStackTileMod = curStackTileMod;
        records[idx].line = line;
    }
    __aicore__ inline static float BitsToFloat(uint32_t bits)
    {
        union {
            uint32_t u;
            float f;
        } caster;
        caster.u = bits;
        return caster.f;
    }
 
    __aicore__ inline static uint32_t GetQSeqLen(
        GlobalTensor<int64_t> &seqLens, uint32_t batchIdx, uint32_t useUniform, uint32_t maxSeqLen)
    {
        return useUniform ? maxSeqLen : static_cast<uint32_t>(static_cast<int64_t>(seqLens.GetValue(batchIdx)));
    }
 
    __aicore__ inline static uint32_t GetKvSeqLen(
        GlobalTensor<int64_t> &seqLens, uint32_t batchIdx, uint32_t useUniform, uint32_t maxSeqLen)
    {
        return useUniform ? maxSeqLen : static_cast<uint32_t>(static_cast<int64_t>(seqLens.GetValue(batchIdx)));
    }
 
#ifdef __DAV_C220_CUBE__
    __aicore__ inline void SetCubeFlags()
    {
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
    }
    __aicore__ inline void WaitCubeFlags()
    {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);

        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
    }
#endif
 
#ifdef __DAV_C220_VEC__
    __aicore__ inline void SetVectorFlags()
    {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    __aicore__ inline void WaitVectorFlags()
    {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    }
#endif
 
private:
    NpuArch::Arch::Resource<ArchTag> resource;
    NpuArch::Arch::CrossCoreFlag qkReady{QK_READY_ID};
    NpuArch::Arch::CrossCoreFlag softmaxReady{SOFTMAX_READY_ID};
    NpuArch::Arch::CrossCoreFlag pvReady{PV_READY_ID};
};
 
} // namespace Mega
 
#endif // ASCEND_OPS_RAIN_FUSION_ATTENTION_MK_H_