#ifndef CONCAT_D_H
#define CONCAT_D_H

#include "kernel_operator.h"
#include "../op_host/concat_D_tiling.h"

using namespace AscendC;

template <typename T>
class KernelConcatD {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const __gm__ ConcatOpTilingData* tiling,
                                uint16_t tId, uint16_t tCnt)
    {
        totalRows = tiling->totalRows;
        x1Col = tiling->x1Col;
        x2Col = tiling->x2Col;
        yCol = tiling->yCol;
        blockRows = tiling->blockRows;

        rowStart = tId * blockRows;
        if (rowStart >= totalRows) {
            rowWork = 0;
            return;
        } else {
            rowWork = (rowStart + blockRows > totalRows) ? (totalRows - rowStart) : blockRows;
        }

        ubFactor = 2048;

        x1Gm.SetGlobalBuffer((__gm__ T*)x1 + rowStart * x1Col, rowWork * x1Col);
        x2Gm.SetGlobalBuffer((__gm__ T*)x2 + rowStart * x2Col, rowWork * x2Col);
        yGm.SetGlobalBuffer((__gm__ T*)y + rowStart * yCol, rowWork * yCol);

        uint32_t alignedBytes = (ubFactor * sizeof(T) + 31) / 32 * 32;
        pipe.InitBuffer(inQueueX, 2, alignedBytes);
    }

    __aicore__ inline void Process()
    {
        if (rowWork == 0) {
            PipeBarrier<PIPE_ALL>();
            return;
        }

        for (uint32_t r = 0; r < rowWork; r++) {
            
            uint32_t j_max_x1 = (x1Col + ubFactor - 1) / ubFactor;
            for (uint32_t j = 0; j < j_max_x1; j++) {
                uint32_t currChunk = (j + 1 == j_max_x1) ? (x1Col - j * ubFactor) : ubFactor;
                
                uint32_t x1GmOffset = r * x1Col + j * ubFactor;
                uint32_t yGmOffset  = r * yCol + j * ubFactor;

                LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
                
                DataCopy(xLocal, x1Gm[x1GmOffset], currChunk);
                PipeBarrier<PIPE_ALL>();
                DataCopy(yGm[yGmOffset], xLocal, currChunk);
                
                inQueueX.FreeTensor(xLocal);
                PipeBarrier<PIPE_MTE3>(); 
            }

            uint32_t j_max_x2 = (x2Col + ubFactor - 1) / ubFactor;
            for (uint32_t j = 0; j < j_max_x2; j++) {
                uint32_t currChunk = (j + 1 == j_max_x2) ? (x2Col - j * ubFactor) : ubFactor;
                
                uint32_t x2GmOffset = r * x2Col + j * ubFactor;
                uint32_t yGmOffset  = r * yCol + x1Col + j * ubFactor; 

                LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
                
                DataCopy(xLocal, x2Gm[x2GmOffset], currChunk);
                PipeBarrier<PIPE_ALL>();
                DataCopy(yGm[yGmOffset], xLocal, currChunk);
                
                inQueueX.FreeTensor(xLocal);
                PipeBarrier<PIPE_MTE3>(); 
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX;

    GlobalTensor<T> x1Gm, x2Gm, yGm;
    uint32_t totalRows, x1Col, x2Col, yCol, blockRows, rowWork, rowStart;
    uint32_t ubFactor; 
};


#endif // CONCAT_D_H