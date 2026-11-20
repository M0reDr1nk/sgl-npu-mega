/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASCEND_OPS_RMS_NORM_FORWARD_RMS_NORM_H_
#define ASCEND_OPS_RMS_NORM_FORWARD_RMS_NORM_H_
#include "rms_norm_base.h"

using namespace AscendC;

template <typename T>
class KernelRmsNorm {
public:
    __aicore__ inline KernelRmsNorm() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma,
                                GM_ADDR y, GM_ADDR rstd,
                                uint32_t numRow_,
                                uint32_t numCol_,
                                uint32_t stride_,
                                uint32_t offset_,
                                uint32_t blockFactor_,
                                uint32_t rowFactor_,
                                uint32_t ubFactor_,
                                float epsilon_,
                                float avgFactor_,
                                uint32_t tileSize_,
                                int64_t current_work_idx_, //tileId
                                int64_t total_row_num_) // tileCnt
    {
        this->numRow = numRow_; // batch_size*head_num
        this->numCol = numCol_; // head_dim
        this->stride = stride_; // num_head*head_dim
        this->offset = offset_; // input offset for Q/K norm
        this->blockFactor = blockFactor_; // head_num
        this->rowFactor = rowFactor_; 
        this->ubFactor = ubFactor_; 
        this->epsilon = epsilon_;
        this->avgFactor = (numCol == 0) ? 0.0f : 1.0f / numCol;
        this->tileSize = tileSize_;
        this->head_num = blockFactor_ / tileSize_;
        if (current_work_idx_ < total_row_num_ - 1) { 
            this->row_work = blockFactor; //head_num*tileSize
        } else if (current_work_idx_ == total_row_num_ - 1) {
            this->row_work = numRow - (total_row_num_ - 1) * blockFactor; //这个就是不到一个tileSize: 最后的几个batch*head_num
             //最后的几个tile_size
        } else {}
        this->tileSize_final = this->row_work / head_num; 
        // get start index for current core, core parallel
        xGm.SetGlobalBuffer((__gm__ T*)x + offset + current_work_idx_ * stride * tileSize, stride * tileSize_final); //这个就是需要全部的信息 4*5120
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma, numCol); 
        yGm.SetGlobalBuffer((__gm__ T*)y + current_work_idx_ * blockFactor * numCol, row_work * numCol);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd + current_work_idx_ * blockFactor, tileSize_final * head_num);

        // pipe alloc memory to queue, the unit is Bytes
        pipe.InitBuffer(inQueueX, RMS_BUFFER_NUM, ubFactor * sizeof(T));
        pipe.InitBuffer(inQueueGamma, RMS_BUFFER_NUM, ubFactor * sizeof(T));
        pipe.InitBuffer(outQueueY, RMS_BUFFER_NUM, ubFactor * sizeof(T));
        pipe.InitBuffer(outQueueRstd, RMS_BUFFER_NUM, rowFactor * sizeof(float));

        if constexpr (RmsNormTypeCheck<T, half>::value || RmsNormTypeCheck<T, bfloat16_t>::value) {
            pipe.InitBuffer(x_fp32_buf, ubFactor * sizeof(float));
        }
        pipe.InitBuffer(sqx_buf, ubFactor * sizeof(float));
        pipe.InitBuffer(reduce_fp32_buf, NUM_PER_REP_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        //row_work ： 当前需要计算的行数， rowFactor ： 并行计算的行数 ： 原先是row_work是需要处理的headNum。然后rowFactor = 64 。原先是16/64=0 = io_max
        // 这里需要现在最外面包一层按照每个4个batch来进行实现。x0 = 每个就是stride来进行实现。
        CopyInGamma();
        LocalTensor<T> gammaLocal = inQueueGamma.DeQue<T>();
        for (uint64_t i_i = 0; i_i < tileSize_final; i_i++){ //针对每个batch
            uint64_t batch_biasX = i_i * stride; //每个batch的偏移：这里就是需要进行确定的内容。: 每个batch之间偏移2560
            uint64_t batch_biasY = i_i * int(row_work*numCol/tileSize_final); //每个处理的就是：每个batch之间偏移： headNum   
            HeadProcess(batch_biasX, batch_biasY, gammaLocal);
        }
        inQueueGamma.FreeTensor(gammaLocal);
    }

    __aicore__ inline void HeadProcess(uint64_t batch_biasX, uint64_t batch_biasY, LocalTensor<T>& gammaLocal) 
    { //这个是每个batch的处理
        
        uint32_t i_o_max = CeilDiv((row_work/tileSize_final), rowFactor); //16 ， 64 之间进行结果是1
        uint32_t row_tail = int(row_work /tileSize_final) - (i_o_max - 1) * rowFactor;  // head_num : 16
        for (uint64_t i_o = 0; i_o < i_o_max - 1; i_o++) {
            SubProcess(i_o, rowFactor, gammaLocal, batch_biasX, batch_biasY);
        }
        SubProcess(i_o_max - 1, row_tail, gammaLocal, batch_biasX, batch_biasY);  //所以就是处理16个head的值：
    }

    __aicore__ inline void SubProcess(uint64_t i_o, uint32_t calc_row_num, LocalTensor<T>& gammaLocal, uint64_t batch_biasX, uint64_t batch_biasY)
    {
        LocalTensor<float> rstdLocal = outQueueRstd.AllocTensor<float>();
        outQueueRstd.EnQue(rstdLocal);
        for (uint64_t i_i = 0; i_i < calc_row_num; i_i++) {  //这个是reduce里面每个头去做实现。calc_row_num = 16. 然后：rowFactor =64 . i_o = 0: 也就是每个头的numCol：这里就是按照每个头进行实际的计算
            uint64_t gm_biasX = batch_biasX + (i_o * rowFactor + i_i) * numCol;
            uint64_t gm_biasY = batch_biasY + (i_o * rowFactor + i_i) * numCol;
            CopyIn(gm_biasX);
            Compute(i_i, gammaLocal, rstdLocal);
            CopyOutY(gm_biasY);
        }
        CopyOutRstd();
    }
private:
    __aicore__ inline void CopyIn(uint64_t gm_bias)
    {
        LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
        DataCopyCustom<T>(xLocal, xGm[gm_bias], numCol);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T> gammaLocal = inQueueGamma.AllocTensor<T>();
        DataCopyCustom<T>(gammaLocal, gammaGm, numCol);
        inQueueGamma.EnQue(gammaLocal);
    }

    __aicore__ inline void Compute(uint32_t inner_progress, LocalTensor<half> gammaLocal, LocalTensor<float> rstdLocal)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<float> x_fp32 = x_fp32_buf.Get<float>();
        LocalTensor<float> sqx = sqx_buf.Get<float>();
        LocalTensor<float> reduce_buf_local = reduce_fp32_buf.Get<float>();

        Cast(x_fp32, xLocal, RoundMode::CAST_NONE, numCol);
        inQueueX.FreeTensor(xLocal);
        AscendC::PipeBarrier<PIPE_V>();

        Mul(sqx, x_fp32, x_fp32, numCol);
        AscendC::PipeBarrier<PIPE_V>();

        Muls(sqx, sqx, avgFactor, numCol);
        AscendC::PipeBarrier<PIPE_V>();

        ReduceSumCustom(sqx, sqx, reduce_buf_local, numCol);
        AscendC::PipeBarrier<PIPE_V>();
        Adds(sqx, sqx, epsilon, 1);
        AscendC::PipeBarrier<PIPE_V>();

        Sqrt(sqx, sqx, 1);
        Duplicate(reduce_buf_local, ONE, 1);
        AscendC::PipeBarrier<PIPE_V>();
        Div(sqx, reduce_buf_local, sqx, 1);
        AscendC::PipeBarrier<PIPE_V>();
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        float rstdValue = sqx.GetValue(0);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        rstdLocal.SetValue(inner_progress, rstdValue);
        AscendC::PipeBarrier<PIPE_V>();
        Muls(x_fp32, x_fp32, rstdValue, numCol);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        Cast(yLocal, x_fp32, RoundMode::CAST_NONE, numCol);
        AscendC::PipeBarrier<PIPE_V>();
        Mul(yLocal, gammaLocal, yLocal, numCol);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY.EnQue<half>(yLocal);
    }

    __aicore__ inline void Compute(uint32_t inner_progress, LocalTensor<float> gammaLocal, LocalTensor<float> rstdLocal)
    {
        LocalTensor<float> xLocal = inQueueX.DeQue<float>();
        LocalTensor<float> sqx = sqx_buf.Get<float>();
        LocalTensor<float> reduce_buf_local = reduce_fp32_buf.Get<float>();
        Mul(sqx, xLocal, xLocal, numCol);
        AscendC::PipeBarrier<PIPE_V>();

        Muls(sqx, sqx, avgFactor, numCol);
        AscendC::PipeBarrier<PIPE_V>();

        ReduceSumCustom(sqx, sqx, reduce_buf_local, numCol);
        AscendC::PipeBarrier<PIPE_V>();
        Adds(sqx, sqx, epsilon, 1);
        AscendC::PipeBarrier<PIPE_V>();

        Sqrt(sqx, sqx, 1);
        Duplicate(reduce_buf_local, ONE, 1);
        AscendC::PipeBarrier<PIPE_V>();
        Div(sqx, reduce_buf_local, sqx, 1);
        AscendC::PipeBarrier<PIPE_V>();
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        float rstdValue = sqx.GetValue(0);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        rstdLocal.SetValue(inner_progress, rstdValue);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<float> yLocal = outQueueY.AllocTensor<float>();
        Muls(yLocal, xLocal, rstdValue, numCol);
        inQueueX.FreeTensor(xLocal);
        AscendC::PipeBarrier<PIPE_V>();
        Mul(yLocal, gammaLocal, yLocal, numCol);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY.EnQue<float>(yLocal);
    }

    __aicore__ inline void Compute(uint32_t inner_progress,
                                   LocalTensor<bfloat16_t> gammaLocal,
                                   LocalTensor<float> rstdLocal)
    {
        LocalTensor<bfloat16_t> xLocal = inQueueX.DeQue<bfloat16_t>();
        LocalTensor<float> x_fp32 = x_fp32_buf.Get<float>();
        LocalTensor<float> sqx = sqx_buf.Get<float>();
        LocalTensor<float> reduce_buf_local = reduce_fp32_buf.Get<float>();

        // Cast x and cal x^2
        Cast(x_fp32, xLocal, RoundMode::CAST_NONE, numCol);
        inQueueX.FreeTensor(xLocal);
        AscendC::PipeBarrier<PIPE_V>();
        Mul(sqx, x_fp32, x_fp32, numCol);
        AscendC::PipeBarrier<PIPE_V>();

        // 1 / reduceDim * reducesum(x^2) + eps
        Muls(sqx, sqx, avgFactor, numCol);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceSumCustom(sqx, sqx, reduce_buf_local, numCol);
        AscendC::PipeBarrier<PIPE_V>();
        Adds(sqx, sqx, epsilon, 1);
        AscendC::PipeBarrier<PIPE_V>();

        // Rstd = 1 / sqrt(1 / reduceDim * reducesum(x^2) + eps)
        Sqrt(sqx, sqx, 1);
        Duplicate(reduce_buf_local, ONE, 1);
        AscendC::PipeBarrier<PIPE_V>();
        Div(sqx, reduce_buf_local, sqx, 1);
        AscendC::PipeBarrier<PIPE_V>();
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        float rstdValue = sqx.GetValue(0);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        rstdLocal.SetValue(inner_progress, rstdValue);
        AscendC::PipeBarrier<PIPE_V>();

        // y_fp32 = x * Rstd * gamma
        Muls(x_fp32, x_fp32, rstdValue, numCol);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<bfloat16_t> yLocal = outQueueY.AllocTensor<bfloat16_t>();
        Cast(sqx, gammaLocal, RoundMode::CAST_NONE, numCol);    // gamma_fp32 reuse sqx
        AscendC::PipeBarrier<PIPE_V>();
        Mul(x_fp32, x_fp32, sqx, numCol);
        AscendC::PipeBarrier<PIPE_V>();

        
        // Cast y_fp32 to y
        Cast(yLocal, x_fp32, RoundMode::CAST_RINT, numCol);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY.EnQue<bfloat16_t>(yLocal);
    }

    __aicore__ inline void CopyOutY(uint64_t progress)
    {
        LocalTensor<T> yLocal = outQueueY.DeQue<T>();
        DataCopyCustom<T>(yGm[progress], yLocal, numCol);
        outQueueY.FreeTensor(yLocal);
    }

     __aicore__ inline void CopyOutRstd()
    {
        LocalTensor<float> rstdLocal = outQueueRstd.DeQue<float>();
        // Skip rstd copy-out since rstd output is not used
        outQueueRstd.FreeTensor(rstdLocal);
    }

private:
    TPipe pipe;
    // create queues for input, in this case depth is equal to buffer num
    TQue<QuePosition::VECIN, RMS_BUFFER_NUM> inQueueX, inQueueGamma;
    // create queues for output, in this case depth is equal to buffer num
    TQue<QuePosition::VECOUT, RMS_BUFFER_NUM> outQueueY, outQueueRstd;

    TBuf<TPosition::VECCALC> x_fp32_buf;
    TBuf<TPosition::VECCALC> sqx_buf;
    TBuf<TPosition::VECCALC> reduce_fp32_buf;
    GlobalTensor<T> xGm;
    GlobalTensor<T> gammaGm;
    GlobalTensor<T> yGm;
    GlobalTensor<float> rstdGm;

    uint32_t numRow;
    uint32_t numCol;
    uint32_t stride;
    uint32_t offset;
    uint32_t blockFactor; // number of calculations rows on each core
    uint32_t rowFactor;
    uint32_t ubFactor;
    float epsilon;
    float avgFactor;
    uint32_t tileSize, tileSize_final, head_num;
    uint32_t row_work = 1;
};
#endif // ASCEND_OPS_RMS_NORM_FORWARD_RMS_NORM_H_