/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCEND_OPS_RMS_NORM_FORWARD_RMS_NORM_SPLIT_D_H_
#define ASCEND_OPS_RMS_NORM_FORWARD_RMS_NORM_SPLIT_D_H_
#include "rms_norm_base.h"

using namespace AscendC;

constexpr int32_t ELE_PER_BLK = 8;

template <typename T>
class KernelRmsNormSplitD {
public:
    __aicore__ inline KernelRmsNormSplitD() {}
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
                                int64_t current_work_idx_,
                                int64_t total_row_num_)
    {
        this->numRow = numRow_;
        this->numCol = numCol_;
        this->stride = stride_;
        this->offset = offset_;
        this->blockFactor = blockFactor_;
        this->rowFactor = rowFactor_;
        this->ubFactor = ubFactor_;
        this->epsilon = epsilon_;
        this->avgFactor = (numCol == 0) ? 0.0f : 1.0f / numCol;

        if (current_work_idx_ < total_row_num_ - 1) {
            this->row_work = blockFactor;
        } else if (current_work_idx_ == total_row_num_ - 1) {
            this->row_work = numRow - (total_row_num_ - 1) * blockFactor;
        } else {}
        // get start index for current core, core parallel
        xGm.SetGlobalBuffer((__gm__ T*)x + offset + current_work_idx_ *stride, row_work * numCol);
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma, numCol);
        yGm.SetGlobalBuffer((__gm__ T*)y + current_work_idx_ * blockFactor * numCol, row_work * numCol);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd + current_work_idx_ * blockFactor, blockFactor);

        // pipe alloc memory to queue, the unit is Bytes
        pipe.InitBuffer(inQueueX, RMS_BUFFER_NUM, ubFactor * sizeof(T));
        pipe.InitBuffer(inQueueGamma, RMS_BUFFER_NUM, ubFactor * sizeof(T));
        pipe.InitBuffer(outQueueY, RMS_BUFFER_NUM, ubFactor * sizeof(T));
        pipe.InitBuffer(outQueueRstd, RMS_BUFFER_NUM, rowFactor * sizeof(float));

        if constexpr (RmsNormTypeCheck<T, half>::value || RmsNormTypeCheck<T, bfloat16_t>::value) {
            pipe.InitBuffer(x_fp32_buf, ubFactor * sizeof(float));
        }
        pipe.InitBuffer(sqx_buf, ubFactor * sizeof(float));
        pipe.InitBuffer(sum_buf, rowFactor * NUM_PER_BLK_FP32 * sizeof(float));
        pipe.InitBuffer(reduce_fp32_buf, NUM_PER_REP_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        uint32_t i_o_max = CeilDiv(row_work, rowFactor);
        uint32_t row_tail = row_work - (i_o_max - 1) * rowFactor;
        uint32_t j_max = CeilDiv(numCol, ubFactor);
        uint32_t col_tail = numCol - (j_max - 1) * ubFactor;
        for (uint32_t i_o = 0; i_o < i_o_max - 1; i_o++) {
            SubProcess(i_o, rowFactor, j_max, col_tail);
        }
        SubProcess(i_o_max - 1, row_tail, j_max, col_tail);
    }

    __aicore__ inline void SubProcess(uint32_t i_o, uint32_t calc_row_num, uint32_t j_max, uint32_t col_tail)
    {
        //当前为计算任务的第i_o部分，有calc_row_num个，每个向量被切成j_max块，每块ubFactor维，最后一块col_tail维
        LocalTensor<float> sumLocal = sum_buf.Get<float>();

        LocalTensor<float> rstdLocal = outQueueRstd.AllocTensor<float>();
        Duplicate(rstdLocal, (float)0.0, calc_row_num);
        //pipe_barrier(PIPE_V);
        for (uint32_t j = 0; j < j_max - 1; j++) {
            ComputeFormer(i_o, calc_row_num, j, rstdLocal, sumLocal, ubFactor);
        }
        // do tail
        ComputeFormer(i_o, calc_row_num, j_max - 1, rstdLocal, sumLocal, col_tail);
        ComputeRstd(rstdLocal, calc_row_num);

        for (uint32_t j = 0; j < j_max - 1; j++) {
            ComputeLatter(i_o, calc_row_num, j, rstdLocal, ubFactor);
        }
        ComputeLatter(i_o, calc_row_num, j_max - 1, rstdLocal, col_tail);
        outQueueRstd.EnQue<float>(rstdLocal);
        CopyOutRstd(i_o, calc_row_num);
    }
private:
    __aicore__ inline void CopyIn(uint64_t i_idx, uint64_t j_idx, uint32_t num)
    {
        LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
        DataCopyCustom<T>(xLocal, xGm[i_idx * stride + j_idx * ubFactor], num);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void ComputeFormer(uint64_t i_o_idx,
                                         uint32_t calc_row_num,
                                         uint64_t j_idx,
                                         LocalTensor<float>& rstdLocal,
                                         LocalTensor<float>& sumLocal,
                                         uint32_t num)
    {
        //当前为计算任务的第i_o_idx部分，有calc_row_num个，在计算向量的第j_idx部分，当前部分有num维
        //要计算每个向量的第j_idx部分的均方和，并存入rstd里
        for (uint32_t i_i = 0; i_i < calc_row_num; i_i++) {
            CopyIn(i_o_idx * rowFactor + i_i, j_idx, num);
            ComputeSum(i_i, sumLocal, num);
        }
        BlockReduceSumFP32(sumLocal, sumLocal, calc_row_num * NUM_PER_BLK_FP32);
        Add(rstdLocal, rstdLocal, sumLocal, calc_row_num);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeSum(uint32_t i_i_idx, LocalTensor<float>& sumLocal, uint32_t num)
    {
        LocalTensor<T> xLocal = inQueueX.DeQue<T>();
        LocalTensor<float> sqx = sqx_buf.Get<float>();
        LocalTensor<float> reduce_buf_local = reduce_fp32_buf.Get<float>();
        if constexpr (RmsNormTypeCheck<T, half>::value || RmsNormTypeCheck<T, bfloat16_t>::value) {
            LocalTensor<float> x_fp32 = x_fp32_buf.Get<float>();
            Cast(x_fp32, xLocal, RoundMode::CAST_NONE, num);
            inQueueX.FreeTensor(xLocal);
            AscendC::PipeBarrier<PIPE_V>();
            Mul(sqx, x_fp32, x_fp32, num);
        } else {
            Mul(sqx, xLocal, xLocal, num);
            inQueueX.FreeTensor(xLocal);
        }
        AscendC::PipeBarrier<PIPE_V>();
        Muls(sqx, sqx, avgFactor, num);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceSumFP32ToBlock(sumLocal[i_i_idx * ELE_PER_BLK],
                             sqx, reduce_buf_local, num);
    }

    __aicore__ inline void ComputeRstd(LocalTensor<float> rstdLocal, uint32_t num)
    {
        LocalTensor<float> reduce_buf_local = reduce_fp32_buf.Get<float>();
        Adds(rstdLocal, rstdLocal, epsilon, num);
        AscendC::PipeBarrier<PIPE_V>();
        Sqrt(rstdLocal, rstdLocal, num);
        Duplicate(reduce_buf_local, ONE, num);
        AscendC::PipeBarrier<PIPE_V>();
        Div(rstdLocal, reduce_buf_local, rstdLocal, num);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeLatter(uint64_t i_o_idx, uint32_t calc_row_num,
                                         uint64_t j_idx,
                                         LocalTensor<float>& rstdLocal,
                                         uint32_t num)
    {
        CopyInGamma(j_idx, num);
        LocalTensor<T> gammaLocal = inQueueGamma.DeQue<T>();
        for (uint64_t i_i = 0; i_i < calc_row_num; i_i++) {
            CopyIn(i_o_idx * rowFactor + i_i, j_idx, num);
            ComputeY(i_i, gammaLocal, rstdLocal, num);
            CopyOutY(i_o_idx * rowFactor + i_i, j_idx, num);
        }
        inQueueGamma.FreeTensor(gammaLocal);
    }

    __aicore__ inline void CopyInGamma(uint64_t j_idx, uint32_t num)
    {
        LocalTensor<T> gammaLocal = inQueueGamma.AllocTensor<T>();
        DataCopyCustom<T>(gammaLocal, gammaGm[j_idx * ubFactor], num);
        inQueueGamma.EnQue(gammaLocal);
    }

    __aicore__ inline void ComputeY(uint32_t i_i_idx,
                                    LocalTensor<half>& gammaLocal,
                                    LocalTensor<float>& rstdLocal,
                                    uint32_t num)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<float> x_fp32 = x_fp32_buf.Get<float>();
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        float rstdValue = rstdLocal.GetValue(i_i_idx);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        Cast(x_fp32, xLocal, RoundMode::CAST_NONE, num);
        inQueueX.FreeTensor(xLocal);
        AscendC::PipeBarrier<PIPE_V>();
        Muls(x_fp32, x_fp32, rstdValue, num);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        Cast(yLocal, x_fp32, RoundMode::CAST_NONE, num);
        AscendC::PipeBarrier<PIPE_V>();
        Mul(yLocal, gammaLocal, yLocal, num);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY.EnQue<half>(yLocal);
    }

    __aicore__ inline void ComputeY(uint32_t i_i_idx,
                                    LocalTensor<float>& gammaLocal,
                                    LocalTensor<float>& rstdLocal, uint32_t num)
    {
        LocalTensor<float> xLocal = inQueueX.DeQue<float>();
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        float rstdValue = rstdLocal.GetValue(i_i_idx);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        LocalTensor<float> yLocal = outQueueY.AllocTensor<float>();
        Muls(yLocal, xLocal, rstdValue, num);
        inQueueX.FreeTensor(xLocal);
        AscendC::PipeBarrier<PIPE_V>();
        Mul(yLocal, gammaLocal, yLocal, num);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY.EnQue<float>(yLocal);
    }

    __aicore__ inline void ComputeY(uint32_t i_i_idx,
                                    LocalTensor<bfloat16_t>& gammaLocal,
                                    LocalTensor<float>& rstdLocal,
                                    uint32_t num)
    {
        LocalTensor<bfloat16_t> xLocal = inQueueX.DeQue<bfloat16_t>();
        LocalTensor<float> x_fp32 = x_fp32_buf.Get<float>();
        LocalTensor<float> sqx = sqx_buf.Get<float>();
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        float rstdValue = rstdLocal.GetValue(i_i_idx);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        Cast(x_fp32, xLocal, RoundMode::CAST_NONE, num);
        inQueueX.FreeTensor(xLocal);
        AscendC::PipeBarrier<PIPE_V>();
        Muls(x_fp32, x_fp32, rstdValue, num);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<bfloat16_t> yLocal = outQueueY.AllocTensor<bfloat16_t>();
        Cast(sqx, gammaLocal, RoundMode::CAST_NONE, num);
        AscendC::PipeBarrier<PIPE_V>();
        Mul(x_fp32, x_fp32, sqx, num);
        AscendC::PipeBarrier<PIPE_V>();
        Cast(yLocal, x_fp32, RoundMode::CAST_RINT, num);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY.EnQue<bfloat16_t>(yLocal);
    }

    __aicore__ inline void CopyOutY(uint64_t i_idx, uint64_t j_idx, uint32_t num)
    {
        LocalTensor<T> yLocal = outQueueY.DeQue<T>();
        DataCopyCustom<T>(yGm[i_idx * numCol + j_idx * ubFactor], yLocal, num);
        outQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOutRstd(uint32_t i_o_idx, uint32_t num)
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
    TBuf<TPosition::VECCALC> sum_buf;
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

    uint32_t row_work = 1;

    int tempbufNum;
};
#endif // ASCEND_OPS_RMS_NORM_FORWARD_RMS_NORM_SPLIT_D_H_