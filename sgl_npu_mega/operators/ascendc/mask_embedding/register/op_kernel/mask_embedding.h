/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SPECULATIVE_OFFSET_KERNEL_H_
#define SPECULATIVE_OFFSET_KERNEL_H_

// 说明: 本文件为 MaskEmbedding 词表掩码 kernel 逻辑, 从 D:\code\megakernel\examples\mask_embedding
//       移植至 A5 examples/operators 目录。KernelSpeculativeOffset 类逻辑保持原样(不动),
//       仅调整了头文件引用路径(<cstdint> + using namespace AscendC 已由 kernel 入口提供)。
#include <cstdint>
using namespace AscendC;

template <typename T>
class KernelSpeculativeOffset {
public:
    __aicore__ inline KernelSpeculativeOffset() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR vocab_mask, /*GM_ADDR example_device,*/
                                int32_t num_cols,
                                int64_t org_vocab_start_index,
                                int64_t org_vocab_end_index,
                                int64_t added_vocab_start_index,
                                int64_t added_vocab_end_index,
                                float added_offset_val,
                                float org_start_float,
                                int64_t current_work_idx)
    {
        this->numCol = num_cols;
        // 预计算偏移量：这些都是float的函数
        this->added_offset_val = added_offset_val;
        this->org_start = org_vocab_start_index;
        this->org_end = org_vocab_end_index;
        this->added_start = added_vocab_start_index;
        this->added_end = added_vocab_end_index;

        this->org_start_float = org_start_float;
        // 设置Global Buffer

        xGm.SetGlobalBuffer((__gm__ int64_t*)x + current_work_idx * numCol, numCol);
        yGm.SetGlobalBuffer((__gm__ int64_t*)y + current_work_idx * numCol, numCol);
        maskGm.SetGlobalBuffer((__gm__ uint8_t*)vocab_mask + current_work_idx * numCol, numCol);
        //exampleGm.SetGlobalBuffer((__gm__ float*)example_device + current_work_idx * numCol, numCol);

        this->alignNumCol_32_int64_t = (numCol*sizeof(int64_t)+31)/32*32/sizeof(int64_t);
        this->xLocalAddr = 0;
        this->mask_out_Addr = 0;
        this->xLocal_64_Out_Addr = 0;
        this->tileSize = (numCol*sizeof(int64_t)+31)/32*32;
    }

    __aicore__ inline void Process() {
        CopyIn();
        Compute();
        CopyOut();
    }

private:
     __aicore__ inline uint32_t Align32Bytes(uint32_t addr) {
        return ((addr+31)/32)*32;
        //return 32;
    }
    __aicore__ inline void CopyIn() {
        this->xLocalAddr = Align32Bytes(0); //0
        LocalTensor<int64_t> xLocal(TPosition::VECIN, this->xLocalAddr, this->tileSize); //这个就是会占32Byte：4*8 = 32Byte
        DataCopy(xLocal, xGm, this->alignNumCol_32_int64_t);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    }
    __aicore__ inline void Compute() {
        uint32_t xLocal64Addr = this->xLocalAddr; // 基础地址：xLocalAddr偏移int64_t数组的32字节对齐长度: 0 + 32
        LocalTensor<int64_t> xLocal_64(TPosition::VECIN, xLocal64Addr, this->tileSize);


        uint32_t mLT_o_Addr = xLocal64Addr + Align32Bytes(this->numCol * sizeof(int64_t)); //32+32
        LocalTensor<uint8_t> mLT_o(TPosition::VECIN, mLT_o_Addr, this->tileSize);


        // 为mGE_o分配地址：基于mLT_o_Addr偏移uint8_t数组的32字节对齐长度
        uint32_t mGE_o_Addr = mLT_o_Addr + Align32Bytes(this->numCol * sizeof(uint8_t)); //32+32+32
        LocalTensor<uint8_t> mGE_o(TPosition::VECIN, mGE_o_Addr, this->tileSize);


        // 为mLT_a分配地址：基于mGE_o_Addr偏移uint8_t数组的32字节对齐长度
        uint32_t mLT_a_Addr = mGE_o_Addr + Align32Bytes(this->numCol * sizeof(uint8_t));
        LocalTensor<uint8_t> mLT_a(TPosition::VECIN, mLT_a_Addr, this->tileSize);


        // 为mGE_a分配地址：基于mLT_a_Addr偏移uint8_t数组的32字节对齐长度
        uint32_t mGE_a_Addr = mLT_a_Addr + Align32Bytes(this->numCol * sizeof(uint8_t));
        LocalTensor<uint8_t> mGE_a(TPosition::VECIN, mGE_a_Addr, this->tileSize);


        // 为mLT_o_16分配地址：基于mGE_a_Addr偏移half数组的32字节对齐长度
        uint32_t mLT_o_16_Addr = mGE_a_Addr + Align32Bytes(this->numCol * sizeof(uint8_t));
        LocalTensor<half> mLT_o_16(TPosition::VECIN, mLT_o_16_Addr, this->tileSize);

        // 为mGE_o_16分配地址：基于mLT_o_16_Addr偏移half数组的32字节对齐长度
        uint32_t mGE_o_16_Addr = mLT_o_16_Addr + Align32Bytes(this->numCol * sizeof(half));
        LocalTensor<half> mGE_o_16(TPosition::VECIN, mGE_o_16_Addr, this->tileSize);

        // 为mLT_a_16分配地址：基于mGE_o_16_Addr偏移half数组的32字节对齐长度
        uint32_t mLT_a_16_Addr = mGE_o_16_Addr + Align32Bytes(this->numCol * sizeof(half));
        LocalTensor<half> mLT_a_16(TPosition::VECIN, mLT_a_16_Addr, this->tileSize);

        // 为mGE_a_16分配地址：基于mLT_a_16_Addr偏移half数组的32字节对齐长度
        uint32_t mGE_a_16_Addr = mLT_a_16_Addr + Align32Bytes(this->numCol * sizeof(half));
        LocalTensor<half> mGE_a_16(TPosition::VECIN, mGE_a_16_Addr, this->tileSize);


        // 为mLT_o1_16分配地址：基于mGE_a_16_Addr偏移half数组的32字节对齐长度
        uint32_t mLT_o1_16_Addr = mGE_a_16_Addr + Align32Bytes(this->numCol * sizeof(half));
        LocalTensor<int16_t> mLT_o1_16(TPosition::VECIN, mLT_o1_16_Addr, this->tileSize);


        uint32_t mGE_o1_16_Addr = mLT_o1_16_Addr + Align32Bytes(this->numCol * sizeof(int16_t));
        LocalTensor<int16_t> mGE_o1_16(TPosition::VECIN, mGE_o1_16_Addr, this->tileSize);

        // 为mLT_a1_16分配地址：基于mGE_o1_16_Addr偏移int16_t数组的32字节对齐长度
        uint32_t mLT_a1_16_Addr = mGE_o1_16_Addr + Align32Bytes(this->numCol * sizeof(int16_t));
        LocalTensor<int16_t> mLT_a1_16(TPosition::VECIN, mLT_a1_16_Addr, this->tileSize);

        // 为mGE_a1_16分配地址：基于mLT_a1_16_Addr偏移int16_t数组的32字节对齐长度
        uint32_t mGE_a1_16_Addr = mLT_a1_16_Addr + Align32Bytes(this->numCol * sizeof(int16_t));
        LocalTensor<int16_t> mGE_a1_16(TPosition::VECIN, mGE_a1_16_Addr, this->tileSize);


         // 为a_16分配地址：基于mGE_a1_16_Addr偏移int16_t数组的32字节对齐长度
        uint32_t a_16_Addr = mGE_a1_16_Addr + Align32Bytes(this->numCol * sizeof(int16_t));
        LocalTensor<int16_t> a_16(TPosition::VECIN, a_16_Addr, this->tileSize);

        // 为o_16分配地址：基于a_16_Addr偏移int16_t数组的32字节对齐长度
        uint32_t o_16_Addr = a_16_Addr + Align32Bytes(this->numCol * sizeof(int16_t));
        LocalTensor<int16_t> o_16(TPosition::VECIN, o_16_Addr, this->tileSize);


         // 为vocab_mask分配地址：基于o_16_Addr偏移int16_t数组的32字节对齐长度
        uint32_t vocab_mask_Addr = o_16_Addr + Align32Bytes(this->numCol * sizeof(int16_t));
        LocalTensor<int16_t> vocab_mask (TPosition::VECIN, vocab_mask_Addr, this->tileSize);


        // 为o_16_float分配地址：基于vocab_mask_Addr偏移float数组的32字节对齐长度
        uint32_t o_16_float_Addr = vocab_mask_Addr + Align32Bytes(this->numCol * sizeof(int16_t));
        LocalTensor<float> o_16_float(TPosition::VECIN, o_16_float_Addr, this->tileSize);


         // 为a_16_float分配地址：基于o_16_float_Addr偏移float数组的32字节对齐长度
        uint32_t a_16_float_Addr = o_16_float_Addr + Align32Bytes(this->numCol * sizeof(float));
        LocalTensor<float> a_16_float(TPosition::VECIN, a_16_float_Addr, this->tileSize);

         // 为vocab_mask_float分配地址：基于a_16_float_Addr偏移float数组的32字节对齐长度
        uint32_t vocab_mask_float_Addr = a_16_float_Addr + Align32Bytes(this->numCol * sizeof(float));
        LocalTensor<float> vocab_mask_float(TPosition::VECIN, vocab_mask_float_Addr, this->tileSize);

          // 为valid_offset_1分配地址：基于vocab_mask_float_Addr偏移float数组的32字节对齐长度
        uint32_t valid_offset_1_Addr = vocab_mask_float_Addr + Align32Bytes(this->numCol * sizeof(float));
        LocalTensor<float> valid_offset_1(TPosition::VECIN, valid_offset_1_Addr, this->tileSize);

           // 为valid_offset_2分配地址：基于valid_offset_1_Addr偏移float数组的32字节对齐长度
        uint32_t valid_offset_2_Addr = valid_offset_1_Addr + Align32Bytes(this->numCol * sizeof(float));
        LocalTensor<float> valid_offset_2(TPosition::VECIN, valid_offset_2_Addr, this->tileSize);

          // 为valid_offset分配地址：基于valid_offset_2_Addr偏移float数组的32字节对齐长度
        uint32_t valid_offset_Addr = valid_offset_2_Addr + Align32Bytes(this->numCol * sizeof(float));
        LocalTensor<float> valid_offset(TPosition::VECIN, valid_offset_Addr, this->tileSize);


          // 为xLocal_64_F分配地址：基于valid_offset_Addr偏移float数组的32字节对齐长度
        uint32_t xLocal_64_F_Addr = valid_offset_Addr + Align32Bytes(this->numCol * sizeof(float));
        LocalTensor<float> xLocal_64_F(TPosition::VECIN, xLocal_64_F_Addr, this->tileSize);


         // 为input_sub分配地址：基于xLocal_64_F_Addr偏移float数组的32字节对齐长度
        uint32_t input_sub_Addr = xLocal_64_F_Addr + Align32Bytes(this->numCol * sizeof(float));
        LocalTensor<float> input_sub(TPosition::VECIN, input_sub_Addr, this->tileSize);


        uint32_t input_mul_Addr = input_sub_Addr + Align32Bytes(this->numCol * sizeof(float));
        LocalTensor<float> input_mul(TPosition::VECIN, input_mul_Addr, this->tileSize);

        this->xLocal_64_Out_Addr = input_mul_Addr + Align32Bytes(this->numCol * sizeof(float));
        LocalTensor<int64_t> xLocal_64_Out(TPosition::VECIN,  this->xLocal_64_Out_Addr, this->tileSize);


        uint32_t mask_Addr = this->xLocal_64_Out_Addr + Align32Bytes(this->numCol * sizeof(int64_t));
        LocalTensor<int16_t> mask(TPosition::VECIN, mask_Addr, this->tileSize);


        // 为mask_out_half分配地址：基于mask_Addr偏移half数组的32字节对齐长度
        uint32_t mask_out_half_Addr = mask_Addr + Align32Bytes(this->numCol * sizeof(int16_t));
        LocalTensor<half> mask_out_half(TPosition::VECIN, mask_out_half_Addr, this->tileSize);

           // 为mask_out分配地址：基于mask_out_half_Addr偏移uint8_t数组的32字节对齐长度
        this->mask_out_Addr = mask_out_half_Addr + Align32Bytes(this->numCol * sizeof(half));
        LocalTensor<uint8_t> mask_out(TPosition::VECIN, this->mask_out_Addr, this->tileSize);


        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        for (int i=0; i < numCol; i++){
            mLT_o.SetValue(i,xLocal_64.GetValue(i)<org_end);
            mGE_o.SetValue(i,xLocal_64.GetValue(i)>=org_start);
            mLT_a.SetValue(i,xLocal_64.GetValue(i)<added_end);
            mGE_a.SetValue(i,xLocal_64.GetValue(i)>=added_start);
        }

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        Cast(mLT_o_16,mLT_o,RoundMode::CAST_NONE,numCol);
        PipeBarrier<PIPE_V>();
        Cast(mGE_o_16,mGE_o,RoundMode::CAST_NONE,numCol);
        PipeBarrier<PIPE_V>();
        Cast(mLT_a_16,mLT_a,RoundMode::CAST_NONE,numCol);
        PipeBarrier<PIPE_V>();
        Cast(mGE_a_16,mGE_a,RoundMode::CAST_NONE,numCol);
        PipeBarrier<PIPE_V>();


        Cast(mLT_o1_16,mLT_o_16,RoundMode::CAST_RINT,numCol);
        PipeBarrier<PIPE_V>();
        Cast(mGE_o1_16,mGE_o_16,RoundMode::CAST_RINT,numCol);
        PipeBarrier<PIPE_V>();
        Cast(mLT_a1_16,mLT_a_16,RoundMode::CAST_RINT,numCol);
        PipeBarrier<PIPE_V>();
        Cast(mGE_a1_16,mGE_a_16,RoundMode::CAST_RINT,numCol);
        PipeBarrier<PIPE_V>();

        And(o_16, mLT_o1_16,mGE_o1_16,numCol); //org_vocab_mask
        PipeBarrier<PIPE_V>();

        And(a_16, mLT_a1_16,mGE_a1_16,numCol);//added_vocab_mask
        PipeBarrier<PIPE_V>();

        Or(vocab_mask, o_16, a_16, numCol);
        PipeBarrier<PIPE_V>();

        Cast(o_16_float, o_16, RoundMode::CAST_NONE,numCol);
        PipeBarrier<PIPE_V>();

        Cast(a_16_float, a_16, RoundMode::CAST_NONE,numCol);
        PipeBarrier<PIPE_V>();

        Cast(vocab_mask_float, vocab_mask, RoundMode::CAST_NONE,numCol);
        PipeBarrier<PIPE_V>();

        Muls(valid_offset_1, o_16_float, org_start_float, numCol); //精度损失：int32->int16
        PipeBarrier<PIPE_V>();

        Muls(valid_offset_2, a_16_float, added_offset_val, numCol); //精度损失：int32->int16
        PipeBarrier<PIPE_V>();

        Add(valid_offset, valid_offset_1, valid_offset_2,numCol);
        PipeBarrier<PIPE_V>();

        Cast(xLocal_64_F, xLocal_64, RoundMode::CAST_RINT, numCol);
        PipeBarrier<PIPE_V>();

        Sub(input_sub, xLocal_64_F, valid_offset, numCol);
        PipeBarrier<PIPE_V>();

        Mul(input_mul, input_sub, vocab_mask_float, numCol); //float类型实现
        PipeBarrier<PIPE_V>();

        Cast(xLocal_64_Out, input_mul, RoundMode::CAST_RINT, numCol); //float转成int64_t
        PipeBarrier<PIPE_V>();
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        /*
        pipe_barrier(PIPE_ALL);
        AscendC::DataCopyParams yGmcopyParams1{1,  static_cast<uint16_t>(numCol * sizeof(float)),  0, 0};
        AscendC::DataCopyPad(exampleGm, input_sub, yGmcopyParams1); // 从VECIN->GM搬运40字节
        */

        // mask 输出与 vLLM 参考实现 get_masked_input_and_mask 保持一致:
        // mask = ~vocab_mask (1=不在有效词表内), 对齐 `return input_, ~vocab_mask`
        // 注: 不能用 Not(vocab_mask) 直接取反——int16 位反得 0xFFFF/0xFFFE(-1/-2),
        //     再 Cast half->uint8 会把负值饱和成 0, 输出恒 0。
        //     改为 float 域 1 - vocab_mask: Cast int16 0/1 -> half 0.0/1.0,
        //     Muls(-1) -> Adds(+1) 得 1.0/0.0, 再 Cast 回 uint8 为 1/0。
        Cast(mask_out_half, vocab_mask, RoundMode::CAST_NONE, numCol); // 0.0 / 1.0
        PipeBarrier<PIPE_V>();

        Muls(mask_out_half, mask_out_half, -1.0f, numCol);             // 0.0 / -1.0
        PipeBarrier<PIPE_V>();

        Adds(mask_out_half, mask_out_half, 1.0f, numCol);              // 1.0 / 0.0
        PipeBarrier<PIPE_V>();

        Cast(mask_out, mask_out_half, RoundMode::CAST_RINT, numCol);   // 1 / 0
        PipeBarrier<PIPE_V>();
        set_flag(PIPE_V,PIPE_MTE3,EVENT_ID1);
}

__aicore__ inline void CopyOut() {
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    LocalTensor<int64_t> xLocal_64_Out_new(TPosition::VECIN, this->xLocal_64_Out_Addr, this->tileSize);
    AscendC::DataCopyParams yGmcopyParams{1,  static_cast<uint16_t>(numCol * sizeof(uint64_t)),  0, 0};
    AscendC::DataCopyPad(yGm, xLocal_64_Out_new, yGmcopyParams); // 从VECIN->GM搬运40字节
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    LocalTensor<uint8_t> mask_out_new(TPosition::VECIN, this->mask_out_Addr, this->tileSize);
    AscendC::DataCopyParams MaskcopyParams{1, static_cast<uint16_t>(numCol * sizeof(uint8_t)), 0, 0};
    AscendC::DataCopyPad(maskGm, mask_out_new, MaskcopyParams); // 从VECIN->GM搬运40字节
}

private:

    GlobalTensor<int64_t> xGm, yGm;
    GlobalTensor<uint8_t> maskGm;
    //GlobalTensor<float> exampleGm;
    uint32_t numCol, alignNumCol_32_int64_t, mask_out_Addr, xLocal_64_Out_Addr, xLocalAddr, tileSize;
    float org_start_float, added_offset_val;
    int64_t org_start, org_end, added_start, added_end;
};

#endif // SPECULATIVE_OFFSET_KERNEL_H_
