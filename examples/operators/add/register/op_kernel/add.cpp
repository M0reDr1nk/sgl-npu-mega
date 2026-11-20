#include "add.h"

extern "C" __attribute__((noinline)) __aicore__ void add_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x1 = (GM_ADDR)(args_ptr[0]);
    GM_ADDR x2 = (GM_ADDR)(args_ptr[1]);
    GM_ADDR y  = (GM_ADDR)(args_ptr[2]);

    __gm__ AddOpTilingData* tilingData = (__gm__ AddOpTilingData*)args;

    if (tilingData->dtypeKey == 1) {
        KernelAdd<half> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    } else if (tilingData->dtypeKey == 2) {
        KernelAdd<float> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    } else if (tilingData->dtypeKey == 4) {
        KernelAdd<int32_t> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    } else if (tilingData->dtypeKey == 5) {
        KernelAdd<int64_t> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    } else {
        KernelAdd<bfloat16_t> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void add()
{
    add_impl(nullptr, nullptr, 0, 0);
}