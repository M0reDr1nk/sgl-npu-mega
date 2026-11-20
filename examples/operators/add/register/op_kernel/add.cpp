#include "operator_args.h"
#include "add.h"

extern "C" __attribute__((noinline)) __aicore__ void add_impl_v2(__gm__ const uint64_t *packedArgs,
    const mk::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = mk::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x1 = (GM_ADDR)(args_ptr[0]);
    GM_ADDR x2 = (GM_ADDR)(args_ptr[1]);
    GM_ADDR y  = (GM_ADDR)(args_ptr[2]);

    __gm__ AddOpTilingData* tilingData = (__gm__ AddOpTilingData*)args;

    if (tilingData->dtypeKey == 1) {
        KernelAdd<half> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        mk::OperatorWait(sysArgs);
        op.Process();
    } else if (tilingData->dtypeKey == 2) {
        KernelAdd<float> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        mk::OperatorWait(sysArgs);
        op.Process();
    } else if (tilingData->dtypeKey == 4) {
        KernelAdd<int32_t> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        mk::OperatorWait(sysArgs);
        op.Process();
    } else if (tilingData->dtypeKey == 5) {
        KernelAdd<int64_t> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        mk::OperatorWait(sysArgs);
        op.Process();
    } else {
        KernelAdd<bfloat16_t> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        mk::OperatorWait(sysArgs);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void add()
{
    const mk::OperatorCall invocation(nullptr, 0, 0);
    add_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}