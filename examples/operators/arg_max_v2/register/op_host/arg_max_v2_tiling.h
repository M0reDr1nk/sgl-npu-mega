/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * op_host/arg_max_v2_tiling.h
 */
#pragma once
#include <cstdint>
#include <climits>
#include <cstdio>

#define ARG_MAX_V2_DTYPE_FP16  0
#define ARG_MAX_V2_DTYPE_FLOAT 1
#define ARG_MAX_V2_DTYPE_INT64 2
#define ARG_MAX_V2_DTYPE_BF16  3
#define ARG_MAX_V2_DTYPE_INT32 4

#define ARG_MAX_V2_STATUS_WRONG 1
#define ARG_MAX_V2_STATUS_OK    0

using ArgMaxV2Status = uint32_t;

#pragma pack(1)
struct ArgMaxV2OpArgs {
    uint64_t aSize;          
    uint16_t cutASize;       
    uint64_t rSize;          
    uint16_t cutRSize;       
    uint64_t nextASize;      
    uint16_t cutNextASize;   
    uint64_t realCoreNum;    
    uint64_t blkFactor;      
    uint64_t blkTailFactor;  
    uint64_t tilingMode;     
    uint64_t aRaMode;        
    uint64_t workspaceSize;  

    uint64_t batch;
    uint64_t vocabSize;
    uint64_t dim;
    uint64_t keepdim;
    uint64_t strideBatch;
    uint64_t inputDtype;
    uint64_t outputDtype;
    uint64_t elementSize;
};
#pragma pack()