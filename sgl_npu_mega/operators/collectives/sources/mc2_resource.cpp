/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * BladeRT is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

// The SDK's two MC2 headers share an include guard. Isolate the tiling API
// from the public KFC API in its own translation unit without changing headers.
#if __has_include(<hccl/internal/hccl_mc2.h>)
#include <hccl/internal/hccl_mc2.h>
#else
#include <adv_api/hccl/hccl_mc2.h>
#endif

extern "C" int mk_sdk_alloc_tiling_resource(void *comm, void *stream, void *tiling, void **context)
{
    return static_cast<int>(HcclAllocComResourceByTiling(comm, stream, tiling, context));
}
