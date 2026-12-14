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

#include <acl/acl.h>
#include <hccl/hccl_types.h>
#include <runtime/rt_external_kernel.h>
#include <array>
#include <atomic>
#include <cstring>
#include <cstdio>
#include <new>
extern "C" HcclResult HcclGetCcuTaskInfo(HcclComm, void *, void *);
namespace {
struct Service {
    HcclComm comm;
    std::array<unsigned char, 576> tiling;
    // SDK SQE arguments are inline values, owned with this communicator.
    // Tensor addresses/counts arrive through the device client mailbox.
    // Keep one task template per domain, as in external graph replay.
    rtCcuTaskGroup_t tasks{};
    aclrtStream stream = nullptr;
    aclrtStream lastMain = nullptr;
    aclrtEvent ready = nullptr;
    aclrtEvent done = nullptr;
    unsigned long long begins = 0;
    unsigned long long ends = 0;
    std::atomic<bool> failed{false};
    ~Service() {
        if (ready) aclrtDestroyEvent(ready);
        if (done) aclrtDestroyEvent(done);
        if (stream) aclrtDestroyStream(stream);
    }
};
}
extern "C" int mk_sdk_service_create(void *comm, const void *tiling, size_t bytes, void **result) {
    if (!comm || !tiling || bytes != 576 || !result) return -1;
    auto *state = new (std::nothrow) Service;
    if (!state) return -2;
    state->comm = comm;
    std::memcpy(state->tiling.data(), tiling, bytes);
    int error = aclrtCreateStream(&state->stream);
    if (!error) error = aclrtCreateEventExWithFlag(&state->ready, ACL_EVENT_SYNC | ACL_EVENT_CAPTURE_STREAM_PROGRESS);
    if (!error) error = aclrtCreateEventExWithFlag(&state->done, ACL_EVENT_SYNC | ACL_EVENT_CAPTURE_STREAM_PROGRESS);
    if (!error) error = HcclGetCcuTaskInfo(state->comm, state->tiling.data(), &state->tasks);
    if (!error && (!state->tasks.taskNum || state->tasks.taskNum > FUSION_SUB_TASK_MAX_CCU_NUM)) error = -3;
    if (error) { delete state; return error; }
    *result = state;
    return 0;
}
extern "C" int mk_sdk_service_begin(void *opaque, void *mainStream) {
    auto &state = *static_cast<Service *>(opaque);
    if (state.failed.load()) return -4;
    int error = 0;
    int stage = 0;
    if (state.lastMain && state.lastMain != mainStream)
        error = aclrtStreamWaitEvent(mainStream, state.done);
    if (!error) { stage = 1; error = aclrtRecordEvent(state.ready, mainStream); }
    if (!error) { stage = 2; error = aclrtStreamWaitEvent(state.stream, state.ready); }
    if (error) { state.failed.store(true); std::fprintf(stderr, "SERVICE_EVENT_FAILURE stage=%d error=%d\n",stage,error); return error; }
    for (unsigned i = 0; i < state.tasks.taskNum && !error; ++i)
        error = rtCCULaunch(&state.tasks.ccuTaskInfo[i], state.stream);
    if (error) { state.failed.store(true); std::fprintf(stderr, "SERVICE_CCU_FAILURE error=%d\n",error); }
    if (!error) ++state.begins;
    return error;
}
extern "C" int mk_sdk_service_end(void *opaque, void *mainStream) {
    auto &state = *static_cast<Service *>(opaque);
    if (state.failed.load()) return -4;
    int error = aclrtRecordEvent(state.done, state.stream);
    if (!error) error = aclrtStreamWaitEvent(mainStream, state.done);
    if (!error) { state.lastMain = mainStream; ++state.ends; }
    else state.failed.store(true);
    return error;
}
// Invalidating a domain does not cancel device tasks or free their resources.
extern "C" int mk_sdk_service_fail(void *opaque, void *) {
    static_cast<Service *>(opaque)->failed.store(true);
    return 0;
}
// Borrowed handle for read-only runtime/driver queue diagnostics. The service
// owner must remain alive; callers must not destroy or submit work to this stream.
extern "C" int mk_sdk_service_queue_info(void *opaque, void **stream, uint32_t *tasks) {
    if (!opaque || !stream || !tasks) return -1;
    auto &state = *static_cast<Service *>(opaque);
    *stream = state.stream;
    *tasks = state.tasks.taskNum;
    return 0;
}
extern "C" void mk_sdk_service_counts(void *opaque, unsigned long long *begins, unsigned long long *ends) {
    auto &state = *static_cast<Service *>(opaque);
    *begins = state.begins;
    *ends = state.ends;
}
extern "C" int mk_sdk_service_destroy(void *opaque) {
    auto *state = static_cast<Service *>(opaque);
    if (state->failed.load()) return -4;
    int error = aclrtSynchronizeStreamWithTimeout(state->stream, 1000);
    if (error) { state->failed.store(true); return error; }
    delete state;
    return 0;
}
