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

// Single-node P2P symmetric memory helpers built on AscendCL IPC APIs.
#include <cstdint>
#include <acl/acl_rt.h>

extern "C" int mk_p2p_get_bare_tgid(int32_t *pid_out) {
    return static_cast<int>(aclrtDeviceGetBareTgid(pid_out));
}

extern "C" int mk_p2p_malloc(uint64_t size, void **ptr_out) {
    return static_cast<int>(aclrtMalloc(ptr_out, size, ACL_MEM_MALLOC_HUGE_FIRST_P2P));
}

extern "C" int mk_p2p_free(void *ptr) {
    return static_cast<int>(aclrtFree(ptr));
}

extern "C" int mk_p2p_memset(void *ptr, uint64_t size, int32_t val) {
    return static_cast<int>(aclrtMemset(ptr, size, val, size));
}

extern "C" int mk_p2p_export(void *ptr, uint64_t size, char *key_out, uint64_t key_len) {
    return static_cast<int>(aclrtIpcMemGetExportKey(ptr, size, key_out, key_len, 0));
}

extern "C" int mk_p2p_set_import_pids(const char *key, int32_t *pids, uint64_t num) {
    return static_cast<int>(aclrtIpcMemSetImportPid(key, pids, num));
}

extern "C" int mk_p2p_enable_peer(int32_t peer_dev) {
    return static_cast<int>(aclrtDeviceEnablePeerAccess(peer_dev, 0));
}

extern "C" int mk_p2p_import(const char *key, void **ptr_out) {
    return static_cast<int>(aclrtIpcMemImportByKey(ptr_out, key, 0));
}

extern "C" int mk_p2p_close(const char *key) {
    return static_cast<int>(aclrtIpcMemClose(key));
}
