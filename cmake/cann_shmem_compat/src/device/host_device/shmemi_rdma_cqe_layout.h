#ifndef SHMEMI_RDMA_CQE_LAYOUT_H
#define SHMEMI_RDMA_CQE_LAYOUT_H

#include <cstdint>

// cann-shmem 1.8.0's device sources include this header and do not ship it.
// The names below are the ones those sources actually read.

#ifndef ACLSHMEMI_XSCALE_API_VERSION_VAR
#define ACLSHMEMI_XSCALE_API_VERSION_VAR 1
#endif

struct aclshmemi_cqe_ctx {
    uint32_t byte0;
    uint32_t byte4;
    uint32_t immt_data;
    uint32_t byte12;
    uint32_t byte16;
    uint32_t byte_cnt;
    uint32_t smac;
    uint32_t byte28;
    uint32_t byte32;
};

struct aclshmemi_xscdv_diamond_cqe_v1 {
    uint32_t owner;
    uint32_t error_code;
    uint32_t qp_id;
    uint32_t msg_opcode;
    uint32_t wqe_id;
    uint32_t msg_len;
};

struct aclshmemi_xscdv_diamond_cqe_v2 {
    uint32_t owner;
    uint32_t error_code;
    uint32_t qp_id;
    uint32_t msg_opcode;
    uint32_t wqe_id;
    uint32_t msg_len;
};

struct aclshmemi_hns_1825_cqe_t {
    uint32_t owner_id_qpn;
    uint32_t op_sr_wqebb;
    uint32_t syndrome;
    uint16_t wqe_counter;
    uint32_t byte_cnt;
};

#endif
