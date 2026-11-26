#ifndef SHMEMI_HOST_DEVICE_CONSTANT_H
#define SHMEMI_HOST_DEVICE_CONSTANT_H

// cann-shmem 1.8.0's wheel omits src/host_device. Device headers still include
// this file via "../host_device/..." relative to src/device. These are the
// UDMA queue depths that shmem_device_udma.hpp reads.

namespace shm {

constexpr uint32_t UDMA_CQ_DEPTH_DEFAULT = 32768;
constexpr uint32_t UDMA_SQ_DEPTH_DEFAULT = 8192;
constexpr uint32_t UDMA_RQ_DEPTH_DEFAULT = 256;
constexpr uint32_t UDMA_MAX_SQE_BB_NUM = 4;
constexpr uint32_t UDMA_SQ_BASKBLK_CNT = UDMA_SQ_DEPTH_DEFAULT * UDMA_MAX_SQE_BB_NUM;

} // namespace shm

#endif
