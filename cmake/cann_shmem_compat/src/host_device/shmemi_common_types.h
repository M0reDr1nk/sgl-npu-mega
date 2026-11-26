#ifndef SHMEMI_COMMON_TYPES
#define SHMEMI_COMMON_TYPES

#include <cstdint>

// cann-shmem 1.8.0's wheel omits src/host_device. Device sources include
// this header with a relative path.

struct aclshmemi_device_quiet_state_t {
    uint8_t quiet_transport_mask;
};

#endif
