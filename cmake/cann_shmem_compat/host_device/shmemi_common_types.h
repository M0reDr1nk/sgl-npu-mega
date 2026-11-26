#ifndef SHMEMI_COMMON_TYPES
#define SHMEMI_COMMON_TYPES

#include <cstdint>

// Same declarations as src/host_device/shmemi_common_types.h. One device
// source includes this path as "../../host_device/..." from src/device/gm2gm.

struct aclshmemi_device_quiet_state_t {
    uint8_t quiet_transport_mask;
};

#endif
