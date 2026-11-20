#ifndef ROPE_TILING_DATA_H_
#define ROPE_TILING_DATA_H_

#include <cstdint>
#include <iostream>

enum DATA_TYPE {
    TENSOR_DTYPE_FLOAT16 = 0,
    ROPE_TENSOR_DTYPE_BF16 = 1,
    ROPE_TENSOR_DTYPE_FLOAT = 2,
};

constexpr size_t DIM_0 = 0;
constexpr size_t DIM_1 = 1;

constexpr int64_t ROPE_UB_SIZE = static_cast<int64_t>(192) * 1024;
constexpr uint32_t FP32_DTYPE_SIZE = 4;

struct RopeWithSinCosCacheTilingData {
    uint64_t core_num_use;
    uint64_t num_tokens;
    uint64_t num_q_heads;
    uint64_t num_kv_heads;
    uint64_t head_size;
    uint64_t rotary_dim;
    uint64_t mrope_section0{0};
    uint64_t mrope_section1{0};
    uint64_t mrope_section2{0};
    uint64_t q_leading_dimension;
    uint64_t k_leading_dimension;
    uint64_t isNeoxStyle;
    uint64_t front_core;
    uint64_t tail_core;
    uint64_t num_tokens_front_core_each_loop;
    uint64_t num_tokens_tail_core_each_loop;
    uint64_t num_tokens_each_front_core;
    uint64_t num_tokens_each_tail_core;
    uint64_t loop_time_each_front_core;
    uint64_t loop_time_each_tail_core;
    uint64_t num_tokens_front_core_last_loop;
    uint64_t num_tokens_tail_core_last_loop;
    uint64_t dataType;
};

#endif  // ROPE_TILING_DATA_H_
