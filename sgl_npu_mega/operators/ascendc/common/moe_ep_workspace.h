#pragma once

#include <cstdint>

namespace mk::operators::moe_ep {

// Mainline aliases every ShmemRecyclable workspace to one shared stage slot.
// Each coarse EP op therefore declares ONE U8 workspace, subdivided as:
//   [0, kSyncBytes)  ready / done / per-peer epoch / Combine entry flags
//   [kSyncBytes, ...) payload (Dispatch X, then 64-byte-aligned scales).
// All EP ops use the same fixed sync offset and protocol, carrying epochs
// across layers/replays/graph shapes. Payload is never allowed to cover flags.
// EP currently runs TP1; sharing this slot with AllReduce is unsupported.
inline constexpr int64_t kMaxRankSize = 8;
inline constexpr int64_t kFlagStride = 16;
inline constexpr int64_t kSyncWords = 4 * kMaxRankSize * kFlagStride;
inline constexpr int64_t kSyncBytes = kSyncWords * sizeof(int32_t);
inline constexpr int64_t kPayloadAlignment = 64;

} // namespace mk::operators::moe_ep
