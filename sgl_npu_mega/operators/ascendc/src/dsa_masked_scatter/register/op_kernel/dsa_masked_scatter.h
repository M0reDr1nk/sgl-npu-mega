#pragma once

#include "kernel_operator.h"
#include "../op_host/dsa_masked_scatter_tiling.h"

namespace mk::operators::dsa {
using namespace AscendC;

template <typename Index>
__aicore__ inline void Scatter(__gm__ const uint64_t *args, const __gm__ DsaMaskedScatterTiling *tiling,
                               uint16_t lane, uint16_t lanes)
{
    GlobalTensor<uint8_t> rows, mask, values, out;
    rows.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(args[1]));
    mask.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(args[2]));
    values.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(args[3]));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(args[4]));

    // Read only routing metadata up front. Inactive rows never access the table.
    constexpr uint32_t maskOffset = kDsaScatterMaxRows * sizeof(int64_t);
    constexpr uint32_t valueOffset = maskOffset + kDsaScatterMaxRows;
    LocalTensor<uint8_t> rowBytes(TPosition::VECCALC, 0, maskOffset);
    auto localRows = rowBytes.ReinterpretCast<Index>();
    LocalTensor<uint8_t> localMask(TPosition::VECCALC, maskOffset, kDsaScatterMaxRows);
    LocalTensor<uint8_t> localValue(TPosition::VECCALC, valueOffset, kDsaScatterMaxRowBytes);
    const uint32_t n = tiling->rows;
    const uint32_t bytes = tiling->rowBytes;
    const DataCopyExtParams record{1, bytes, 0, 0, 0};
    const DataCopyPadExtParams<uint8_t> bytePad{false, 0, 0, 0};
    DataCopyPad(rowBytes, rows, DataCopyExtParams{1, uint32_t(n * sizeof(Index)), 0, 0, 0}, bytePad);
    DataCopyPad(localMask, mask, DataCopyExtParams{1, n, 0, 0, 0}, bytePad);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    for (uint32_t row = lane; row < n; row += lanes) {
        if (!localMask.GetValue(row)) {
            continue;
        }
        const int64_t slot = localRows.GetValue(row);
        if (slot < int64_t(tiling->protectZero) || slot >= tiling->slots) {
            continue;
        }
        // Multiple valid writers are resolved in input order, even across lanes.
        // The largest row index wins so no two lanes write the same cache slot.
        bool lastWriter = true;
        for (uint32_t next = row + 1; next < n; ++next) {
            if (localMask.GetValue(next) && localRows.GetValue(next) == slot) {
                lastWriter = false;
                break;
            }
        }
        if (!lastWriter) {
            continue;
        }
        DataCopyPad(localValue, values[uint64_t(row) * bytes], record, bytePad);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        // Byte count also covers unaligned FP32 scalars without touching neighbors.
        DataCopyPad(out[uint64_t(slot) * bytes], localValue, record);
        PipeBarrier<PIPE_ALL>();
    }
}
}  // namespace mk::operators::dsa
