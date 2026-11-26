#ifndef MASKED_FILL_TILING_H
#define MASKED_FILL_TILING_H

#include <cstdint>

namespace mk::operators {

using namespace blade;
// MaskedFill: y[i][j] = mask[i] ? value : x[i][j]   (BF16 输出)
// aclnnInplaceMaskedFillScalar_MaskedFillAiCore_MaskedFill:
//   输入 x(BF16, [M, inner]) + mask(BOOL/U8, [M,1] 广播) + value(BF16, [1])
//   输出 y(BF16, [M, inner])
struct MaskedFillTilingData {
    uint32_t numRows;     // 输出行数 M
    uint32_t inner;       // 每行元素数 (最后一维)
    uint32_t perCoreRows; // 每核处理的行数
    uint32_t maxChunk;    // 行内分块元素数 (受 DataCopyParams.blockLen uint16 限制)
};

} // namespace mk::operators

#endif
