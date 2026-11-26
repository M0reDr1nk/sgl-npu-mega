#ifndef MEGAKERNEL_TILE_METRIC_H
#define MEGAKERNEL_TILE_METRIC_H

namespace mk::operators {
using namespace blade;
#if defined(ENABLE_PLATFORM_A5)
constexpr int32_t CORE_NUM = 28;
#elif defined(ENABLE_PLATFORM_A3)
constexpr int32_t CORE_NUM = 24;
#else
constexpr int32_t CORE_NUM = 24;
#endif

static std::vector<int32_t> getFactors(int32_t n, int32_t coreNum) {
    std::vector<int32_t> f;
    for (int32_t i = 1; i <= coreNum; ++i) {
        if (n % i == 0) {
            f.push_back(i);
        }
    }
    return f;
}

// 在给定的核数下，计算2D的切片数，优先n2取较大值
static std::pair<int32_t, int32_t> tile2DMesh(int32_t n1, int32_t n2, int32_t coreNum) {
    auto fac1 = getFactors(n1, coreNum);
    auto fac2 = getFactors(n2, coreNum);
    int32_t bestF1 = -1;
    int32_t bestF2 = -1;
    int32_t bestProd = -1;

    // 枚举每个 f2,二分找最大的 f1 <= c/f2,记录乘积最大且 f2 更大者
    for (int i = (int)fac2.size() - 1; i >= 0; --i) {
        auto f2 = fac2[i];
        if (f2 > coreNum) {
            continue;
        }
        auto limit = coreNum / f2;
        auto it = upper_bound(fac1.begin(), fac1.end(), limit);
        if (it == fac1.begin()) {
            continue;
        }
        auto f1 = *--it;
        auto prod = f1 * f2;
        // 乘积更大则更新;乘积相等则因 f2 从大到小枚举,先出现的 f2 更大,严格 > 保留首个
        if (prod > bestProd) {
            bestProd = prod;
            bestF1 = f1;
            bestF2 = f2;
        }
    }
    return {bestF1, bestF2};
}
}  // namespace mk::operators
#endif // MEGAKERNEL_TILE_METRIC_H
