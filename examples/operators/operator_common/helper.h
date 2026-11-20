#ifndef MEGAKERNEL_HELPER_H
#define MEGAKERNEL_HELPER_H

#include <algorithm>
#include <random>

bool almostEqual(float a, float b, float rtol = 1e-4f, float atol = 1e-6f) {
    float diff = std::fabs(a - b);
    if (diff <= atol) {
        return true;
    }
    float max_val = std::max(std::fabs(a), std::fabs(b));
    return diff <= (rtol * max_val);
}

std::mt19937 RANDOM_ENGINE;
template <typename T, typename Distribution>
std::vector<T> generateRandomData(int64_t num, Distribution distribution) {
    std::vector<T> res(num);
    (void)std::generate_n(res.data(), num, [&]() { return static_cast<T>(distribution(RANDOM_ENGINE)); });
    return res;
}

#endif // MEGAKERNEL_HELPER_H
