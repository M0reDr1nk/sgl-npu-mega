#ifndef MOE_SORTED_COUNTS_H
#define MOE_SORTED_COUNTS_H

template <typename Sorted, typename Prefix, typename Active>
__aicore__ inline int32_t BuildSortedExpertMetadata(
    Sorted sorted, Prefix prefix, Active active, int32_t rows, int32_t experts)
{
    int32_t cursor = 0;
    int32_t activeCount = 0;
    int32_t current = rows > 0 ? sorted.GetValue(0) : experts;
    for (int32_t expert = 0; expert < experts; ++expert) {
        const int32_t previous = cursor;
        while (cursor < rows && current == expert) {
            ++cursor;
            if (cursor < rows) {
                current = sorted.GetValue(cursor);
            }
        }
        prefix.SetValue(expert, static_cast<int64_t>(cursor));
        if (cursor > previous) {
            active.SetValue(++activeCount, expert);
        }
    }
    active.SetValue(0, activeCount);
    return activeCount;
}

#endif
