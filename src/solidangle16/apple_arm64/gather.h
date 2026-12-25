#pragma once
#include <stdint.h>

/* Repeat a valid target in the tail. Only the first count lanes may write. */
static inline int gather(int64_t m, const int64_t *route, int64_t stride, int64_t level,
                         int64_t *next, int width, int64_t *ids)
{
    int count = 0;
    while (*next < m && count < width) {
        int64_t j = (*next)++;
        if (route[stride*j] == level) ids[count++] = j;
    }
    if (count)
        for (int i = count; i < width; ++i) ids[i] = ids[0];
    return count;
}
