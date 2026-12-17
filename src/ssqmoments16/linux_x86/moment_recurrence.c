#pragma GCC push_options
#pragma GCC target("avx2,fma")
#include "dd_avx2.h"
#include <stdlib.h>

/* Entry points for seeds prepared in binary128 by the Fortran fallback.
 * Seeds use the Fortran initial(2,3) layout as high and low binary64 parts:
 * [I1(0), X(0), I1(1), X(1), u2-u1, u2+u1]. */

/* Lane 0 advances I1. Lane 1 advances I3 or I12 using the earlier I1. */
void ssqmoments16_pair_moments_avx2(int64_t n, const double *roots,
                                    const double *initial_hi, const double *initial_lo,
                                    double *i1, double *paired)
{
    vdd previous = {_mm_loadu_pd(initial_hi), _mm_loadu_pd(initial_lo)};
    vdd current = {_mm_loadu_pd(initial_hi+2), _mm_loadu_pd(initial_lo+2)};
    vdd bounds = {_mm_loadu_pd(initial_hi+4), _mm_loadu_pd(initial_lo+4)};
    pair_recurrence(n, roots[0], roots[1], roots[2], roots[3], previous, current, bounds, i1, paired);
}

/* Advance only I1, with the same lane 0 arithmetic as the paired recurrence. */
void ssqmoments16_i1_recurrence(int64_t n, double a, double b,
                                const double *hi, const double *lo, double *i1)
{
    double unused[24];
    vdd previous = {v2_pair(hi[0], 0), v2_pair(lo[0], 0)};
    vdd current = {v2_pair(hi[2], 0), v2_pair(lo[2], 0)};
    vdd bounds = {_mm_loadu_pd(hi+4), _mm_loadu_pd(lo+4)};
    pair_recurrence(n, a, b, a, b, previous, current, bounds, i1, unused);
}

#pragma GCC pop_options

int ssqmoments16_avx2_available(void)
{
    const char *backend = getenv("LP16_LAPLACE_BACKEND");
    return backend && strcmp(backend, "avx2") == 0 &&
           __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
