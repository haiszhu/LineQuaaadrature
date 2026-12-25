/* What the AVX2 root kernels share. Each SIMD lane belongs to a target, never to a polynomial term. */
#include <complex.h>
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline int use_avx2(void)
{
    const char *b = getenv("LP16_LAPLACE_BACKEND");
    return b && !strcmp(b,"avx2") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

#pragma GCC push_options
#pragma GCC target("avx2")
typedef __m256d vec;
typedef struct { vec x, y; } zvec;
static inline vec fill(double x) { return _mm256_set1_pd(x); }
static inline vec dot(vec a[3], vec b[3]) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
static inline vec pick(vec a, vec b, vec mask) { return _mm256_blendv_pd(a,b,mask); }
static inline vec less(vec a, vec b) { return _mm256_cmp_pd(a,b,_CMP_LT_OQ); }
#pragma GCC pop_options
