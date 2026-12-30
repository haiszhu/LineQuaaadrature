#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

__attribute__((target("avx2,fma"), always_inline))
static inline __m256d dot(__m256d x, __m256d y, __m256d z, const double *v)
{
    return _mm256_fmadd_pd(z, _mm256_broadcast_sd(v + 2),
        _mm256_fmadd_pd(y, _mm256_broadcast_sd(v + 1), _mm256_mul_pd(x, _mm256_broadcast_sd(v))));
}

// sqrt(r2) without the unit that divides. RSQRTPS gives v, which e = 1 - r2 v^2 improves to 1e-10. One Newton step
// for the root itself leaves the error of the hardware's, which radius - dot below can magnify.
__attribute__((target("avx2,fma"), always_inline))
static inline __m256d square_root(__m256d r2)
{
    __m256d v = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(r2)));
    __m256d e = _mm256_fnmadd_pd(r2, _mm256_mul_pd(v, v), _mm256_set1_pd(1));
    e = _mm256_mul_pd(e, _mm256_fmadd_pd(e, _mm256_set1_pd(0.375), _mm256_set1_pd(0.5)));
    v = _mm256_fmadd_pd(v, e, v);
    __m256d r = _mm256_mul_pd(r2, v);
    return _mm256_fmadd_pd(_mm256_mul_pd(_mm256_set1_pd(0.5), v), _mm256_fnmadd_pd(r, r, r2), r);
}

__attribute__((target("avx2,fma")))
static void accumulate(int64_t targets, int64_t nodes, const double *tx, const double *sx,
                        const double *wc, const double *qhat, const int64_t *route,
                        int64_t stride, int64_t level, double *ias)
{
    int64_t next = 0;
    while (next < targets) {
        int64_t ids[4];
        int count = 0;
        while (count < 4 && next < targets) {
            if (route[next*stride] == level) ids[count++] = next;
            ++next;
        }
        if (count == 0) break;
        for (int lane = count; lane < 4; ++lane) ids[lane] = ids[0];

        __m256d target[3];
        for (int a = 0; a < 3; ++a) {
            target[a] = _mm256_setr_pd(tx[3*ids[0]+a], tx[3*ids[1]+a], tx[3*ids[2]+a], tx[3*ids[3]+a]);
        }
        __m256d sum = _mm256_setr_pd(ias[ids[0]], ias[ids[1]], ias[ids[2]], ias[ids[3]]);
        for (int64_t j = 0; j < nodes; ++j) {
            const double *source = sx + 3*j;
            __m256d x = _mm256_sub_pd(_mm256_broadcast_sd(source), target[0]);
            __m256d y = _mm256_sub_pd(_mm256_broadcast_sd(source + 1), target[1]);
            __m256d z = _mm256_sub_pd(_mm256_broadcast_sd(source + 2), target[2]);
            __m256d r2 = _mm256_fmadd_pd(z, z, _mm256_fmadd_pd(y, y, _mm256_mul_pd(x, x)));
            __m256d radius = square_root(r2);
            __m256d denominator = _mm256_mul_pd(radius, _mm256_sub_pd(radius, dot(x, y, z, qhat)));
            sum = _mm256_add_pd(sum, _mm256_div_pd(dot(x, y, z, wc + 3*j), denominator));
        }
        double result[4];
        _mm256_storeu_pd(result, sum);
        for (int lane = 0; lane < count; ++lane) ias[ids[lane]] = result[lane];
    }
}

int solidangle16_asvestas_r64(int64_t targets, int64_t nodes, const double *tx, const double *sx,
                              const double *wc, const double *qhat, const int64_t *route,
                              int64_t stride, int64_t level, double *ias)
{
    if (targets < 4) return 1;
    const char *backend = getenv("LP16_LAPLACE_BACKEND");
    if (!backend || strcmp(backend, "avx2") != 0 || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return 1;
    accumulate(targets, nodes, tx, sx, wc, qhat, route, stride, level, ias);
    return 0;
}
