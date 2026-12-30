#include <immintrin.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    __m256d total;
    __m256d correction;
} compensated_sum;

#define AVX2_INLINE __attribute__((target("avx2,fma"), always_inline)) static inline

/* Error-free TwoSum residual. */
AVX2_INLINE __m256d sum_error(__m256d a, __m256d b, __m256d sum)
{
    const __m256d back = _mm256_sub_pd(sum, a);
    return _mm256_add_pd(_mm256_sub_pd(a, _mm256_sub_pd(sum, back)), _mm256_sub_pd(b, back));
}

AVX2_INLINE void add(compensated_sum *sum, __m256d hi, __m256d lo, __m256d moment, int include_low)
{
    const __m256d term = _mm256_mul_pd(hi, moment);
    const __m256d next = _mm256_add_pd(sum->total, term);
    __m256d error = _mm256_add_pd(sum_error(sum->total, term, next), _mm256_fmsub_pd(hi, moment, term));
    if (include_low) error = _mm256_add_pd(error, _mm256_mul_pd(lo, moment));
    sum->correction = _mm256_add_pd(sum->correction, error);
    sum->total = next;
}

AVX2_INLINE __m256d reverse(__m256d x)
{
    return _mm256_permute4x64_pd(x, _MM_SHUFFLE(0, 1, 2, 3));
}

AVX2_INLINE __m256d combine(compensated_sum even, compensated_sum odd, __m256d low, __m256d sign)
{
    const __m256d odd_total = _mm256_xor_pd(odd.total, sign);
    const __m256d odd_correction = _mm256_xor_pd(odd.correction, sign);
    const __m256d total = _mm256_add_pd(even.total, odd_total);
    const __m256d error = _mm256_add_pd(sum_error(even.total, odd_total, total),
                                       _mm256_add_pd(even.correction, odd_correction));
    return _mm256_add_pd(total, _mm256_add_pd(error, low));
}

/* Mirrored nodes share the high coefficients of even powers and negate
 * those of odd powers. Evaluate the high products once for each row pair.
 * Low parts are accumulated independently on both sides. A mismatch in
 * any high coefficient leaves the input intact for the general transform. */
AVX2_INLINE int apply_symmetric(int columns, int64_t n, const double *hi, const double *lo, double *moments)
{
    double result[48];
    const __m256d zero = _mm256_setzero_pd(), sign = _mm256_set1_pd(-0.0);
    __m256d mismatch = zero;
    for (int64_t row = 0; row < n/2; row += 4) {
        const int64_t mirror = n-4-row;
        compensated_sum sums[2][2] = {0};
        __m256d low[2] = {zero, zero}, mirrored_low[2] = {zero, zero};
        for (int64_t column = 0; column < n; column += 2) {
            for (int parity = 0; parity < 2; ++parity) {
                const int64_t power = column+parity;
                const double *h = hi+power*n, *l = lo+power*n;
                const __m256d upper = _mm256_loadu_pd(h+row);
                const __m256d reflected = reverse(_mm256_loadu_pd(h+mirror));
                const __m256d difference = _mm256_xor_pd(upper, reflected);
                mismatch = _mm256_or_pd(mismatch, _mm256_xor_pd(difference, parity ? sign : zero));
                const __m256d lower = _mm256_loadu_pd(l+row);
                const __m256d lower_reflected = reverse(_mm256_loadu_pd(l+mirror));
                for (int rhs = 0; rhs < columns; ++rhs) {
                    const __m256d moment = _mm256_broadcast_sd(moments+rhs*n+power);
                    add(&sums[parity][rhs], upper, zero, moment, 0);
                    low[rhs] = _mm256_fmadd_pd(lower, moment, low[rhs]);
                    mirrored_low[rhs] = _mm256_fmadd_pd(lower_reflected, moment, mirrored_low[rhs]);
                }
            }
        }
        for (int rhs = 0; rhs < columns; ++rhs) {
            const __m256d left = combine(sums[0][rhs], sums[1][rhs], low[rhs], zero);
            const __m256d right = combine(sums[0][rhs], sums[1][rhs], mirrored_low[rhs], sign);
            _mm256_storeu_pd(result+rhs*n+row, left);
            _mm256_storeu_pd(result+rhs*n+mirror, reverse(right));
        }
    }
    const __m256i bits = _mm256_castpd_si256(mismatch);
    if (!_mm256_testz_si256(bits, bits)) return 0;
    memcpy(moments, result, columns*n*sizeof(double));
    return 1;
}

__attribute__((target("avx2,fma")))
static void apply(int64_t n, const double *hi, const double *lo, double *moments)
{
    double result[48];
    for (int64_t row = 0; row < n; row += 8) {
        compensated_sum sums[2][2] = {0};
        for (int64_t col = 0; col < n; ++col) {
            __m256d first = _mm256_broadcast_sd(moments + col);
            __m256d second = _mm256_broadcast_sd(moments + n + col);
            for (int lane = 0; lane < 2; ++lane) {
                int64_t index = col*n + row + 4*lane;
                __m256d upper = _mm256_loadu_pd(hi + index);
                __m256d lower = _mm256_loadu_pd(lo + index);
                add(&sums[0][lane], upper, lower, first, 1);
                add(&sums[1][lane], upper, lower, second, 1);
            }
        }
        for (int col = 0; col < 2; ++col) {
            for (int lane = 0; lane < 2; ++lane) {
                compensated_sum sum = sums[col][lane];
                _mm256_storeu_pd(result + col*n + row + 4*lane, _mm256_add_pd(sum.total, sum.correction));
            }
        }
    }
    memcpy(moments, result, 2*n*(int64_t)sizeof(double));
}

__attribute__((target("avx2,fma")))
int ssqmoments16_apply_gl_r64(int64_t n, const double *hi, const double *lo, double *moments)
{
    if (n != 8 && n != 16 && n != 24) return 1;
    if (!apply_symmetric(2, n, hi, lo, moments)) apply(n, hi, lo, moments);
    return 0;
}

__attribute__((target("avx2,fma")))
int ssqmoments16_apply_gl_one_r64(int64_t n, const double *hi, const double *lo, double *moments)
{
    if (n != 16 && n != 24) return 1;
    return !apply_symmetric(1, n, hi, lo, moments);
}

/* The four I12 values of each degree arrive in a single vector. Reflect
 * high coefficients by parity and accumulate the two low halves separately. */
__attribute__((target("avx2,fma")))
int ssqmoments16_gl_four_avx2(int n, const double *hi, const double *lo,
                              const __m256d *moments, double *out)
{
    const __m256d zero = _mm256_setzero_pd(), sign = _mm256_set1_pd(-0.0);
    for (int row = 0; row < n/2; ++row) {
        const int mirror = n-1-row;
        compensated_sum sums[2] = {0};
        __m256d l = zero, r = zero;
        for (int k = 0; k < n; k += 2) {
            const int a = k*n+row, b = k*n+mirror;
            if (hi[a] != hi[b] || hi[a+n] != -hi[b+n]) return 0;
            for (int i = 0; i < 2; ++i) {
                add(&sums[i], _mm256_set1_pd(hi[a+i*n]), zero, moments[k+i], 0);
                l = _mm256_fmadd_pd(_mm256_set1_pd(lo[a+i*n]), moments[k+i], l);
                r = _mm256_fmadd_pd(_mm256_set1_pd(lo[b+i*n]), moments[k+i], r);
            }
        }
        const __m256d left = combine(sums[0], sums[1], l, zero);
        const __m256d right = combine(sums[0], sums[1], r, sign);
        for (int j = 0; j < 4; ++j) {
            out[n*j+row] = left[j];
            out[n*j+mirror] = right[j];
        }
    }
    return 1;
}
