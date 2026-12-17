#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { max_refined_nodes = 384 };

__attribute__((target("avx2"), always_inline))
static inline __m256d squared_distance(const double *source, const __m256d target[3])
{
    __m256d dx = _mm256_sub_pd(_mm256_broadcast_sd(source), target[0]);
    __m256d dy = _mm256_sub_pd(_mm256_broadcast_sd(source + 1), target[1]);
    __m256d dz = _mm256_sub_pd(_mm256_broadcast_sd(source + 2), target[2]);
    return _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
}

__attribute__((target("avx2"), always_inline))
static inline void store_weights(int64_t basis, const double *sx0, const __m256d target[3],
                                 const __m256d *total, int powers, const int64_t index[4],
                                 int64_t stride, int count, double *const weights[4], double *const effective[4])
{
    __m256d r2 = squared_distance(sx0 + 3*basis, target);
    __m256d radius_power = _mm256_sqrt_pd(r2);
    for (int power = 0; power < powers; ++power) {
        double effective_lanes[4], weight_lanes[4];
        _mm256_storeu_pd(effective_lanes, total[power]);
        _mm256_storeu_pd(weight_lanes, _mm256_mul_pd(total[power], radius_power));
        for (int lane = 0; lane < count; ++lane) {
            int64_t row = index[lane]*stride + basis;
            effective[power][row] = effective_lanes[lane];
            weights[power][row] = weight_lanes[lane];
        }
        if (power + 1 < powers) radius_power = _mm256_mul_pd(radius_power, r2);
    }
}

// A vector holds four targets of one edge and refinement level. Keep the
// requested inverse powers together while computing geometry, then contract
// each with the full interpolation column in refined-node order.
__attribute__((target("avx2")))
static void uniform_weights(int64_t n, int64_t nref, int64_t p_stride, int64_t batch, int64_t stride,
                            const double *sx, const double *wparam, const double *p, const double *sx0,
                            const double *tx, const int64_t *ids, int powers,
                            double *const weights[4], double *const effective[4])
{
    const __m256d one = _mm256_set1_pd(1);
    const __m256d zero = _mm256_setzero_pd();
    for (int64_t start = 0; start < batch; start += 4) {
        int count = batch - start < 4 ? (int)(batch - start) : 4;
        int64_t index[4];
        __m256d target[3];
        for (int lane = 0; lane < 4; ++lane) index[lane] = ids[start + (lane < count ? lane : 0)] - 1;
        for (int a = 0; a < 3; ++a) {
            target[a] = _mm256_setr_pd(tx[3*index[0]+a], tx[3*index[1]+a],
                                       tx[3*index[2]+a], tx[3*index[3]+a]);
        }

        __m256d kernel[4][max_refined_nodes];
        for (int64_t node = 0; node < nref; ++node) {
            __m256d r2 = squared_distance(sx + 3*node, target);
            __m256d value = _mm256_div_pd(_mm256_broadcast_sd(wparam + node), _mm256_sqrt_pd(r2));
            kernel[0][node] = value;
            if (powers > 1) {
                __m256d inv2 = _mm256_div_pd(one, r2);
                kernel[1][node] = _mm256_mul_pd(value, inv2);
                for (int k = 2; k < powers; ++k) kernel[k][node] = _mm256_mul_pd(kernel[k-1][node], inv2);
            }
        }

        /* DLP requests exactly two powers. Both GL orders are multiples
         * of four. Reuse each pair of kernel vectors for four columns,
         * with eight independent sums in the original node order. */
        if (powers == 2) {
            for (int64_t b = 0; b < n; b += 4) {
                __m256d sums[4][2] = {0};
                for (int64_t node = 0; node < nref; ++node) {
                    __m256d first = kernel[0][node], third = kernel[1][node];
                    for (int j = 0; j < 4; ++j) {
                        __m256d c = _mm256_broadcast_sd(p + (b+j)*p_stride + node);
                        sums[j][0] = _mm256_add_pd(sums[j][0], _mm256_mul_pd(c, first));
                        sums[j][1] = _mm256_add_pd(sums[j][1], _mm256_mul_pd(c, third));
                    }
                }
                for (int j = 0; j < 4; ++j)
                    store_weights(b+j, sx0, target, sums[j], 2, index, stride, count, weights, effective);
            }
            continue;
        }

        for (int64_t basis = 0; basis < n; ++basis) {
            __m256d total[4] = {zero, zero, zero, zero};
            const double *column = p + basis*p_stride;
            for (int64_t node = 0; node < nref; ++node) {
                __m256d coefficient = _mm256_broadcast_sd(column + node);
                for (int power = 0; power < powers; ++power) {
                    total[power] = _mm256_add_pd(total[power], _mm256_mul_pd(coefficient, kernel[power][node]));
                }
            }

            store_weights(basis, sx0, target, total, powers, index, stride, count, weights, effective);
        }
    }
}

int linepot16_try_uniform_avx2(int64_t n, int64_t nref, int64_t p_stride, int64_t batch, int64_t stride,
                               const double *sx, const double *wparam, const double *p, const double *sx0,
                               const double *tx, const int64_t *ids, int64_t max_power, double *w1, double *w3, double *w5,
                               double *effective1, double *effective3, double *effective5,
                               double *w7, double *effective7)
{
    /* Use the same accumulation order for the common powers at every order. */
    if (max_power > 7 || (max_power == 7 && (!w7 || !effective7))) return 0;
    if ((n != 16 && n != 24) || nref > max_refined_nodes) return 0;
    const char *backend = getenv("LP16_LAPLACE_BACKEND");
    if (!backend || strcmp(backend, "avx2") != 0 || !__builtin_cpu_supports("avx2")) return 0;

    double *weights[] = {w1, w3, w5, w7};
    double *effective[] = {effective1, effective3, effective5, effective7};
    uniform_weights(n, nref, p_stride, batch, stride, sx, wparam, p, sx0, tx, ids,
                    (int)(max_power + 1)/2, weights, effective);
    return 1;
}
