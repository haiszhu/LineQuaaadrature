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

// 1/sqrt(r2): the RSQRTPS estimate v, with e = 1 - r2 v^2 at most 7.4e-4, times the series of (1-e)^(-1/2). Its
// term in e^5 is spread over those in e and e^3, which leaves 4e-18. The same as inverse_power(r2,1) of layerpot16.
__attribute__((target("avx2,fma"), always_inline))
static inline __m256d inverse_root(__m256d r2)
{
    const double E2 = 7.4e-4*7.4e-4, c5 = 0.24609375;
    const __m256d one = _mm256_set1_pd(1);
    __m256d v = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(r2)));
    __m256d e = _mm256_fnmadd_pd(r2, _mm256_mul_pd(v, v), one), s = _mm256_set1_pd(0.2734375);
    s = _mm256_fmadd_pd(s, e, _mm256_set1_pd(0.3125 + 1.25*c5*E2));
    s = _mm256_fmadd_pd(s, e, _mm256_set1_pd(0.375));
    s = _mm256_fmadd_pd(s, e, _mm256_set1_pd(0.5 - 0.3125*c5*E2*E2));
    return _mm256_mul_pd(v, _mm256_fmadd_pd(s, e, one));
}

// Level 1 with unchanged nodes and an identity projection. Four adjacent
// nodes share a target and write directly to contiguous output elements.
__attribute__((target("avx2")))
static void identity_weights(int64_t n, int64_t batch, int64_t stride, const double *sx, const double *wparam,
                             const double *tx, const int64_t *ids, int powers,
                             double *const weights[4], double *const effective[4])
{
    __m256d nodes[24/4][3];
    for (int64_t k = 0; k < n; k += 4) {
        for (int a = 0; a < 3; ++a) {
            const double *v = sx + 3*k + a;
            nodes[k/4][a] = _mm256_setr_pd(v[0], v[3], v[6], v[9]);
        }
    }

    for (int64_t t = 0; t < batch; ++t) {
        int64_t id = ids[t] - 1;
        const double *x = tx + 3*id;
        for (int64_t k = 0; k < n; k += 4) {
            __m256d r2 = squared_distance(x, nodes[k/4]);
            __m256d wt = _mm256_loadu_pd(wparam+k);
            __m256d inv = _mm256_div_pd(_mm256_set1_pd(1), _mm256_sqrt_pd(r2));
            __m256d value = _mm256_mul_pd(wt, inv);
            int64_t dst = id*stride + k;
            _mm256_storeu_pd(weights[0]+dst, wt);
            _mm256_storeu_pd(effective[0]+dst, value);
            if (powers == 1) continue;
            __m256d inv2 = _mm256_mul_pd(inv, inv);
            value = _mm256_mul_pd(value, inv2);
            _mm256_storeu_pd(weights[1]+dst, wt);
            _mm256_storeu_pd(effective[1]+dst, value);
            if (powers == 2) continue;
            value = _mm256_mul_pd(value, inv2);
            _mm256_storeu_pd(weights[2]+dst, wt);
            _mm256_storeu_pd(effective[2]+dst, value);
            if (powers == 3) continue;
            value = _mm256_mul_pd(value, inv2);
            _mm256_storeu_pd(weights[3]+dst, wt);
            _mm256_storeu_pd(effective[3]+dst, value);
        }
    }
}

// Project eight targets against the weighted interpolation matrix shared by
// all edges. Keep one tile of inverse powers in L1 and sum in node order.
__attribute__((target("avx2,fma")))
static void uniform_weights(int n, int nref, int64_t batch, int64_t stride,
                            const double *sx, const double *packed_p, const double *sx0,
                            const double *tx, const int64_t *ids, int powers,
                            double *const weights[4], double *const effective[4])
{
    enum { block = 8, tile = 16 };
    const int columns = block*powers;
    __m256d base[24/4][3];
    for (int k = 0; k < n; k += 4) {
        for (int a = 0; a < 3; ++a) {
            const double *v = sx0 + 3*k + a;
            base[k/4][a] = _mm256_setr_pd(v[0], v[3], v[6], v[9]);
        }
    }

    for (int64_t start = 0; start < batch; start += block) {
        int count = batch - start < block ? (int)(batch - start) : block;
        __m256d target[block/4][3];
        for (int j = 0; j < block; ++j) {
            const double *x = tx + 3*(ids[start + (j < count ? j : count-1)] - 1);
            for (int a = 0; a < 3; ++a) target[j/4][a][j%4] = x[a];
        }

        __m256d sums[block*4][24/4];
        for (int first = 0; first < nref; first += tile) {
            int length = nref-first < tile ? nref-first : tile;
            _Alignas(64) double kernel[tile*block*4];
            #pragma GCC unroll 3
            for (int q = 0; q < length; ++q) {
                for (int v = 0; v < block/4; ++v) {
                    __m256d r2 = squared_distance(sx + 3*(first+q), target[v]);
                    // Division and square root have their own unit: one node of three goes there.
                    __m256d inv = q%3 ? inverse_root(r2) : _mm256_div_pd(_mm256_set1_pd(1), _mm256_sqrt_pd(r2));
                    __m256d inv2 = _mm256_mul_pd(inv, inv);
                    double *k = kernel + q*columns + 4*v;
                    _mm256_store_pd(k, inv);
                    for (int power = 1; power < powers; ++power) {
                        inv = _mm256_mul_pd(inv, inv2);
                        _mm256_store_pd(k + power*block, inv);
                    }
                }
            }

            // 8 rows by 4 columns of packed_p * transpose(kernel).
            for (int row = 0; row < n; row += 8) {
                for (int col = 0; col < columns; col += 4) {
                    __m256d acc[4][2];
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 2; ++i)
                            acc[j][i] = first ? sums[col+j][row/4+i] : _mm256_setzero_pd();
                    for (int q = 0; q < length; ++q) {
                        const double *p = packed_p + (first+q)*n + row;
                        __m256d lo = _mm256_loadu_pd(p), hi = _mm256_loadu_pd(p+4);
                        for (int j = 0; j < 4; ++j) {
                            __m256d v = _mm256_broadcast_sd(kernel + q*columns + col+j);
                            acc[j][0] = _mm256_fmadd_pd(lo, v, acc[j][0]);
                            acc[j][1] = _mm256_fmadd_pd(hi, v, acc[j][1]);
                        }
                    }
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 2; ++i)
                            sums[col+j][row/4+i] = acc[j][i];
                }
            }
        }

        for (int j = 0; j < count; ++j) {
            int64_t id = ids[start+j] - 1;
            for (int k = 0; k < n; k += 4) {
                __m256d r2 = squared_distance(tx + 3*id, base[k/4]);
                __m256d radius = _mm256_sqrt_pd(r2);
                for (int power = 0; power < powers; ++power) {
                    __m256d value = sums[power*block+j][k/4];
                    _mm256_storeu_pd(effective[power] + id*stride+k, value);
                    _mm256_storeu_pd(weights[power] + id*stride+k, _mm256_mul_pd(value, radius));
                    if (power+1 < powers) radius = _mm256_mul_pd(radius, r2);
                }
            }
        }
    }
}

int linepot16_uniform_r64(int64_t n, int64_t nref, int64_t batch, int64_t stride,
                          const double *sx, const double *wparam, const double *packed_p, const double *sx0,
                          const double *tx, const int64_t *ids, int64_t max_power,
                          double *w1, double *w3, double *w5,
                          double *effective1, double *effective3, double *effective5, double *work,
                          double *w7, double *effective7)
{
    (void)work;
    if (max_power > 7 || (max_power == 7 && (!w7 || !effective7))) return 1;
    if ((n != 16 && n != 24) || nref > max_refined_nodes) return 1;
    const char *backend = getenv("LP16_LAPLACE_BACKEND");
    if (!backend || strcmp(backend, "avx2") != 0
        || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return 1;

    double *weights[] = {w1, w3, w5, w7};
    double *effective[] = {effective1, effective3, effective5, effective7};
    int powers = (int)(max_power + 1)/2;
    // The level-1 identity rule needs only the original weights.
    if (!packed_p)
        identity_weights(n, batch, stride, sx0, wparam, tx, ids, powers, weights, effective);
    else
        uniform_weights(n, nref, batch, stride, sx, packed_p, sx0, tx, ids, powers, weights, effective);
    return 0;
}
