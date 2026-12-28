/* The uniform levels of order-4 edges with AVX2, four targets per vector. */
#pragma GCC target("avx2,fma")
#include <immintrin.h>
#include <math.h>
#include <stdint.h>

typedef __m256d v4;
#define ALL _mm256_set1_pd
#define FMA _mm256_fmadd_pd

/* rfc(e,j) = 0..3 is the coarsest level, rfc+1 equal panels on the edge, whose Bernstein ellipses exclude the root a+ib of
 * the edge's linear part, else 4. On p panels rho = rho0 exp(p b), b the size of the quadratic and cubic Legendre
 * coefficients over the linear one. coeff: 4 x 3 x edges. The count(e) targets of edge e with rfc 4 go to list(:,e), from
 * 0, and their coordinates to xs(:,:,e). Returns 0. */
int linepot16_levels_gl4_r64(int64_t m, int64_t edges, const double *tx, const double *coeff,
                             double rho0, int64_t *rfc, int64_t *count, int64_t *list, double *xs)
{
    const v4 one = ALL(1), size = _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MAX));
    for (int64_t e = 0; e < edges; ++e, coeff += 12, list += m, xs += 3*m) {
        const double *x = coeff, *y = coeff + 4, *z = coeff + 8, over = 1/(x[1]*x[1] + y[1]*y[1] + z[1]*z[1]);
        const double bend = sqrt((x[2]*x[2] + y[2]*y[2] + z[2]*z[2] + x[3]*x[3] + y[3]*y[3] + z[3]*z[3])*over);
        /* The ellipses are major d^2 + minor b^2 = 1, d = a - the panel's center:
         * major = 4 p^2/(rho+1/rho)^2, minor = 4 p^2/(rho-1/rho)^2. */
        const v4 p = {1, 2, 3, 4}, b = p*ALL(bend), rho = FMA(b, FMA(b, FMA(b, ALL(1/6.), ALL(0.5)), one), one)*ALL(rho0);
        const v4 r2 = rho*rho, sum = (r2 + one)*(r2 + one), diff = (r2 - one)*(r2 - one), over2 = ((p*p)*r2)*ALL(4)/(sum*diff);
        const v4 major = diff*over2, minor = sum*over2;
        const v4 cx = ALL(x[0]), cy = ALL(y[0]), cz = ALL(z[0]), ux = ALL(x[1]*over), uy = ALL(y[1]*over), uz = ALL(z[1]*over);
        const v4 M0 = ALL(major[0]), M1 = ALL(major[1]), M2 = ALL(major[2]), M3 = ALL(major[3]);
        const v4 m0 = ALL(minor[0]), m1 = ALL(minor[1]), m2 = ALL(minor[2]), m3 = ALL(minor[3]);
        int64_t n = 0;
        for (int64_t j = 0; j < m; j += 4) {
            const double *t[4];
            for (int l = 0; l < 4; ++l) t[l] = tx + 3*(j + l < m ? j + l : m - 1);
            const v4 dx = _mm256_set_pd(t[3][0], t[2][0], t[1][0], t[0][0]) - cx;
            const v4 dy = _mm256_set_pd(t[3][1], t[2][1], t[1][1], t[0][1]) - cy;
            const v4 dz = _mm256_set_pd(t[3][2], t[2][2], t[1][2], t[0][2]) - cz;
            /* a >= 0, as the panels lie symmetric, and the nearest centers */
            const v4 a = _mm256_and_pd(FMA(dz, uz, FMA(dy, uy, dx*ux)), size), square = FMA(dz, dz, FMA(dy, dy, dx*dx));
            const v4 b2 = _mm256_fnmadd_pd(a, a, square*ALL(over)), d2 = _mm256_and_pd(a - ALL(0.5), size);
            const v4 d3 = _mm256_min_pd(a, _mm256_and_pd(a - ALL(2/3.), size)), d4 = _mm256_and_pd(d2 - ALL(0.25), size);
#define OUTSIDE(d, major, minor) _mm256_cmp_pd(FMA(d*d, major, b2*minor), one, _CMP_GE_OQ)
            v4 level = _mm256_blendv_pd(ALL(4), ALL(3), OUTSIDE(d4, M3, m3));
            level = _mm256_blendv_pd(level, ALL(2), OUTSIDE(d3, M2, m2));
            level = _mm256_blendv_pd(level, ALL(1), OUTSIDE(d2, M1, m1));
            level = _mm256_andnot_pd(OUTSIDE(a, M0, m0), level);
#undef OUTSIDE
            int32_t l4[4];
            _mm_storeu_si128((__m128i *)l4, _mm256_cvttpd_epi32(level));
            for (int l = 0; l < 4 && j + l < m; ++l) {
                rfc[edges*(j + l) + e] = l4[l];
                list[n] = j + l;
                n += l4[l] >> 2;
            }
        }
        for (int64_t k = 0; k < n; ++k)
            for (int c = 0; c < 3; ++c) xs[3*k + c] = tx[3*list[k] + c];
        count[e] = n;
    }
    return 0;
}
