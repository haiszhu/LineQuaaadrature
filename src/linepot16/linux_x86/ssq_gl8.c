/* Level choice and weights of order-8 edges, AVX2, for line3_weights.f90.
 * Routes 0 to 3 are the coarsest level whose Bernstein ellipses rho exclude the
 * root z, and route 4 takes ssqmoments16's weights. A root that did not converge
 * gives route 3 and a NaN. */
#pragma GCC target("avx2,fma")
#include <complex.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>

typedef __m256d v4;
#define INLINE static inline __attribute__((always_inline))
INLINE v4 load(const double *p) { return _mm256_loadu_pd(p); }
INLINE v4 both(double a) { return _mm256_set1_pd(a); }

int ssqmoments16_remainder_gl8_r64(int64_t count, const double _Complex *z, const double *t, const double *hi,
                                   double *w1, double _Complex *c, double _Complex *c5, double *lambda);

/* The weights over R = |s - x|. The nodes s come by component. */
INLINE void divide(const double *weights, const double *s, const double *x, double *e1)
{
    for (int l = 0; l < 8; l += 4) {
        const v4 d0 = load(s + l) - x[0], d1 = load(s + 8 + l) - x[1], d2 = load(s + 16 + l) - x[2];
        _mm256_storeu_pd(e1 + l, load(weights + l)/_mm256_sqrt_pd(d0*d0 + d1*d1 + d2*d2));
    }
}

/* The coarsest of the four levels, of p equal panels, that keeps a + ib off the
 * ellipse of the panel nearest to it, 4 if none does. */
INLINE int64_t level(v4 p, double major, double minor, double a, double b)
{
    const v4 at = p*(fabs(a) + 1), panel = _mm256_min_pd(_mm256_round_pd(0.5*at, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), p - 1);
    const v4 x = major*(at - 2*panel - 1), y = p*(minor*b);
    return __builtin_ctz(_mm256_movemask_pd(_mm256_cmp_pd(x*x + y*y, both(1), _CMP_GE_OQ)) | 16);
}

/* The arguments of the ARM kernel. Returns 0, or 1 without AVX2. */
int linepot16_ssq_gl8_r64(int64_t m, const double *tx, const double *sx, int64_t edges, const int64_t *nq, double rho,
                          const double *t, const double *hi, const int64_t *flags, int64_t *route, double _Complex *z,
                          double *e1, int64_t powers, double _Complex *c, double *lambda)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return 1;
    enum { BLOCK = 64 };
    const double major = 2/(rho + 1/rho), minor = 2/(rho - 1/rho);
    const v4 panels = {nq[0]/8, nq[1]/8, nq[2]/8, nq[3]/8};
    int64_t at[BLOCK + 1], edge[BLOCK + 1];
    double _Complex roots[BLOCK + 1], rest[BLOCK], rest5[BLOCK];
    double w[8*BLOCK], l[8*BLOCK], s[edges][24];
    for (int64_t e = 0; e < edges; ++e)
        for (int j = 0; j < 8; ++j) for (int i = 0; i < 3; ++i) s[e][8*i + j] = sx[24*e + 3*j + i];
    const int64_t pairs = m*edges;
    for (int64_t k = 0; k < powers*pairs; ++k) c[k] = 0;
    int count = 0;
    for (int64_t j = 0; j < m; ++j)
        for (int64_t e = 0; e < edges; ++e) {
            const int64_t k = edges*j + e;
            at[count] = j; edge[count] = e; roots[count] = z[k];
            if (flags[k] == 1)
                route[k] = level(panels, major, minor, creal(z[k]), cimag(z[k]));
            else {
                route[k] = 3;
                z[k] = CMPLX(NAN, NAN);
            }
            count += route[k] == 4;
            if (count < BLOCK && k + 1 < pairs) continue;
            if (ssqmoments16_remainder_gl8_r64(count, roots, t, hi, w, powers > 0 ? rest : 0, powers > 1 ? rest5 : 0, l)) return 1;
            for (int i = 0; i < count; ++i) {
                const int64_t q = edges*at[i] + edge[i];
                divide(w + 8*i, s[edge[i]], tx + 3*at[i], e1 + 8*q);
                for (int n = 0; n < 8; ++n) lambda[8*q + n] = l[8*i + n];
                if (powers > 0) c[powers*q] = rest[i];
                if (powers > 1) c[powers*q + 1] = rest5[i];
            }
            count = 0;
        }
    return 0;
}

/* The weights at the base nodes of one level of n nodes, for n/2 nodes and their
 * mirror images at a time: the sums and differences of the kernel give the even
 * and odd parts of the weights of nodes 1 to 4. The nodes s come by component
 * in fours, the mirror image of a four in reverse. even(4,n/2) and odd(4,n/2)
 * are the parts of the weighted interpolation. */
INLINE void panels(const int n, const int powers, int64_t m, const int64_t *ids, int64_t edges, const double *tx,
                   const v4 (*s)[2][3], const double *even, const double *odd, double *const *out)
{
    for (int64_t i = 0; i < m; ++i) {
        const double *x = tx + 3*ids[i];
        const v4 x0 = both(x[0]), x1 = both(x[1]), x2 = both(x[2]);
        v4 e[3], o[3];
        for (int p = 0; p < powers; ++p) e[p] = o[p] = both(0);
#pragma GCC unroll 4
        for (int k = 0; k < n/8; ++k) {
            v4 v[2], r2[2];
#pragma GCC unroll 2
            for (int h = 0; h < 2; ++h) {
                const v4 d0 = s[k][h][0] - x0, d1 = s[k][h][1] - x1, d2 = s[k][h][2] - x2;
                const v4 r = 1/_mm256_sqrt_pd(d0*d0 + d1*d1 + d2*d2);
                v[h] = r; r2[h] = r*r;
            }
            const double *a = even + 16*k, *b = odd + 16*k;
#pragma GCC unroll 3
            for (int p = 0; p < powers; ++p) {
                const v4 sum = v[0] + v[1], dif = v[0] - v[1];
#define ROW(q, u, i) _mm256_permute4x64_pd(u, 0x55*(i))*load(q + 4*(i))
                e[p] = e[p] + ((ROW(a, sum, 0) + ROW(a, sum, 1)) + (ROW(a, sum, 2) + ROW(a, sum, 3)));
                o[p] = o[p] + ((ROW(b, dif, 0) + ROW(b, dif, 1)) + (ROW(b, dif, 2) + ROW(b, dif, 3)));
#undef ROW
                if (p + 1 < powers) { v[0] = v[0]*r2[0]; v[1] = v[1]*r2[1]; }
            }
        }
#pragma GCC unroll 3
        for (int p = 0; p < powers; ++p) {
            double *w = out[p] + 8*edges*ids[i];
            _mm256_storeu_pd(w, e[p] + o[p]);
            _mm256_storeu_pd(w + 4, _mm256_permute4x64_pd(e[p] - o[p], 0x1B));
        }
    }
}

/* The weights e1, e3 and e5(8,edges,m) of 1/R, 1/R^3 and 1/R^5 on routes 0 to 3,
 * from the nodes sx(3,sum(nq),edges) with the weights wparam and the
 * interpolation p(sum(nq),8) from the base nodes. Others are left alone.
 * m is 256 at most, and nq are multiples of 8. Returns 0, or 1 without AVX2. */
int linepot16_line3_uniform_gl8_r64(int64_t m, const double *tx, int64_t edges, const int64_t *route, const int64_t *nq,
                                    const double *sx, const double *wparam, const double *p, int64_t powers, double *e1,
                                    double *e3, double *e5)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return 1;
    const int64_t nodes = nq[0] + nq[1] + nq[2] + nq[3];
    double even[4*nodes], odd[4*nodes];
    int64_t first = 0;
    for (int l = 0; l < 4; first += nq[l++])
        for (int64_t j = 0; j < nq[l]/2; ++j)
            for (int k = 0; k < 4; ++k) {
                const double a = 0.5*wparam[first + j]*p[nodes*k + first + j], b = 0.5*wparam[first + j]*p[nodes*(7 - k) + first + j];
                even[4*first + 4*j + k] = a + b; odd[4*first + 4*j + k] = a - b;
            }
    int64_t ids[5][256];
    for (int64_t e = 0; e < edges; ++e) {
        int64_t count[5] = {0};
        for (int64_t j = 0; j < m; ++j) { const int64_t l = route[edges*j + e]; ids[l][count[l]++] = j; }
        double *const out[3] = {e1 + 8*e, e3 + 8*e, e5 + 8*e};
        first = 0;
        for (int l = 0; l < 4; first += nq[l++]) {
            const int64_t n = nq[l];
            if (!count[l]) continue;
            const double *x = sx + 3*(nodes*e + first);
            v4 s[n/8][2][3];
            for (int64_t k = 0; k < n/2; ++k)
                for (int i = 0; i < 3; ++i) {
                    s[k/4][0][i][k & 3] = x[3*k + i];
                    s[k/4][1][i][k & 3] = x[3*(n - 1 - k) + i];
                }
#define PANELS(n, powers) panels(n, powers, count[l], ids[l], edges, tx, (const v4 (*)[2][3])s, even + 4*first, odd + 4*first, out)
#define POWERS(n) do { if (powers == 0) PANELS(n, 1); else if (powers == 1) PANELS(n, 2); else PANELS(n, 3); } while (0)
            switch (n) {
            case 8: POWERS(8); break;
            case 16: POWERS(16); break;
            case 24: POWERS(24); break;
            case 32: POWERS(32); break;
            default: POWERS((int)n);
            }
#undef POWERS
#undef PANELS
        }
    }
    return 0;
}
