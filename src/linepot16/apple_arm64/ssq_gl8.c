/* Level choice and weights of order-8 edges, Apple ARM64 NEON, for
 * line3_weights.f90. Routes 0 to 3 are the coarsest level whose Bernstein
 * ellipses rho exclude the root z, and route 4 takes ssqmoments16's weights.
 * A root that did not converge gives route 3 and a NaN. */
#include <arm_neon.h>
#include <complex.h>
#include <math.h>
#include <stdint.h>

int ssqmoments16_remainder_gl8_r64(int64_t count, const double _Complex *z, const double *t, const double *hi,
                                   double *w1, double _Complex *c, double _Complex *c5, double *lambda);

/* The weights over R = |s - x|. The nodes s come by component. */
static inline __attribute__((always_inline)) void divide(const double *weights, const double *s, const double *x, double *e1)
{
    for (int l = 0; l < 8; l += 2) {
        const float64x2_t d0 = vld1q_f64(s + l) - x[0], d1 = vld1q_f64(s + 8 + l) - x[1], d2 = vld1q_f64(s + 16 + l) - x[2];
        vst1q_f64(e1 + l, vld1q_f64(weights + l)/vsqrtq_f64(d0*d0 + d1*d1 + d2*d2));
    }
}

/* The coarsest of the four levels, of p[l] equal panels, that keeps a + ib off the
 * ellipse of the panel nearest to it, 4 if none does. */
static inline __attribute__((always_inline)) int64_t level(const float64x2_t *p, double major, double minor, double a, double b)
{
    const uint64x2_t bit[2] = {{1, 2}, {4, 8}};
    uint64x2_t clear = {0, 0};
    for (int k = 0; k < 2; ++k) {
        const float64x2_t at = p[k]*(fabs(a) + 1);
        const float64x2_t x = major*(at - 2*vminq_f64(vrndq_f64(0.5*at), p[k] - 1) - 1), y = p[k]*(minor*b);
        clear |= vcgeq_f64(x*x + y*y, vdupq_n_f64(1)) & bit[k];
    }
    return __builtin_ctzll(vaddvq_u64(clear) | 16);
}

/* nq(4) are the nodes of the levels. On route 4 e1(8,edges,m) are the weights of
 * 1/R, c(powers,edges,m) the remainders of 1/|t-z|^3 and 1/|t-z|^5, else 0, and
 * lambda(8,edges,m) the weights of 1/|t-z|. With powers = 0 c is not used. Returns 0, or 1 if ssqmoments16 has
 * no tuned kernel. */
int linepot16_ssq_gl8_r64(int64_t m, const double *tx, const double *sx, int64_t edges, const int64_t *nq, double rho,
                          const double *t, const double *hi, const int64_t *flags, int64_t *route, double _Complex *z,
                          double *e1, int64_t powers, double _Complex *c, double *lambda)
{
    enum { BLOCK = 64 };
    const double major = 2/(rho + 1/rho), minor = 2/(rho - 1/rho);
    const float64x2_t panels[2] = {{nq[0]/8, nq[1]/8}, {nq[2]/8, nq[3]/8}};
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
 * in pairs, the mirror image of a pair in reverse. even(4,n/2) and odd(4,n/2)
 * are the parts of the weighted interpolation. */
static inline __attribute__((always_inline)) void panels(const int n, const int powers, int64_t m, const int64_t *ids, int64_t edges,
                                                         const double *tx, const float64x2_t (*s)[2][3], const double *even,
                                                         const double *odd, double *const *out)
{
    for (int64_t i = 0; i < m; ++i) {
        const double *x = tx + 3*ids[i];
        float64x2_t e[3][2], o[3][2];
        for (int p = 0; p < powers; ++p) e[p][0] = e[p][1] = o[p][0] = o[p][1] = vdupq_n_f64(0);
        for (int k = 0; k < n/4; ++k) {
            float64x2_t v[2], r[2];
#pragma clang loop unroll(full)
            for (int h = 0; h < 2; ++h) {
                const float64x2_t d0 = s[k][h][0] - x[0], d1 = s[k][h][1] - x[1], d2 = s[k][h][2] - x[2];
                r[h] = v[h] = 1/vsqrtq_f64(d0*d0 + d1*d1 + d2*d2);
            }
            const double *a = even + 8*k, *b = odd + 8*k;
#pragma clang loop unroll(full)
            for (int p = 0; p < powers; ++p) {
                const float64x2_t sum = v[0] + v[1], dif = v[0] - v[1];
#pragma clang loop unroll(full)
                for (int q = 0; q < 2; ++q) {
                    e[p][q] += sum[0]*vld1q_f64(a + 2*q) + sum[1]*vld1q_f64(a + 4 + 2*q);
                    o[p][q] += dif[0]*vld1q_f64(b + 2*q) + dif[1]*vld1q_f64(b + 4 + 2*q);
                }
                if (p + 1 < powers) { v[0] *= r[0]*r[0]; v[1] *= r[1]*r[1]; }
            }
        }
#pragma clang loop unroll(full)
        for (int p = 0; p < powers; ++p) {
            double *w = out[p] + 8*edges*ids[i];
            const float64x2_t l0 = e[p][0] - o[p][0], l1 = e[p][1] - o[p][1];
            vst1q_f64(w, e[p][0] + o[p][0]); vst1q_f64(w + 2, e[p][1] + o[p][1]);
            vst1q_f64(w + 4, vextq_f64(l1, l1, 1)); vst1q_f64(w + 6, vextq_f64(l0, l0, 1));
        }
    }
}

/* The weights e1, e3 and e5(8,edges,m) of 1/R, 1/R^3 and 1/R^5 on routes 0 to 3,
 * from the nodes sx(3,sum(nq),edges) with the weights wparam and the
 * interpolation p(sum(nq),8) from the base nodes. Others are left alone.
 * m is 256 at most. Returns 0. */
int linepot16_line3_uniform_gl8_r64(int64_t m, const double *tx, int64_t edges, const int64_t *route, const int64_t *nq,
                                    const double *sx, const double *wparam, const double *p, int64_t powers, double *e1,
                                    double *e3, double *e5)
{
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
            float64x2_t s[n/4][2][3];
            for (int64_t k = 0; k < n/4; ++k)
                for (int i = 0; i < 3; ++i) {
                    s[k][0][i] = (float64x2_t){x[6*k + i], x[6*k + 3 + i]};
                    s[k][1][i] = (float64x2_t){x[3*(n - 1 - 2*k) + i], x[3*(n - 2 - 2*k) + i]};
                }
#define PANELS(n, powers) panels(n, powers, count[l], ids[l], edges, tx, (const float64x2_t (*)[2][3])s, even + 4*first, odd + 4*first, out)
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
