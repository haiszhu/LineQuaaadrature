/* Distance roots of cubic edges with AVX2, four targets per vector. The method and its bounds are those of
 * apple_arm64/refine_gl4.c: F(t) = |p(t)-x|^2 is a real polynomial of degree 6, its four lowest coefficients formed from
 * u = p(0)-x. Every root starts from that of the edge's linear part and takes three Newton steps, the first on F without
 * its two highest terms. It stops if |dt| or the predicted next step, 2 |dt_k|^3/|dt_{k-1}|^2, is below tol Im z or
 * 1e-15; the few vectors with a root that does not take more steps by themselves. With tol above 1e-15, roots with
 * |Im z| < NEAR_AXIS then go to near_axis. The flag is 1 if the root converged, 0 otherwise. */
#pragma GCC target("avx2,fma")
#include <complex.h>
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>

typedef __m256d v4;
#define INLINE static inline __attribute__((always_inline))
enum { LANES = 4, SWEEP = 64, MAX_ITER = 20 };
#define NEAR_AXIS 0.03
#define ALL _mm256_set1_pd
/* a + b c and a - b c */
INLINE v4 plus(v4 a, v4 b, v4 c) { return _mm256_fmadd_pd(b, c, a); }
INLINE v4 minus(v4 a, v4 b, v4 c) { return _mm256_fnmadd_pd(b, c, a); }
INLINE v4 below(v4 a, v4 b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
INLINE v4 both(v4 a, v4 b) { return _mm256_and_pd(a, b); }
INLINE v4 either(v4 a, v4 b) { return _mm256_or_pd(a, b); }
INLINE v4 without(v4 a, v4 b) { return _mm256_andnot_pd(b, a); }
INLINE v4 choose(v4 mask, v4 a, v4 b) { return _mm256_blendv_pd(b, a, mask); }
INLINE v4 size(v4 a) { return _mm256_andnot_pd(ALL(-0.0), a); }
INLINE int lanes(v4 mask) { return _mm256_movemask_pd(mask); }
/* coordinate c of four targets */
INLINE v4 targets(const double *tx, const int64_t *id, int c)
{
    return _mm256_set_pd(tx[3*id[3] + c], tx[3*id[2] + c], tx[3*id[1] + c], tx[3*id[0] + c]);
}

/* The nearest point of the edge, for a root that rounds to the real axis: Newton would never leave it. */
static void nearest(double (*a)[4], const double *x, double *re, double *im)
{
    double best = INFINITY, t = 0, r2 = 0, d2 = 1;
    for (int k = -6; k <= 7; ++k) {
        /* The samples, then the first of the steps from the best one. */
        const int steps = k < 7 ? 1 : 8;
        double u = k < 7 ? 0.25*k : t;
        for (int step = 0; step < steps; ++step) {
            double rd = 0;
            r2 = d2 = 0;
            for (int c = 0; c < 3; ++c) {
                const double r = a[c][0] - x[c] + u*(a[c][1] + u*(a[c][2] + u*a[c][3]));
                const double d = a[c][1] + u*(2*a[c][2] + 3*u*a[c][3]);
                r2 += r*r; rd += r*d; d2 += d*d;
            }
            if (k < 7) {
                if (r2 < best) { best = r2; t = u; }
            } else if (step + 1 < steps) {
                u -= rd/d2;
            }
        }
        *re = u;
    }
    *im = sqrt(r2/d2);
}

/* Next to the edge F in powers of t cancels |u|^2, which leaves an error of 1e-16/Im z in the root. Here F = r.r with
 * r = p(t) - x formed at t, and a the monomial coefficients. A root stops once the next step, about |dt|^2/(2 Im t), is
 * below 0.01 tol Im t, or once |dt| < 1e-15. The steps run with Im z >= 0, and the sign it came with is put back. Im z is
 * at least 1e-13, and beyond the ends 1e-8 (|Re z|-1), which moves no distance |t-z| by more than 1e-16. */
static void near_axis(double (*a)[4], int64_t count, const int64_t *slots, const double *tx, int64_t edges,
                      double _Complex *troot, int64_t *flags, double tol)
{
    const v4 near_tol = ALL(0.02*tol), floor2 = ALL(1e-30);
    for (int64_t k = 0; k < count; k += LANES) {
        int64_t id[LANES];
        double re[LANES], im[LANES], sign[LANES];
        v4 u[3];
        for (int l = 0; l < LANES; ++l) {
            id[l] = slots[k + l < count ? k + l : count - 1];
            const double _Complex z = troot[edges*id[l]];
            re[l] = creal(z);
            im[l] = fabs(cimag(z));
            sign[l] = cimag(z) < 0 ? -1 : 1;
            if (im[l] == 0) nearest(a, tx + 3*id[l], re + l, im + l);
        }
        for (int c = 0; c < 3; ++c) u[c] = ALL(a[c][0]) - targets(tx, id, c);
        v4 x = _mm256_loadu_pd(re), y = _mm256_loadu_pd(im), live = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        for (int iter = 0; iter < 60 && lanes(live); ++iter) {
            v4 fr = ALL(0), fi = fr, gr = fr, gi = fr;
            for (int c = 0; c < 3; ++c) {
                const v4 a1 = ALL(a[c][1]), a3 = ALL(a[c][3]);
                const v4 pr = plus(ALL(a[c][2]), x, a3), pi = y*a3;
                const v4 qr = minus(plus(a1, pr, x), pi, y), qi = plus(pr*y, pi, x);
                const v4 rr = minus(plus(u[c], qr, x), qi, y), ri = plus(qr*y, qi, x);
                /* p' = q + t (a2 + 2 a3 t) */
                const v4 er = plus(pr, x, a3), ei = plus(pi, y, a3);
                const v4 dr = minus(plus(qr, er, x), ei, y), di = plus(plus(qi, er, y), ei, x);
                fr = minus(plus(fr, rr, rr), ri, ri);
                fi = plus(fi, rr, ri);
                gr = minus(plus(gr, rr, dr), ri, di);
                gi = plus(plus(gi, rr, di), ri, dr);
            }
            /* dt = -F/F' with Im F = 2 fi and F' = 2 g */
            const v4 den = plus(gr*gr, gi, gi), scale = ALL(-1)/den, half = fr*ALL(0.5);
            const v4 dtr = plus(half*gr, fi, gi)*scale, dti = minus(fi*gr, half, gi)*scale;
            const v4 step = both(live, both(below(ALL(DBL_MIN), den), below(den, ALL(DBL_MAX/4))));
            x = choose(step, x + dtr, x);
            y = choose(step, size(y + dti), y);
            const v4 dt2 = plus(dtr*dtr, dti, dti);
            live = without(step, either(below(dt2, near_tol*(y*y)), below(dt2, floor2)));
        }
        _mm256_storeu_pd(re, x);
        _mm256_storeu_pd(im, y);
        for (int l = 0; l < LANES && k + l < count; ++l) {
            im[l] = fmax(im[l], fmax(1e-13, 1e-8*(fabs(re[l]) - 1)));
            troot[edges*id[l]] = CMPLX(re[l], sign[l]*im[l]);
            flags[edges*id[l]] = isfinite(re[l]) && isfinite(im[l]);
        }
    }
}

/* The Newton step dt = -F/F' of the real polynomial F = sum c_k t^k of degree 6 or, with top = 4, of its terms up to t^4,
 * at z = x + iy, and |F'|^2. F is divided by the real quadratic (t-z)(t-conj z) = t^2 - s t + n:
 *   F = (t^2 - s t + n) Q + b1 t + b0, F(z) = b0 + b1 z, F'(z) = b1 + 2iy Q(z),
 * with Q(z) from a second division. That takes two real operations per degree, against four for a complex Horner step. */
typedef struct { v4 re, im, slope2; } newton_step;
INLINE newton_step newton6(int top, const v4 *c, v4 c4, v4 c5, v4 c6, v4 x, v4 y)
{
    const v4 s = x + x, y2 = y + y, n = plus(x*x, y, y);
    v4 b4 = c4, b3, q2 = c4, q1;
    if (top == 6) {
        const v4 b5 = plus(c5, s, c6), q3 = plus(b5, s, c6);
        b4 = plus(minus(c4, n, c6), s, b5);
        b3 = plus(minus(c[3], n, b5), s, b4);
        q2 = plus(minus(b4, n, c6), s, q3);
        q1 = plus(minus(b3, n, q3), s, q2);
    } else {
        b3 = plus(c[3], s, c4);
        q1 = plus(b3, s, c4);
    }
    const v4 b2 = plus(minus(c[2], n, b4), s, b3), b1 = plus(minus(c[1], n, b3), s, b2);
    const v4 b0 = minus(c[0], n, b2), q0 = minus(b2, n, q2);
    const v4 fr = plus(b0, b1, x), fi = b1*y, gr = minus(b1, y2, q1*y), gi = y2*plus(q0, q1, x);
    newton_step p;
    p.slope2 = plus(gr*gr, gi, gi);
    const v4 scale = ALL(-1)/p.slope2;
    p.re = plus(fr*gr, fi, gi)*scale;
    p.im = minus(fi*gr, fr, gi)*scale;
    return p;
}

/* One edge: coef holds the x, y and z columns of its Legendre coefficients, troot and flags its first entries of
 * (edges, count) arrays. Returns 0 when every flag is 1. */
static int refine_edge(const double *coef, int64_t count, const double *tx, int64_t edges, double _Complex *troot,
                       int64_t *flags, double tol)
{
    int failed = 0;
    /* P2 = (3t^2-1)/2 and P3 = (5t^3-3t)/2: the monomial coefficients, lowest power first */
    double a[3][4], r[7] = {0};
    for (int c = 0; c < 3; ++c) {
        const double *k = coef + 4*c;
        a[c][0] = k[0] - 0.5*k[2];
        a[c][1] = k[1] - 1.5*k[3];
        a[c][2] = 1.5*k[2];
        a[c][3] = 2.5*k[3];
        /* F(t) = |u|^2 + 2 u.(a1 t + a2 t^2 + a3 t^3) + |a1 t + a2 t^2 + a3 t^3|^2: t^2 to t^6 of the last term */
        r[2] += a[c][1]*a[c][1];
        r[3] += 2*a[c][1]*a[c][2];
        r[4] += a[c][2]*a[c][2] + 2*a[c][1]*a[c][3];
        r[5] += 2*a[c][2]*a[c][3];
        r[6] += a[c][3]*a[c][3];
    }
    const v4 inverse_k1 = ALL(1/(coef[1]*coef[1] + coef[5]*coef[5] + coef[9]*coef[9]));
    const v4 tol2_4 = ALL(tol*tol/4), zero = ALL(0), floor2 = ALL(1e-30);
    const v4 r2 = ALL(r[2]), r3 = ALL(r[3]), r4 = ALL(r[4]), r5 = ALL(r[5]), r6 = ALL(r[6]);

    /* The seed from f = (|u|^2, 2 u.a1, 2 u.a2 + r2, 2 u.a3 + r3): with w = x - k0 = -u - k2/2,
     * w.k1 = -k1.k2/2 - u.a1 - 0.6 u.a3 and |w|^2 = |u|^2 + u.a2/1.5 + |k2|^2/4 (k Legendre, a monomial). */
    const double k12 = 0.5*(coef[1]*coef[2] + coef[5]*coef[6] + coef[9]*coef[10]);
    const double k22 = 0.25*(coef[2]*coef[2] + coef[6]*coef[6] + coef[10]*coef[10]);
    const v4 dot0 = ALL(-k12 + 0.3*r[3]), norm0 = ALL(k22 - r[2]/3);
    /* Up to SWEEP roots pass short loops, so that out-of-order execution overlaps the steps of different vectors. */
    for (int64_t first = 0; first < count; first += SWEEP) {
        const int64_t n = count - first < SWEEP ? count - first : SWEEP, nv = (n + LANES - 1)/LANES;
        v4 f[SWEEP/LANES][4], tr[SWEEP/LANES], ti[SWEEP/LANES], step2[SWEEP/LANES];
        int64_t slow[SWEEP/LANES + 1], near[SWEEP + 1], nslow = 0, nnear = 0;
        for (int64_t v = 0; v < nv; ++v) {
            /* The last target fills the last vector; only real slots are written. */
            int64_t id[LANES];
            for (int l = 0; l < LANES; ++l) id[l] = first + (LANES*v + l < n ? LANES*v + l : n - 1);
            v4 s0 = zero, s1 = zero, s2 = zero, s3 = zero;
            for (int c = 0; c < 3; ++c) {
                const v4 u = ALL(a[c][0]) - targets(tx, id, c);
                s0 = plus(s0, u, u);
                s1 = plus(s1, u, ALL(a[c][1]));
                s2 = plus(s2, u, ALL(a[c][2]));
                s3 = plus(s3, u, ALL(a[c][3]));
            }
            f[v][0] = s0;
            f[v][1] = s1 + s1;
            f[v][2] = (s2 + s2) + r2;
            f[v][3] = (s3 + s3) + r3;
        }
        /* Seeds and the first step. */
        for (int64_t v = 0; v < nv; ++v) {
            const v4 *c = f[v], along = minus(minus(dot0, c[1], ALL(0.5)), c[3], ALL(0.3))*inverse_k1;
            const v4 norm = plus(c[0] + norm0, c[2], ALL(1.0/3));
            const v4 across = _mm256_sqrt_pd(_mm256_max_pd(zero, minus(norm*inverse_k1, along, along)));
            const newton_step p = newton6(4, c, r4, r5, r6, along, across);
            tr[v] = along + p.re;
            ti[v] = across + p.im;
        }
        for (int64_t v = 0; v < nv; ++v) {
            const newton_step p = newton6(6, f[v], r4, r5, r6, tr[v], ti[v]);
            tr[v] = tr[v] + p.re;
            ti[v] = ti[v] + p.im;
            step2[v] = plus(p.re*p.re, p.im, p.im);
        }
        /* The third step, with the test. */
        for (int64_t v = 0; v < nv; ++v) {
            const newton_step p = newton6(6, f[v], r4, r5, r6, tr[v], ti[v]);
            const v4 x = tr[v] + p.re, y = ti[v] + p.im, last = step2[v];
            const v4 dt2 = plus(p.re*p.re, p.im, p.im), bound = _mm256_max_pd((y*y)*tol2_4, floor2);
            tr[v] = x;
            ti[v] = y;
            step2[v] = dt2;
            slow[nslow] = v;
            nslow += lanes(below((dt2*dt2)*dt2, (last*last)*bound)) != 15;
        }
        for (int64_t j = 0; j < n; ++j) flags[edges*(first + j)] = 1;
        /* More steps for the vectors with an unfinished root; a lane that is done keeps its root. */
        for (int64_t k = 0; k < nslow; ++k) {
            const int64_t v = slow[k];
            v4 x = tr[v], y = ti[v], last = step2[v], live = _mm256_castsi256_pd(_mm256_set1_epi64x(-1)), fail = zero;
            for (int iter = 0; iter < MAX_ITER && lanes(live); ++iter) {
                const newton_step p = newton6(6, f[v], r4, r5, r6, x, y);
                const v4 normal = both(below(ALL(DBL_MIN), p.slope2), below(p.slope2, ALL(DBL_MAX/4))), step = both(live, normal);
                x = choose(step, x + p.re, x);
                y = choose(step, y + p.im, y);
                const v4 dt2 = plus(p.re*p.re, p.im, p.im), bound = _mm256_max_pd((y*y)*tol2_4, floor2);
                const v4 stop = either(below(dt2, bound), below((dt2*dt2)*dt2, (last*last)*bound));
                last = dt2;
                fail = either(fail, without(live, normal));
                live = without(step, stop);
            }
            tr[v] = x;
            ti[v] = y;
            const int bad = lanes(either(fail, live));
            failed |= bad != 0;
            for (int l = 0; l < LANES && LANES*v + l < n; ++l) flags[edges*(first + LANES*v + l)] = !(bad >> l & 1);
        }
        for (int64_t v = 0; v < nv; ++v) {
            const int close = lanes(below(size(ti[v]), ALL(NEAR_AXIS)));
            double re[LANES], im[LANES];
            _mm256_storeu_pd(re, tr[v]);
            _mm256_storeu_pd(im, ti[v]);
            for (int l = 0; l < LANES && LANES*v + l < n; ++l) {
                const int64_t j = first + LANES*v + l;
                troot[edges*j] = CMPLX(re[l], im[l]);
                near[nnear] = j;
                nnear += close >> l & 1;
            }
        }
        if (nnear && tol > 1e-15) {
            near_axis(a, nnear, near, tx, edges, troot, flags, tol);
            for (int64_t k = 0; k < nnear; ++k) failed |= flags[edges*near[k]] != 1;
        }
    }
    return failed;
}

/* troot and flags are column-major (edges, m) arrays, coeff is (4, 3, edges). */
int32_t rootfinder16_refine_gl4_r64(int64_t m, const double *tx, int64_t edges, const double *coeff,
                                    double tol, double _Complex *troot, int64_t *flags)
{
    int failed = 0;
    for (int64_t e = 0; e < edges; ++e) failed |= refine_edge(coeff + 12*e, m, tx, edges, troot + e, flags + e, tol);
    return failed;
}
