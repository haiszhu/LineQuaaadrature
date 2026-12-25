/* Distance roots of cubic edges, two targets per vector. */
#include <arm_neon.h>
#include <complex.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

static inline int lane_set(uint64x2_t mask, int lane)
{
    return (int)((lane ? vgetq_lane_u64(mask, 1) : vgetq_lane_u64(mask, 0)) & 1);
}

/* Four coefficients (GL4 edges) are a cubic p(t). For a target x the
 * squared distance F(t) = (p(t)-x).(p(t)-x) is then a real polynomial of
 * degree 6. Its three highest coefficients depend on the edge only; the
 * four lowest are formed once per target from u = p(0)-x, which is of the
 * size of the target's distance, so no large terms cancel.
 *
 * Every root starts from that of |k0 + k1 t - x|^2, the edge's linear
 * Legendre part, which has a positive imaginary part, and takes three Newton
 * steps, two roots per vector, the first on F without its two highest terms.
 * The root stops if |dt| or the predicted next step, 2 |dt_k|^3/|dt_{k-1}|^2,
 * is below tol Im z or 1e-15: the moments feel an error of z by its ratio to
 * Im z.
 * Few vectors hold a root that does not, and take more steps by themselves.
 * The flag is 1 if the root converged, 0 otherwise.
 *
 * With tol above 1e-15, roots with |Im z| < NEAR_AXIS then go to near_axis4. */
enum { SWEEP = 64, MAX_ITER = 20 };
#define NEAR_AXIS 0.03

/* The moments of 1/|t-z|^3 feel an error of z by its ratio to Im z, and F
 * expanded in t cancels |u|^2 near the edge, which leaves about 1e-16/Im z in
 * the root. Here F = r.r with r = p(t) - x formed at t, whose terms are of the
 * size of the distance. The next Newton step near a pair of close roots is
 * about |dt|^2/(2 Im t); a root stops once that is below 0.01 tol Im t, so that
 * the moments, about pi times as sensitive, keep tol, or once |dt| < 1e-15 as
 * for a target on the edge. Two roots per vector, a the
 * monomial coefficients. z and its conjugate are both roots: the steps run
 * with Im z >= 0, and the sign it came with is put back.
 *
 * Newton never leaves the real axis, and the seed's imaginary part rounds to
 * zero next to the edge: such a root restarts from the nearest point of the
 * edge. Moments over a real root in [-1,1] do not exist, and the remainder of
 * 1/|t-z|^3 divides by Im z, so Im z is at least 1e-13, some ten times what
 * rounding resolves, and beyond the ends 1e-8 (|Re z|-1), which moves no
 * distance |t-z| by more than 1e-16. */
static void nearest4(double (*a)[4], const double *x, double *re, double *im)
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

static void near_axis4(double (*a)[4], int64_t count, const int64_t *slots, const double *tx,
                       int64_t edges, double _Complex *troot, int64_t *flags, double tol)
{
    const float64x2_t near_tol = vdupq_n_f64(0.02*tol), floor2 = vdupq_n_f64(1e-30);
    for (int64_t k = 0; k < count; k += 2) {
        const int64_t ja = slots[k], jb = slots[k + 1 < count ? k + 1 : k];
        float64x2_t u[3];
        for (int c = 0; c < 3; ++c)
            u[c] = vsubq_f64(vdupq_n_f64(a[c][0]), vcombine_f64(vld1_f64(tx + 3*ja + c), vld1_f64(tx + 3*jb + c)));
        const int64_t id[2] = {ja, jb};
        double re[2], im[2], sign[2];
        for (int l = 0; l < 2; ++l) {
            const int64_t slot = edges*id[l];
            re[l] = creal(troot[slot]);
            im[l] = fabs(cimag(troot[slot]));
            sign[l] = cimag(troot[slot]) < 0 ? -1 : 1;
            if (im[l] == 0) nearest4(a, tx + 3*id[l], re + l, im + l);
        }
        float64x2_t x = vld1q_f64(re), y = vld1q_f64(im);
        uint64x2_t live = vdupq_n_u64(~0ull);
        for (int iter = 0; iter < 60 && (vgetq_lane_u64(live, 0) | vgetq_lane_u64(live, 1)); ++iter) {
            float64x2_t fr = vdupq_n_f64(0), fi = fr, gr = fr, gi = fr;
            for (int c = 0; c < 3; ++c) {
                const float64x2_t a1 = vdupq_n_f64(a[c][1]);
                const float64x2_t pr = vfmaq_n_f64(vdupq_n_f64(a[c][2]), x, a[c][3]), pi = vmulq_n_f64(y, a[c][3]);
                const float64x2_t qr = vfmsq_f64(vfmaq_f64(a1, pr, x), pi, y), qi = vfmaq_f64(vmulq_f64(pr, y), pi, x);
                const float64x2_t rr = vfmsq_f64(vfmaq_f64(u[c], qr, x), qi, y), ri = vfmaq_f64(vmulq_f64(qr, y), qi, x);
                /* p' = q + t (a2 + 2 a3 t) */
                const float64x2_t er = vfmaq_n_f64(pr, x, a[c][3]), ei = vfmaq_n_f64(pi, y, a[c][3]);
                const float64x2_t dr = vfmsq_f64(vfmaq_f64(qr, er, x), ei, y), di = vfmaq_f64(vfmaq_f64(qi, er, y), ei, x);
                fr = vfmsq_f64(vfmaq_f64(fr, rr, rr), ri, ri);
                fi = vfmaq_f64(fi, rr, ri);
                gr = vfmsq_f64(vfmaq_f64(gr, rr, dr), ri, di);
                gi = vfmaq_f64(vfmaq_f64(gi, rr, di), ri, dr);
            }
            /* dt = -F/F' with Im F = 2 fi and F' = 2 g */
            const float64x2_t den = vfmaq_f64(vmulq_f64(gr, gr), gi, gi);
            const float64x2_t scale = vdivq_f64(vdupq_n_f64(-1), den), half = vmulq_n_f64(fr, 0.5);
            const float64x2_t dtr = vmulq_f64(vfmaq_f64(vmulq_f64(half, gr), fi, gi), scale);
            const float64x2_t dti = vmulq_f64(vfmsq_f64(vmulq_f64(fi, gr), half, gi), scale);
            const uint64x2_t step = vandq_u64(live, vandq_u64(vcgtq_f64(den, vdupq_n_f64(DBL_MIN)),
                                                              vcltq_f64(den, vdupq_n_f64(DBL_MAX/4))));
            x = vbslq_f64(step, vaddq_f64(x, dtr), x);
            y = vbslq_f64(step, vabsq_f64(vaddq_f64(y, dti)), y);
            const float64x2_t dt2 = vfmaq_f64(vmulq_f64(dtr, dtr), dti, dti);
            const uint64x2_t stop = vorrq_u64(vcltq_f64(dt2, vmulq_f64(near_tol, vmulq_f64(y, y))), vcltq_f64(dt2, floor2));
            live = vbicq_u64(step, stop);
        }
        vst1q_f64(re, x);
        vst1q_f64(im, y);
        for (int l = 0; l < 2; ++l) {
            im[l] = fmax(im[l], fmax(1e-13, 1e-8*(fabs(re[l]) - 1)));
            troot[edges*id[l]] = CMPLX(re[l], sign[l]*im[l]);
            flags[edges*id[l]] = isfinite(re[l]) && isfinite(im[l]);
        }
    }
}

/* The Newton step dt = -F/F' of the real polynomial F = sum c_k t^k of degree 6
 * or, with top = 4, of its terms up to t^4, at z = x + iy, and |F'|^2. F is
 * divided by the real quadratic (t-z)(t-conj z) = t^2 - s t + n:
 *   F = (t^2 - s t + n) Q + b1 t + b0, F(z) = b0 + b1 z, F'(z) = b1 + 2iy Q(z),
 * with Q(z) from a second division. That takes two real operations per degree,
 * against four for a complex Horner step; the newest term comes last, for one
 * latency per degree. The recurrences lose about 1/Im z in accuracy. */
typedef struct { float64x2_t re, im, slope2; } newton_step;
static inline __attribute__((always_inline)) newton_step newton6(int top, const float64x2_t *c, float64x2_t c4,
        float64x2_t c5, float64x2_t c6, float64x2_t x, float64x2_t y)
{
    const float64x2_t s = vaddq_f64(x, x), y2 = vaddq_f64(y, y), n = vfmaq_f64(vmulq_f64(x, x), y, y);
    float64x2_t b5, b4 = c4, b3, q3, q2 = c4, q1;
    if (top == 6) {
        b5 = vfmaq_f64(c5, s, c6);
        b4 = vfmaq_f64(vfmsq_f64(c4, n, c6), s, b5);
        b3 = vfmaq_f64(vfmsq_f64(c[3], n, b5), s, b4);
        q3 = vfmaq_f64(b5, s, c6);
        q2 = vfmaq_f64(vfmsq_f64(b4, n, c6), s, q3);
        q1 = vfmaq_f64(vfmsq_f64(b3, n, q3), s, q2);
    } else {
        b3 = vfmaq_f64(c[3], s, c4);
        q1 = vfmaq_f64(b3, s, c4);
    }
    const float64x2_t b2 = vfmaq_f64(vfmsq_f64(c[2], n, b4), s, b3);
    const float64x2_t b1 = vfmaq_f64(vfmsq_f64(c[1], n, b3), s, b2);
    const float64x2_t b0 = vfmsq_f64(c[0], n, b2), q0 = vfmsq_f64(b2, n, q2);
    const float64x2_t fr = vfmaq_f64(b0, b1, x), fi = vmulq_f64(b1, y);
    const float64x2_t gr = vfmsq_f64(b1, y2, vmulq_f64(q1, y)), gi = vmulq_f64(y2, vfmaq_f64(q0, q1, x));
    newton_step p;
    p.slope2 = vfmaq_f64(vmulq_f64(gr, gr), gi, gi);
    const float64x2_t scale = vdivq_f64(vdupq_n_f64(-1), p.slope2);
    p.re = vmulq_f64(vfmaq_f64(vmulq_f64(fr, gr), fi, gi), scale);
    p.im = vmulq_f64(vfmsq_f64(vmulq_f64(fi, gr), fr, gi), scale);
    return p;
}

/* One edge: coef holds the x, y and z columns of its Legendre coefficients,
 * troot and flags its first entries of (edges, count) arrays. Returns 0 when
 * every flag is 1. */
static int refine_edge4(const double *coef, int64_t count, const double *tx, int64_t edges,
                        double _Complex *troot, int64_t *flags, double tol)
{
    int failed = 0;
    /* P2 = (3t^2-1)/2 and P3 = (5t^3-3t)/2. a holds the monomial
     * coefficients, lowest power first, per coordinate. */
    double a[3][4];
    for (int c = 0; c < 3; ++c) {
        const double *k = coef + 4*c;
        a[c][0] = k[0] - 0.5*k[2];
        a[c][1] = k[1] - 1.5*k[3];
        a[c][2] = 1.5*k[2];
        a[c][3] = 2.5*k[3];
    }
    /* F(t) = |u|^2 + 2 u.(a1 t + a2 t^2 + a3 t^3) + |a1 t + a2 t^2 + a3 t^3|^2.
     * r holds the coefficients of t^2 to t^6 of the last term. */
    double r[7] = {0};
    for (int c = 0; c < 3; ++c) {
        r[2] += a[c][1]*a[c][1];
        r[3] += 2*a[c][1]*a[c][2];
        r[4] += a[c][2]*a[c][2] + 2*a[c][1]*a[c][3];
        r[5] += 2*a[c][2]*a[c][3];
        r[6] += a[c][3]*a[c][3];
    }
    const double inverse_k1 = 1/(coef[1]*coef[1] + coef[5]*coef[5] + coef[9]*coef[9]);
    const float64x2_t tol2_4 = vdupq_n_f64(tol*tol/4), zero = vdupq_n_f64(0);
    const float64x2_t r2 = vdupq_n_f64(r[2]), r3 = vdupq_n_f64(r[3]);
    const float64x2_t r4 = vdupq_n_f64(r[4]), r5 = vdupq_n_f64(r[5]), r6 = vdupq_n_f64(r[6]);
    const float64x2_t floor2 = vdupq_n_f64(1e-30), dbl_min = vdupq_n_f64(DBL_MIN), dbl_max = vdupq_n_f64(DBL_MAX/4);

    /* The seed from f = (|u|^2, 2 u.a1, 2 u.a2 + r2, 2 u.a3 + r3): with
     * w = x - k0 = -u - k2/2, w.k1 = -k1.k2/2 - u.a1 - 0.6 u.a3 and
     * |w|^2 = |u|^2 + u.a2/1.5 + |k2|^2/4 (k Legendre, a monomial). */
    const double k12 = 0.5*(coef[1]*coef[2] + coef[5]*coef[6] + coef[9]*coef[10]);
    const double k22 = 0.25*(coef[2]*coef[2] + coef[6]*coef[6] + coef[10]*coef[10]);
    const float64x2_t dot0 = vdupq_n_f64(-k12 + 0.3*r[3]), norm0 = vdupq_n_f64(k22 - r[2]/3);
    /* Up to SWEEP roots pass short loops, so that out-of-order execution
     * overlaps the steps of different vectors. */
    for (int64_t first = 0; first < count; first += SWEEP) {
        const int64_t n = count - first < SWEEP ? count - first : SWEEP, nv = (n + 1)/2;
        float64x2_t f[SWEEP/2][4], tr[SWEEP/2], ti[SWEEP/2], step2[SWEEP/2];
        int64_t slow[SWEEP/2 + 1], near[SWEEP + 1], nslow = 0, nnear = 0;
        /* The low coefficients of F, two roots per vector. */
        for (int64_t v = 0; v < nv; ++v) {
            /* Pad an odd count with the last pair; only real slots are written. */
            const int64_t ja = first + 2*v, jb = first + (2*v + 1 < n ? 2*v + 1 : 2*v);
            float64x2x3_t p;
            if (jb == ja + 1) {
                p = vld3q_f64(tx + 3*ja);
            } else {
                for (int c = 0; c < 3; ++c) p.val[c] = vsetq_lane_f64(tx[3*jb + c], vdupq_n_f64(tx[3*ja + c]), 1);
            }
            float64x2_t s0 = zero, s1 = zero, s2 = zero, s3 = zero;
            for (int c = 0; c < 3; ++c) {
                const float64x2_t u = vsubq_f64(vdupq_n_f64(a[c][0]), p.val[c]);
                s0 = vfmaq_f64(s0, u, u);
                s1 = vfmaq_n_f64(s1, u, a[c][1]);
                s2 = vfmaq_n_f64(s2, u, a[c][2]);
                s3 = vfmaq_n_f64(s3, u, a[c][3]);
            }
            f[v][0] = s0;
            f[v][1] = vaddq_f64(s1, s1);
            f[v][2] = vaddq_f64(vaddq_f64(s2, s2), r2);
            f[v][3] = vaddq_f64(vaddq_f64(s3, s3), r3);
        }
        /* Seeds and the first step. */
        for (int64_t v = 0; v < nv; ++v) {
            const float64x2_t *c = f[v];
            const float64x2_t along = vmulq_n_f64(vfmsq_n_f64(vfmsq_n_f64(dot0, c[1], 0.5), c[3], 0.3), inverse_k1);
            const float64x2_t norm = vfmaq_n_f64(vaddq_f64(c[0], norm0), c[2], 1.0/3);
            const float64x2_t across = vsqrtq_f64(vmaxq_f64(zero, vfmsq_f64(vmulq_n_f64(norm, inverse_k1), along, along)));
            const newton_step p = newton6(4, c, r4, r5, r6, along, across);
            tr[v] = vaddq_f64(along, p.re);
            ti[v] = vaddq_f64(across, p.im);
        }
        for (int64_t v = 0; v < nv; ++v) {
            const newton_step p = newton6(6, f[v], r4, r5, r6, tr[v], ti[v]);
            tr[v] = vaddq_f64(tr[v], p.re);
            ti[v] = vaddq_f64(ti[v], p.im);
            step2[v] = vfmaq_f64(vmulq_f64(p.re, p.re), p.im, p.im);
        }
        /* The third step, with the test. */
        for (int64_t v = 0; v < nv; ++v) {
            const newton_step p = newton6(6, f[v], r4, r5, r6, tr[v], ti[v]);
            const float64x2_t x = vaddq_f64(tr[v], p.re), y = vaddq_f64(ti[v], p.im), last = step2[v];
            const float64x2_t dt2 = vfmaq_f64(vmulq_f64(p.re, p.re), p.im, p.im), bound = vmaxq_f64(vmulq_f64(vmulq_f64(y, y), tol2_4), floor2);
            const uint64x2_t stop = vcltq_f64(vmulq_f64(vmulq_f64(dt2, dt2), dt2), vmulq_f64(vmulq_f64(last, last), bound));
            tr[v] = x;
            ti[v] = y;
            step2[v] = dt2;
            slow[nslow] = v;
            nslow += 1 + (int64_t)(vgetq_lane_u64(stop, 0) & vgetq_lane_u64(stop, 1));
        }
        for (int64_t j = 0; j < n; ++j) flags[edges*(first + j)] = 1;
        /* More steps for the vectors with an unfinished root; a lane that is
         * done keeps its root. */
        for (int64_t k = 0; k < nslow; ++k) {
            const int64_t v = slow[k];
            float64x2_t x = tr[v], y = ti[v], last = step2[v];
            uint64x2_t live = vdupq_n_u64(~0ull), fail = vdupq_n_u64(0);
            for (int iter = 0; iter < MAX_ITER && (vgetq_lane_u64(live, 0) | vgetq_lane_u64(live, 1)); ++iter) {
                const newton_step p = newton6(6, f[v], r4, r5, r6, x, y);
                const uint64x2_t normal = vandq_u64(vcgtq_f64(p.slope2, dbl_min), vcltq_f64(p.slope2, dbl_max));
                const uint64x2_t step = vandq_u64(live, normal);
                x = vbslq_f64(step, vaddq_f64(x, p.re), x);
                y = vbslq_f64(step, vaddq_f64(y, p.im), y);
                const float64x2_t dt2 = vfmaq_f64(vmulq_f64(p.re, p.re), p.im, p.im), bound = vmaxq_f64(vmulq_f64(vmulq_f64(y, y), tol2_4), floor2);
                const uint64x2_t stop = vorrq_u64(vcltq_f64(dt2, bound), vcltq_f64(vmulq_f64(vmulq_f64(dt2, dt2), dt2),
                                                  vmulq_f64(vmulq_f64(last, last), bound)));
                last = dt2;
                fail = vorrq_u64(fail, vbicq_u64(live, normal));
                live = vbicq_u64(step, stop);
            }
            tr[v] = x;
            ti[v] = y;
            fail = vorrq_u64(fail, live);
            failed |= vmaxvq_u32(vreinterpretq_u32_u64(fail)) != 0;
            for (int lane = 0; lane < 2 && 2*v + lane < n; ++lane)
                flags[edges*(first + 2*v + lane)] = !lane_set(fail, lane);
        }
        for (int64_t v = 0; v < nv; ++v) {
            const int64_t j = first + 2*v;
            const uint64x2_t mask = vcaltq_f64(ti[v], vdupq_n_f64(NEAR_AXIS));
            vst1q_f64((double *)(troot + edges*j), vzip1q_f64(tr[v], ti[v]));
            near[nnear] = j;
            nnear += (int64_t)(vgetq_lane_u64(mask, 0) & 1);
            if (2*v + 1 == n) break;
            vst1q_f64((double *)(troot + edges*(j + 1)), vzip2q_f64(tr[v], ti[v]));
            near[nnear] = j + 1;
            nnear += (int64_t)(vgetq_lane_u64(mask, 1) & 1);
        }
        if (nnear && tol > 1e-15) {
            near_axis4(a, nnear, near, tx, edges, troot, flags, tol);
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
    for (int64_t e = 0; e < edges; ++e)
        failed |= refine_edge4(coeff + 12*e, m, tx, edges, troot + e, flags + e, tol);
    return failed;
}
