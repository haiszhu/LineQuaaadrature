/* Newton refinement for many roots on one edge at once, Apple ARM64 NEON.
 *
 * Each FP64 lane holds a different root. The one-root kernel in
 * refine_newton.c spends most of its time waiting on its own Legendre
 * recurrence. Here four independent recurrences run interleaved. When a lane
 * stops, it takes the next pair. Every root therefore runs exactly its own
 * number of Newton steps, and its result does not depend on how the pairs are
 * batched.
 *
 * The series is evaluated in the monic Legendre basis Q_k = P_k/gamma_k, where
 * Q_{k+1} = t Q_k + mbeta_k Q_{k-1}. The scales gamma_k are folded into the
 * coefficients. The derivative of a Legendre series is another Legendre
 * series. Its coefficients are formed once per edge, so a single recurrence
 * feeds both sums. Unroll the 12 coefficients used for L4 self roots
 * and the 16 used for all-level distance roots.
 *
 * A step solves F + 2G dt + H dt^2 = 0 with F = c.c, G = c.c' and H = c'.c': dt = -F/(G+q), q^2 = G^2-FH, with
 * Im q on the side of Im t. In line with a straight edge the two roots of F meet, G is 0 there and the plain
 * step -F/(2G) only halves the error. |Im t| stays at 1e-15 or more, on the side of the seed.
 *
 * Stop rule. The quadratic leaves out bow |dt|^2 (1+2|dt|/|Im t|), where bow bounds |r''|/(2|r'|) on |t| < 1. A
 * lane stops when |dt| < tol or, but not at its first step, when that is below tol. A lane that has not
 * stopped after MAX_ITER steps, or whose Newton denominator is not a normal
 * finite number, returns flag 0. The caller then reruns that pair with the
 * scalar Newton and Muller solver.
 */
#include <arm_neon.h>
#include <complex.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

enum { VECTORS = 2, LANES = 2*VECTORS, MAX_COEFF = 24, MAX_ITER = 20 };

typedef struct {
    double c[MAX_COEFF][6];   /* x, y, z, x', y', z' in the monic basis */
    double mbeta[MAX_COEFF];
} monic_series;

static void prepare(int64_t nc, const double *coef, monic_series *s)
{
    double derivative[3][MAX_COEFF];
    for (int c = 0; c < 3; ++c)
        for (int64_t k = 0; k < nc; ++k) {
            /* d/dt sum_j a_j P_j = sum_k (2k+1) (a_{k+1} + a_{k+3} + ...) P_k */
            double sum = 0;
            for (int64_t j = k + 1; j < nc; j += 2) sum += coef[c*nc + j];
            derivative[c][k] = (2*k + 1)*sum;
        }
    double gamma = 1, alpha_prev = 1;
    for (int64_t k = 0; k < nc; ++k) {
        for (int c = 0; c < 3; ++c) {
            s->c[k][c] = coef[c*nc + k]*gamma;
            s->c[k][3 + c] = derivative[c][k]*gamma;
        }
        /* P_{k+1} = alpha_k t P_k + beta_k P_{k-1} and gamma_{k+1} = alpha_k gamma_k */
        const double alpha = (2.0*k + 1)/(k + 1), beta = -(double)k/(k + 1);
        s->mbeta[k] = beta/(alpha*alpha_prev);
        gamma *= alpha;
        alpha_prev = alpha;
    }
}

static inline float64x2_t set_lane(float64x2_t v, int lane, double x)
{
    return lane ? vsetq_lane_f64(x, v, 1) : vsetq_lane_f64(x, v, 0);
}

static inline double get_lane(float64x2_t v, int lane)
{
    return lane ? vgetq_lane_f64(v, 1) : vgetq_lane_f64(v, 0);
}

static inline int lane_set(uint64x2_t mask, int lane)
{
    return (int)((lane ? vgetq_lane_u64(mask, 1) : vgetq_lane_u64(mask, 0)) & 1);
}

/* One recurrence step for every vector: Q_k from Q_{k-1} and Q_{k-2}, then
 * add Q_k times the value and derivative coefficients. */
#define SERIES_STEP(k)                                                                       \
    do {                                                                                     \
        const double b = s.mbeta[(k) - 1];                                                   \
        const float64x2_t c01 = vld1q_f64(&s.c[k][0]), c23 = vld1q_f64(&s.c[k][2]),          \
                          c45 = vld1q_f64(&s.c[k][4]);                                       \
        for (int v = 0; v < VECTORS; ++v) {                                                  \
            const float64x2_t q2r = vfmaq_f64(vfmsq_f64(vmulq_n_f64(q0r[v], b), ti[v], q1i[v]), \
                                              tr[v], q1r[v]);                                \
            const float64x2_t q2i = vfmaq_f64(vfmaq_f64(vmulq_n_f64(q0i[v], b), ti[v], q1r[v]), \
                                              tr[v], q1i[v]);                                \
            xr[v] = vfmaq_laneq_f64(xr[v], q2r, c01, 0); xi[v] = vfmaq_laneq_f64(xi[v], q2i, c01, 0); \
            yr[v] = vfmaq_laneq_f64(yr[v], q2r, c01, 1); yi[v] = vfmaq_laneq_f64(yi[v], q2i, c01, 1); \
            zr[v] = vfmaq_laneq_f64(zr[v], q2r, c23, 0); zi[v] = vfmaq_laneq_f64(zi[v], q2i, c23, 0); \
            xpr[v] = vfmaq_laneq_f64(xpr[v], q2r, c23, 1); xpi[v] = vfmaq_laneq_f64(xpi[v], q2i, c23, 1); \
            ypr[v] = vfmaq_laneq_f64(ypr[v], q2r, c45, 0); ypi[v] = vfmaq_laneq_f64(ypi[v], q2i, c45, 0); \
            zpr[v] = vfmaq_laneq_f64(zpr[v], q2r, c45, 1); zpi[v] = vfmaq_laneq_f64(zpi[v], q2i, c45, 1); \
            q0r[v] = q1r[v]; q0i[v] = q1i[v];                                                \
            q1r[v] = q2r; q1i[v] = q2i;                                                      \
        }                                                                                    \
    } while (0)

/* coef holds the x, y and z columns of nc Legendre coefficients. pairs holds
 * the zero-based targets to refine on this edge. tinit, troot and flags are
 * column-major (edges, m) arrays; only the listed pairs of this edge are read
 * or written. */
int rootfinder16_refine_edge_r64(int64_t nc, const double *coef, int64_t count,
                                 const int64_t *pairs, const double *tx,
                                 int64_t edges, int64_t edge,
                                 const double _Complex *tinit,
                                 double _Complex *troot, int64_t *flags)
{
    if (nc < 2 || nc > MAX_COEFF) return 1;
    const double tol = 1e-15;
    monic_series s;
    prepare(nc, coef, &s);
    double bow = 0;
    for (int64_t k = 2; k < nc; ++k)
        bow += (k - 1.0)*k*(k + 1)*(k + 2)/16*sqrt(coef[k]*coef[k] + coef[nc + k]*coef[nc + k] + coef[2*nc + k]*coef[2*nc + k]);
    bow /= sqrt(coef[1]*coef[1] + coef[nc + 1]*coef[nc + 1] + coef[2*nc + 1]*coef[2*nc + 1]);

    /* Idle lanes hold a harmless point and are never written back. */
    float64x2_t tr[VECTORS], ti[VECTORS], side[VECTORS], x0[VECTORS], y0[VECTORS], z0[VECTORS];
    int64_t slot[LANES];
    int iters[LANES];
    int64_t next = 0, active = 0;
    for (int v = 0; v < VECTORS; ++v) {
        tr[v] = vdupq_n_f64(0);
        ti[v] = side[v] = vdupq_n_f64(1);
        x0[v] = y0[v] = z0[v] = vdupq_n_f64(0);
    }
    for (int l = 0; l < LANES; ++l) {
        slot[l] = -1;
        iters[l] = 0;
        if (next < count) {
            const int64_t j = pairs[next];
            const double _Complex t = tinit[edge + edges*j];
            const int v = l >> 1, lane = l & 1;
            tr[v] = set_lane(tr[v], lane, creal(t));
            side[v] = set_lane(side[v], lane, copysign(1, cimag(t)));
            ti[v] = set_lane(ti[v], lane, copysign(fmax(fabs(cimag(t)), 1e-15), cimag(t)));
            x0[v] = set_lane(x0[v], lane, tx[3*j]);
            y0[v] = set_lane(y0[v], lane, tx[3*j + 1]);
            z0[v] = set_lane(z0[v], lane, tx[3*j + 2]);
            slot[l] = next++;
            ++active;
        }
    }

    while (active > 0) {
        float64x2_t q0r[VECTORS], q0i[VECTORS], q1r[VECTORS], q1i[VECTORS];
        float64x2_t xr[VECTORS], xi[VECTORS], yr[VECTORS], yi[VECTORS], zr[VECTORS], zi[VECTORS];
        float64x2_t xpr[VECTORS], xpi[VECTORS], ypr[VECTORS], ypi[VECTORS], zpr[VECTORS], zpi[VECTORS];
        const float64x2_t a01 = vld1q_f64(&s.c[0][0]), a23 = vld1q_f64(&s.c[0][2]),
                          a45 = vld1q_f64(&s.c[0][4]);
        const float64x2_t b01 = vld1q_f64(&s.c[1][0]), b23 = vld1q_f64(&s.c[1][2]),
                          b45 = vld1q_f64(&s.c[1][4]);
        for (int v = 0; v < VECTORS; ++v) {
            q0r[v] = vdupq_n_f64(1);
            q0i[v] = vdupq_n_f64(0);
            q1r[v] = tr[v];
            q1i[v] = ti[v];
            xr[v] = vfmaq_laneq_f64(vdupq_laneq_f64(a01, 0), tr[v], b01, 0);
            yr[v] = vfmaq_laneq_f64(vdupq_laneq_f64(a01, 1), tr[v], b01, 1);
            zr[v] = vfmaq_laneq_f64(vdupq_laneq_f64(a23, 0), tr[v], b23, 0);
            xpr[v] = vfmaq_laneq_f64(vdupq_laneq_f64(a23, 1), tr[v], b23, 1);
            ypr[v] = vfmaq_laneq_f64(vdupq_laneq_f64(a45, 0), tr[v], b45, 0);
            zpr[v] = vfmaq_laneq_f64(vdupq_laneq_f64(a45, 1), tr[v], b45, 1);
            xi[v] = vmulq_laneq_f64(ti[v], b01, 0);
            yi[v] = vmulq_laneq_f64(ti[v], b01, 1);
            zi[v] = vmulq_laneq_f64(ti[v], b23, 0);
            xpi[v] = vmulq_laneq_f64(ti[v], b23, 1);
            ypi[v] = vmulq_laneq_f64(ti[v], b45, 0);
            zpi[v] = vmulq_laneq_f64(ti[v], b45, 1);
        }
        if (nc == 16) {
            #pragma clang loop unroll(full)
            for (int k = 2; k < 16; ++k) SERIES_STEP(k);
        } else if (nc == 12) {
            #pragma clang loop unroll(full)
            for (int k = 2; k < 12; ++k) SERIES_STEP(k);
        } else {
            for (int64_t k = 2; k < nc; ++k) SERIES_STEP(k);
        }

        uint64x2_t stop[VECTORS], fail[VECTORS];
        for (int v = 0; v < VECTORS; ++v) {
            const float64x2_t ar = vsubq_f64(xr[v], x0[v]), br = vsubq_f64(yr[v], y0[v]),
                              cr = vsubq_f64(zr[v], z0[v]);
            const float64x2_t ai = xi[v], bi = yi[v], ci = zi[v];
            /* F = c.c and G = c.c' = F'/2 */
            float64x2_t fr = vfmsq_f64(vmulq_f64(ar, ar), ai, ai);
            fr = vfmsq_f64(vfmaq_f64(fr, br, br), bi, bi);
            fr = vfmsq_f64(vfmaq_f64(fr, cr, cr), ci, ci);
            float64x2_t fi = vmulq_f64(ar, ai);
            fi = vfmaq_f64(vfmaq_f64(fi, br, bi), cr, ci);
            fi = vaddq_f64(fi, fi);
            float64x2_t gr = vfmsq_f64(vmulq_f64(ar, xpr[v]), ai, xpi[v]);
            gr = vfmsq_f64(vfmaq_f64(gr, br, ypr[v]), bi, ypi[v]);
            gr = vfmsq_f64(vfmaq_f64(gr, cr, zpr[v]), ci, zpi[v]);
            float64x2_t gi = vfmaq_f64(vmulq_f64(ar, xpi[v]), ai, xpr[v]);
            gi = vfmaq_f64(vfmaq_f64(gi, br, ypi[v]), bi, ypr[v]);
            gi = vfmaq_f64(vfmaq_f64(gi, cr, zpi[v]), ci, zpr[v]);
            float64x2_t ccr = vfmsq_f64(vmulq_f64(xpr[v], xpr[v]), xpi[v], xpi[v]);
            ccr = vfmsq_f64(vfmaq_f64(ccr, ypr[v], ypr[v]), ypi[v], ypi[v]);
            ccr = vfmsq_f64(vfmaq_f64(ccr, zpr[v], zpr[v]), zpi[v], zpi[v]);
            float64x2_t cci = vmulq_f64(xpr[v], xpi[v]);
            cci = vfmaq_f64(vfmaq_f64(cci, ypr[v], ypi[v]), zpr[v], zpi[v]);
            cci = vaddq_f64(cci, cci);
            /* q, a square root of G^2-FH, with Im q >= 0 */
            const float64x2_t qr = vsubq_f64(vfmsq_f64(vmulq_f64(gr, gr), gi, gi), vfmsq_f64(vmulq_f64(fr, ccr), fi, cci));
            const float64x2_t qi = vfmsq_f64(vfmsq_f64(vmulq_f64(vaddq_f64(gr, gr), gi), fr, cci), fi, ccr);
            const float64x2_t size = vsqrtq_f64(vfmaq_f64(vmulq_f64(qr, qr), qi, qi));
            const float64x2_t big = vsqrtq_f64(vfmaq_n_f64(vdupq_n_f64(1e-300), vaddq_f64(size, vabsq_f64(qr)), 0.5));
            const float64x2_t small = vdivq_f64(vmulq_n_f64(qi, 0.5), big);
            const uint64x2_t left = vcltzq_f64(qr), sign = vdupq_n_u64(1ull << 63);
            const float64x2_t sr = vbslq_f64(left, small, vbslq_f64(sign, qi, big));
            const float64x2_t si = vmaxq_f64(vbslq_f64(left, big, vabsq_f64(small)), vdupq_n_f64(1e-30));
            /* dt = -F/(G+q) = -F conj(G+q) / |G+q|^2 */
            gr = vfmaq_f64(gr, side[v], sr);
            gi = vfmaq_f64(gi, side[v], si);
            const float64x2_t den = vfmaq_f64(vmulq_f64(gr, gr), gi, gi);
            const float64x2_t scale = vdivq_f64(vdupq_n_f64(-1), den);
            const float64x2_t dtr = vmulq_f64(vfmaq_f64(vmulq_f64(fr, gr), fi, gi), scale);
            const float64x2_t dti = vmulq_f64(vfmsq_f64(vmulq_f64(fi, gr), fr, gi), scale);
            tr[v] = vaddq_f64(tr[v], dtr);
            ti[v] = vmulq_f64(side[v], vmaxq_f64(vabsq_f64(vaddq_f64(ti[v], dti)), vdupq_n_f64(1e-15)));
            /* 2 bow^2 |dt|^4 (Im t^2 + 4 |dt|^2) < tol^2 Im t^2 is enough for the bound above. */
            const float64x2_t dt2 = vfmaq_f64(vmulq_f64(dtr, dtr), dti, dti), y2 = vmulq_f64(ti[v], ti[v]);
            const float64x2_t rest = vmulq_f64(vmulq_n_f64(vmulq_f64(dt2, dt2), 2*bow*bow), vfmaq_n_f64(y2, dt2, 4));
            const uint64x2_t later = {iters[2*v] ? ~0ull : 0, iters[2*v + 1] ? ~0ull : 0};
            stop[v] = vorrq_u64(vcltq_f64(dt2, vdupq_n_f64(tol*tol)),
                                vandq_u64(later, vcltq_f64(rest, vmulq_n_f64(y2, tol*tol))));
            /* A NaN denominator fails both comparisons and counts as not normal. */
            const uint64x2_t normal = vandq_u64(vcgtq_f64(den, vdupq_n_f64(DBL_MIN)),
                                                vcltq_f64(den, vdupq_n_f64(DBL_MAX/4)));
            fail[v] = veorq_u64(normal, vdupq_n_u64(~0ull));
        }

        for (int l = 0; l < LANES; ++l) {
            if (slot[l] < 0) continue;
            const int v = l >> 1, lane = l & 1;
            const int failed = lane_set(fail[v], lane), stopped = lane_set(stop[v], lane);
            if (!failed && !stopped && ++iters[l] < MAX_ITER) continue;
            const int64_t j = pairs[slot[l]];
            double _Complex root;
            __real__ root = get_lane(tr[v], lane);
            __imag__ root = get_lane(ti[v], lane);
            troot[edge + edges*j] = root;
            flags[edge + edges*j] = !failed && stopped;
            if (next < count) {
                const int64_t jn = pairs[next];
                const double _Complex t = tinit[edge + edges*jn];
                tr[v] = set_lane(tr[v], lane, creal(t));
                side[v] = set_lane(side[v], lane, copysign(1, cimag(t)));
                ti[v] = set_lane(ti[v], lane, copysign(fmax(fabs(cimag(t)), 1e-15), cimag(t)));
                x0[v] = set_lane(x0[v], lane, tx[3*jn]);
                y0[v] = set_lane(y0[v], lane, tx[3*jn + 1]);
                z0[v] = set_lane(z0[v], lane, tx[3*jn + 2]);
                slot[l] = next++;
                iters[l] = 0;
            } else {
                slot[l] = -1;
                --active;
            }
        }
    }
    return 0;
}
