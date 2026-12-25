/* Double-double arithmetic for the Apple ARM64 moment paths.
 *
 * vdd holds two independent double-double values, one per NEON lane; dd is the
 * scalar form. The error-free transformations need IEEE binary64 rounding with
 * no reassociation or contraction: compile with -ffp-contract=off and never
 * with fast-math. Explicit FMA recovers product rounding errors.
 *
 * The kernels below follow the same formulas as the binary128 Fortran path.
 * They are arranged to shorten dependency chains: endpoint pairs share NEON
 * lanes, products feed a sum before one renormalization, the moment
 * recurrence never renormalizes its state, and the higher terms of the
 * nearby-root series are summed in binary64. */
#ifndef SSQMOMENTS16_DD_NEON_H
#define SSQMOMENTS16_DD_NEON_H

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef float64x2_t v2;
typedef struct { v2 hi, lo; } vdd;
typedef struct { vdd re, im; } vcdd;
typedef struct { double hi, lo; } dd;

static inline v2 v2_pair(double lane0, double lane1) { return (v2){lane0, lane1}; }
static inline v2 v2_splat(double x) { return vdupq_n_f64(x); }
static inline vdd vdd_number(v2 x) { return (vdd){x, vdupq_n_f64(0)}; }
static inline vdd vdd_splat(dd x) { return (vdd){vdupq_n_f64(x.hi), vdupq_n_f64(x.lo)}; }
static inline dd vdd_lane0(vdd x) { return (dd){vgetq_lane_f64(x.hi, 0), vgetq_lane_f64(x.lo, 0)}; }
static inline dd vdd_lane1(vdd x) { return (dd){vgetq_lane_f64(x.hi, 1), vgetq_lane_f64(x.lo, 1)}; }

/* ---- Two-lane double-double. ---- */

/* Exact when |a| >= |b| or a == 0. */
static inline vdd vdd_quick(v2 a, v2 b)
{
    v2 s = vaddq_f64(a, b);
    return (vdd){s, vsubq_f64(b, vsubq_f64(s, a))};
}
static inline vdd vdd_two_sum(v2 a, v2 b)
{
    v2 s = vaddq_f64(a, b);
    v2 bb = vsubq_f64(s, a);
    return (vdd){s, vaddq_f64(vsubq_f64(a, vsubq_f64(s, bb)), vsubq_f64(b, bb))};
}
static inline vdd vdd_prod(v2 a, v2 b)
{
    v2 p = vmulq_f64(a, b);
    return (vdd){p, vfmaq_f64(vnegq_f64(p), a, b)};
}
static inline vdd vdd_neg(vdd a) { return (vdd){vnegq_f64(a.hi), vnegq_f64(a.lo)}; }
static inline vdd vdd_add(vdd a, vdd b)
{
    vdd s = vdd_two_sum(a.hi, b.hi);
    return vdd_quick(s.hi, vaddq_f64(s.lo, vaddq_f64(a.lo, b.lo)));
}
static inline vdd vdd_sub(vdd a, vdd b) { return vdd_add(a, vdd_neg(b)); }
static inline vdd vdd_mul(vdd a, vdd b)
{
    v2 p = vmulq_f64(a.hi, b.hi);
    v2 e = vfmaq_f64(vnegq_f64(p), a.hi, b.hi);
    e = vaddq_f64(e, vfmaq_f64(vmulq_f64(a.lo, b.hi), a.hi, b.lo));
    return vdd_quick(p, e);
}
/* a*b + c, renormalized once. */
static inline vdd vdd_mul_add(vdd a, vdd b, vdd c)
{
    v2 p = vmulq_f64(a.hi, b.hi);
    v2 e = vfmaq_f64(vnegq_f64(p), a.hi, b.hi);
    v2 tail = vaddq_f64(e, vaddq_f64(vfmaq_f64(vmulq_f64(a.lo, b.hi), a.hi, b.lo), c.lo));
    vdd s = vdd_two_sum(p, c.hi);
    return vdd_quick(s.hi, vaddq_f64(s.lo, tail));
}
/* a*b + c*d, renormalized once. */
static inline vdd vdd_dot2(vdd a, vdd b, vdd c, vdd d)
{
    v2 p = vmulq_f64(a.hi, b.hi), q = vmulq_f64(c.hi, d.hi);
    v2 ep = vfmaq_f64(vnegq_f64(p), a.hi, b.hi), eq = vfmaq_f64(vnegq_f64(q), c.hi, d.hi);
    v2 cross = vaddq_f64(vfmaq_f64(vmulq_f64(a.lo, b.hi), a.hi, b.lo),
                         vfmaq_f64(vmulq_f64(c.lo, d.hi), c.hi, d.lo));
    vdd s = vdd_two_sum(p, q);
    return vdd_quick(s.hi, vaddq_f64(s.lo, vaddq_f64(vaddq_f64(ep, eq), cross)));
}
/* a.hi - q*b.hi is exact for the rounded quotient q, so one correction
 * quotient completes the double-double result. */
static inline vdd vdd_div(vdd a, vdd b)
{
    v2 q = vdivq_f64(a.hi, b.hi);
    v2 p = vmulq_f64(q, b.hi);
    v2 e = vfmaq_f64(vnegq_f64(p), q, b.hi);
    v2 r = vaddq_f64(vsubq_f64(vsubq_f64(a.hi, p), e), vfmsq_f64(a.lo, q, b.lo));
    return vdd_quick(q, vdivq_f64(r, b.hi));
}
static inline vdd vdd_sqrt(vdd a)
{
    v2 r = vsqrtq_f64(a.hi);
    v2 p = vmulq_f64(r, r);
    v2 e = vfmaq_f64(vnegq_f64(p), r, r);
    v2 residual = vaddq_f64(vsubq_f64(vsubq_f64(a.hi, p), e), a.lo);
    return vdd_quick(r, vdivq_f64(residual, vaddq_f64(r, r)));
}
static inline vcdd vcdd_mul(vcdd a, vcdd b)
{
    return (vcdd){vdd_dot2(a.re, b.re, vdd_neg(a.im), b.im), vdd_dot2(a.re, b.im, a.im, b.re)};
}

/* ---- Scalar double-double. ---- */

static inline dd dd_quick(double a, double b)
{
    double s = a + b;
    return (dd){s, b - (s - a)};
}
static inline dd dd_two_sum(double a, double b)
{
    double s = a + b, bb = s - a;
    return (dd){s, (a - (s - bb)) + (b - bb)};
}
static inline dd dd_neg(dd a) { return (dd){-a.hi, -a.lo}; }
static inline dd dd_add(dd a, dd b)
{
    dd s = dd_two_sum(a.hi, b.hi);
    return dd_quick(s.hi, s.lo + (a.lo + b.lo));
}
static inline dd dd_sub(dd a, dd b) { return dd_add(a, dd_neg(b)); }
static inline dd dd_mul(dd a, dd b)
{
    double p = a.hi * b.hi;
    double e = fma(a.hi, b.hi, -p) + fma(a.hi, b.lo, a.lo * b.hi);
    return dd_quick(p, e);
}
static inline dd dd_mul_add(dd a, dd b, dd c)
{
    double p = a.hi * b.hi;
    double tail = fma(a.hi, b.hi, -p) + (fma(a.hi, b.lo, a.lo * b.hi) + c.lo);
    dd s = dd_two_sum(p, c.hi);
    return dd_quick(s.hi, s.lo + tail);
}
static inline dd dd_div(dd a, dd b)
{
    double q = a.hi / b.hi;
    double p = q * b.hi;
    double r = ((a.hi - p) - fma(q, b.hi, -p)) + fma(-q, b.lo, a.lo);
    return dd_quick(q, r / b.hi);
}

/* ---- Logarithm. ---- */

#include "../portable/log_table.inc"

/* Natural logarithm of a positive normal double-double. With x = 2^e m,
 * m in [sqrt(1/2), sqrt(2)) and c = i/256 nearest m,
 * log x = e log 2 + log c + 2 atanh(r), r = (m-c)/(m+c), |r| < 0.0014.
 * The atanh series keeps r^2 and r^4 in double-double; the binary64 tail
 * contributes below 1e-34 of the result. */
static inline dd dd_log(dd x)
{
    const dd ln2 = {0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56};
    const dd third = {0x1.5555555555555p-2, 0x1.5555555555555p-56};
    const dd fifth = {0x1.999999999999ap-3, -0x1.999999999999ap-57};
    uint64_t bits;
    memcpy(&bits, &x.hi, sizeof bits);
    int64_t exponent = (int64_t)((bits >> 52) & 0x7ff) - 1023;
    if ((bits & 0x000fffffffffffffULL) >= 0x6a09e667f3bcdULL) ++exponent;
    uint64_t scale_bits = (uint64_t)(1023 - exponent) << 52;
    double scale;
    memcpy(&scale, &scale_bits, sizeof scale);
    double mh = x.hi * scale, ml = x.lo * scale;
    int index = (int)(mh * 256.0 + 0.5);
    double center = index * (1.0 / 256);
    /* The table entry and the exponent term do not depend on r. */
    dd offset = dd_add((dd){log_table[index - 181][0], log_table[index - 181][1]},
                       dd_mul((dd){(double)exponent, 0}, ln2));
    dd numerator = dd_two_sum(mh - center, ml);
    dd s = dd_two_sum(mh, center);
    dd denominator = dd_quick(s.hi, s.lo + ml);
    dd r = dd_div(numerator, denominator);
    dd r2 = dd_mul(r, r);
    double tail = 1.0/7 + r2.hi * (1.0/9 + r2.hi * (1.0/11));
    dd quintic = dd_add(fifth, (dd){r2.hi * tail, 0});
    dd cubic = dd_mul_add(r2, quintic, third);
    dd series = dd_mul_add(r2, cubic, (dd){1, 0});
    dd atanh_r = dd_mul(r, series);
    return dd_add(offset, (dd){2 * atanh_r.hi, 2 * atanh_r.lo});
}

/* ---- Moment kernels. ---- */

/* Single-root seeds. Lane 0 belongs to the endpoint t=-1 and lane 1 to t=1.
 * distance holds |t-z| at both endpoints; bounds holds (u2-u1, u2+u1). */
typedef struct {
    vdd distance, bounds;
    dd first, second;
} single_seed;

static inline single_seed seed_single(double a, double b)
{
    single_seed seed;
    vdd width_sq = vdd_prod(v2_splat(b), v2_splat(b));
    vdd offset = vdd_two_sum(v2_splat(1), v2_pair(a, -a));
    seed.distance = vdd_sqrt(vdd_mul_add(offset, offset, width_sq));
    /* bounds = u2 -/+ u1 */
    v2 u2_hi = vdupq_laneq_f64(seed.distance.hi, 1), u2_lo = vdupq_laneq_f64(seed.distance.lo, 1);
    v2 sign = v2_pair(-1, 1);
    v2 u1_hi = vmulq_f64(vdupq_laneq_f64(seed.distance.hi, 0), sign);
    v2 u1_lo = vmulq_f64(vdupq_laneq_f64(seed.distance.lo, 0), sign);
    seed.bounds = vdd_add((vdd){u2_hi, u2_lo}, (vdd){u1_hi, u1_lo});

    dd u1 = vdd_lane0(seed.distance), u2 = vdd_lane1(seed.distance);
    dd far = a >= 0 ? u1 : u2, near = a >= 0 ? u2 : u1;
    double abs_a = fabs(a);
    dd outer = dd_add(dd_two_sum(1, abs_a), far);
    dd gap = dd_two_sum(1, -abs_a);
    dd numerator, denominator;
    if (gap.hi > 0) {
        /* outer / (b^2 / (near + gap)) avoids the cancelling near - gap. */
        numerator = dd_mul(outer, dd_add(near, gap));
        denominator = vdd_lane0(width_sq);
    } else {
        numerator = outer;
        denominator = dd_sub(near, gap);
    }
    seed.first = dd_log(dd_div(numerator, denominator));
    seed.second = dd_mul_add((dd){a, 0}, seed.first, vdd_lane0(seed.bounds));
    return seed;
}

#include "../portable/recurrence_coefficients.inc"

/* a*b with the rounding error and cross terms left in the low part, not
 * renormalized: hi + lo is the double-double product. */
static inline vdd vdd_mul_lazy(vdd a, vdd b)
{
    v2 p = vmulq_f64(a.hi, b.hi);
    v2 e = vfmaq_f64(vnegq_f64(p), a.hi, b.hi);
    return (vdd){p, vaddq_f64(e, vfmaq_f64(vmulq_f64(a.lo, b.hi), a.hi, b.lo))};
}

/* alpha*current + beta*previous + forcing. The high part is one product and
 * one sum, so the loop-carried chain is a multiply and an add. The rounding
 * errors of both, found exactly by FMA and TwoSum, and the cross terms go to
 * the low part, which is never renormalized: hi + lo carries the
 * double-double value and |lo| stays within a few ulps of the summands. */
static inline vdd recurrence_step(vdd alpha, vdd beta, vdd forcing, vdd previous, vdd current)
{
    /* Everything but alpha*current is ready one step early. */
    v2 rp = vmulq_f64(beta.hi, previous.hi);
    v2 rp_error = vfmaq_f64(vnegq_f64(rp), beta.hi, previous.hi);
    vdd rest = vdd_two_sum(rp, forcing.hi);
    v2 rest_cross = vfmaq_f64(vmulq_f64(beta.lo, previous.hi), beta.hi, previous.lo);
    v2 rest_lo = vaddq_f64(vaddq_f64(rest.lo, rp_error), vaddq_f64(rest_cross, forcing.lo));

    v2 p = vmulq_f64(alpha.hi, current.hi);
    v2 p_error = vfmaq_f64(vnegq_f64(p), alpha.hi, current.hi);
    vdd s = vdd_two_sum(p, rest.hi);
    v2 cross = vfmaq_f64(vmulq_f64(alpha.lo, current.hi), alpha.hi, current.lo);
    return (vdd){s.hi, vaddq_f64(s.lo, vaddq_f64(vaddq_f64(p_error, cross), rest_lo))};
}

/* Lane 0 advances I1: k m[k] = B[(k+1)%2] + (2k-1) a m[k-1] - (k-1) c m[k-2].
 * Lane 1 advances X[k] = 2p X[k-1] - (p^2+q^2) X[k-2] + m[k-2], which is the
 * I3 (p,q)=(a,b) or I12 recurrence. The reciprocal of k is folded into the
 * tabulated coefficients. The state stays unnormalized (see recurrence_step);
 * each output is the double nearest hi + lo. Lane 0 never reads lane 1.
 * With higher = {Y[0], Y[1], Z[0], Z[1]}, out2 and out3 receive
 * Y[k] = 2p Y[k-1] - (p^2+q^2) Y[k-2] + X[k-2] and Z[k], the same with Y[k-2]
 * for X[k-2]: I5 after I3 and I7 after I5, lanes 1 and 0 of a second state,
 * both with lane 1's coefficients and the forcing as it stands, unnormalized.
 * out3 = 0 reads only Y[0] and Y[1] and leaves lane 0 idle; higher = 0 leaves
 * out2 and out3 alone. */
static inline void pair_recurrence(int64_t n, double a, double b, double p, double q,
                                   vdd previous, vdd current, vdd bounds,
                                   double *out0, double *out1, const dd *higher, double *out2, double *out3)
{
    const v2 centers = v2_pair(a, p), widths = v2_pair(b, q);
    const vdd minus_radius_sq = vdd_neg(vdd_mul_add(vdd_number(centers), vdd_number(centers),
                                                    vdd_prod(widths, widths)));
    /* Lane 0 of each holds the forcing bound B[(k+1)%2] for odd or even k. */
    const vdd odd_bound = bounds;
    const vdd even_bound = {vextq_f64(bounds.hi, bounds.hi, 1), vextq_f64(bounds.lo, bounds.lo, 1)};
    out0[0] = vgetq_lane_f64(previous.hi, 0);
    out1[0] = vgetq_lane_f64(previous.hi, 1);
    out0[1] = vgetq_lane_f64(current.hi, 0);
    out1[1] = vgetq_lane_f64(current.hi, 1);
    vdd higher_previous = vdd_number(v2_splat(0)), higher_current = higher_previous;
    if (higher) {
        const dd zero = {0, 0}, z0 = out3 ? higher[2] : zero, z1 = out3 ? higher[3] : zero;
        higher_previous = (vdd){v2_pair(z0.hi, higher[0].hi), v2_pair(z0.lo, higher[0].lo)};
        higher_current = (vdd){v2_pair(z1.hi, higher[1].hi), v2_pair(z1.lo, higher[1].lo)};
        out2[0] = higher[0].hi;
        out2[1] = higher[1].hi;
        if (out3) {
            out3[0] = z0.hi;
            out3[1] = z1.hi;
        }
    }
#define PAIR_RECURRENCE_STEP(k, bound)                                                     \
    do {                                                                                   \
        const double *c = recurrence_coefficients[k];                                     \
        const vdd alpha = vdd_mul_lazy(vdd_number(centers), (vdd){vld1q_f64(c), vld1q_f64(c + 2)}); \
        const vdd beta = vdd_mul_lazy(minus_radius_sq, (vdd){vld1q_f64(c + 4), vld1q_f64(c + 6)}); \
        /* Lane 0 forcing B[(k+1)%2]/k; lane 1 forcing m[k-2]. */                        \
        const vdd source = {vzip1q_f64((bound).hi, previous.hi), vzip1q_f64((bound).lo, previous.lo)}; \
        const vdd forcing = vdd_mul_lazy(source, (vdd){vld1q_f64(c + 8), vld1q_f64(c + 10)}); \
        const vdd next = recurrence_step(alpha, beta, forcing, previous, current);         \
        const v2 value = vaddq_f64(next.hi, next.lo);                                       \
        vst1q_lane_f64(out0 + (k), value, 0);                                               \
        vst1q_lane_f64(out1 + (k), value, 1);                                               \
        if (higher) {                                                                       \
            /* Lane 1 as it stands: forcing X[k-2]. With out3, lane 0 takes lane 1's       \
             * coefficients and the forcing Y[k-2]. */                                      \
            vdd alpha1 = alpha, beta1 = beta, forcing1 = previous;                          \
            if (out3) {                                                                     \
                alpha1 = (vdd){vdupq_laneq_f64(alpha.hi, 1), vdupq_laneq_f64(alpha.lo, 1)}; \
                beta1 = (vdd){vdupq_laneq_f64(beta.hi, 1), vdupq_laneq_f64(beta.lo, 1)};    \
                forcing1 = (vdd){vzip2q_f64(higher_previous.hi, previous.hi),               \
                                 vzip2q_f64(higher_previous.lo, previous.lo)};              \
            }                                                                               \
            const vdd higher_next = recurrence_step(alpha1, beta1, forcing1, higher_previous, higher_current); \
            const v2 higher_value = vaddq_f64(higher_next.hi, higher_next.lo);              \
            vst1q_lane_f64(out2 + (k), higher_value, 1);                                    \
            if (out3) vst1q_lane_f64(out3 + (k), higher_value, 0);                          \
            higher_previous = higher_current;                                               \
            higher_current = higher_next;                                                   \
        }                                                                                   \
        previous = current;                                                                 \
        current = next;                                                                     \
    } while (0)
    int64_t k = 2;
    for (; k + 1 < n; k += 2) {
        PAIR_RECURRENCE_STEP(k, even_bound);
        PAIR_RECURRENCE_STEP(k + 1, odd_bound);
    }
    if (k < n) PAIR_RECURRENCE_STEP(k, even_bound);
#undef PAIR_RECURRENCE_STEP
}

#endif
