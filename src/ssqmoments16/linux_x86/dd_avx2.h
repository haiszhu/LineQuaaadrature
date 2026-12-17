#pragma GCC push_options
#pragma GCC target("avx2,fma")
/* Double-double arithmetic for the Linux x86-64 moment paths.
 *
 * vdd holds two independent double-double values, one per AVX2/FMA lane; dd is the
 * scalar form. The error-free transformations need IEEE binary64 rounding with
 * no reassociation or contraction: compile with -ffp-contract=off and never
 * with fast-math. Explicit FMA recovers product rounding errors.
 *
 * The kernels below follow the same formulas as the binary128 Fortran path.
 * They are arranged to shorten dependency chains: endpoint pairs share AVX2/FMA
 * lanes, products feed a sum before one renormalization, the moment
 * recurrence never renormalizes its state, and series terms below 1e-33 of
 * the result are summed in binary64. */
#ifndef SSQMOMENTS16_DD_AVX2_H
#define SSQMOMENTS16_DD_AVX2_H

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef __m128d v2;
typedef struct { v2 hi, lo; } vdd;
typedef struct { vdd re, im; } vcdd;
typedef struct { double hi, lo; } dd;

static inline v2 negate(v2 x) { return _mm_xor_pd(x, _mm_set1_pd(-0.0)); }
static inline v2 fused_add(v2 sum, v2 a, v2 b) { return _mm_fmadd_pd(a, b, sum); }
static inline v2 fused_sub(v2 sum, v2 a, v2 b) { return _mm_fnmadd_pd(a, b, sum); }
static inline v2 swap_lanes(v2 x) { return _mm_shuffle_pd(x, x, 1); }
static inline v2 broadcast_lane(v2 x, int lane)
{
    return lane == 0 ? _mm_unpacklo_pd(x, x) : _mm_unpackhi_pd(x, x);
}
static inline double get_lane(v2 x, int lane)
{
    return _mm_cvtsd_f64(lane == 0 ? x : _mm_unpackhi_pd(x, x));
}
static inline void store_lane(double *out, v2 x, int lane)
{
    *out = get_lane(x, lane);
}

static inline v2 v2_pair(double lane0, double lane1) { return _mm_setr_pd(lane0, lane1); }
static inline v2 v2_splat(double x) { return _mm_set1_pd(x); }
static inline vdd vdd_number(v2 x) { return (vdd){x, _mm_set1_pd(0)}; }
static inline vdd vdd_splat(dd x) { return (vdd){_mm_set1_pd(x.hi), _mm_set1_pd(x.lo)}; }
static inline dd vdd_lane0(vdd x) { return (dd){get_lane(x.hi, 0), get_lane(x.lo, 0)}; }
static inline dd vdd_lane1(vdd x) { return (dd){get_lane(x.hi, 1), get_lane(x.lo, 1)}; }

/* ---- Two-lane double-double. ---- */

/* Exact when |a| >= |b| or a == 0. */
static inline vdd vdd_quick(v2 a, v2 b)
{
    v2 s = _mm_add_pd(a, b);
    return (vdd){s, _mm_sub_pd(b, _mm_sub_pd(s, a))};
}
static inline vdd vdd_two_sum(v2 a, v2 b)
{
    v2 s = _mm_add_pd(a, b);
    v2 bb = _mm_sub_pd(s, a);
    return (vdd){s, _mm_add_pd(_mm_sub_pd(a, _mm_sub_pd(s, bb)), _mm_sub_pd(b, bb))};
}
static inline vdd vdd_prod(v2 a, v2 b)
{
    v2 p = _mm_mul_pd(a, b);
    return (vdd){p, fused_add(negate(p), a, b)};
}
static inline vdd vdd_neg(vdd a) { return (vdd){negate(a.hi), negate(a.lo)}; }
static inline vdd vdd_add(vdd a, vdd b)
{
    vdd s = vdd_two_sum(a.hi, b.hi);
    return vdd_quick(s.hi, _mm_add_pd(s.lo, _mm_add_pd(a.lo, b.lo)));
}
static inline vdd vdd_sub(vdd a, vdd b) { return vdd_add(a, vdd_neg(b)); }
static inline vdd vdd_mul(vdd a, vdd b)
{
    v2 p = _mm_mul_pd(a.hi, b.hi);
    v2 e = fused_add(negate(p), a.hi, b.hi);
    e = _mm_add_pd(e, fused_add(_mm_mul_pd(a.lo, b.hi), a.hi, b.lo));
    return vdd_quick(p, e);
}
/* a*b + c, renormalized once. */
static inline vdd vdd_mul_add(vdd a, vdd b, vdd c)
{
    v2 p = _mm_mul_pd(a.hi, b.hi);
    v2 e = fused_add(negate(p), a.hi, b.hi);
    v2 tail = _mm_add_pd(e, _mm_add_pd(fused_add(_mm_mul_pd(a.lo, b.hi), a.hi, b.lo), c.lo));
    vdd s = vdd_two_sum(p, c.hi);
    return vdd_quick(s.hi, _mm_add_pd(s.lo, tail));
}
/* a*b + c*d, renormalized once. */
static inline vdd vdd_dot2(vdd a, vdd b, vdd c, vdd d)
{
    v2 p = _mm_mul_pd(a.hi, b.hi), q = _mm_mul_pd(c.hi, d.hi);
    v2 ep = fused_add(negate(p), a.hi, b.hi), eq = fused_add(negate(q), c.hi, d.hi);
    v2 cross = _mm_add_pd(fused_add(_mm_mul_pd(a.lo, b.hi), a.hi, b.lo),
                         fused_add(_mm_mul_pd(c.lo, d.hi), c.hi, d.lo));
    vdd s = vdd_two_sum(p, q);
    return vdd_quick(s.hi, _mm_add_pd(s.lo, _mm_add_pd(_mm_add_pd(ep, eq), cross)));
}
/* a.hi - q*b.hi is exact for the rounded quotient q, so one correction
 * quotient completes the double-double result. */
static inline vdd vdd_div(vdd a, vdd b)
{
    v2 q = _mm_div_pd(a.hi, b.hi);
    v2 p = _mm_mul_pd(q, b.hi);
    v2 e = fused_add(negate(p), q, b.hi);
    v2 r = _mm_add_pd(_mm_sub_pd(_mm_sub_pd(a.hi, p), e), fused_sub(a.lo, q, b.lo));
    return vdd_quick(q, _mm_div_pd(r, b.hi));
}
static inline vdd vdd_sqrt(vdd a)
{
    v2 r = _mm_sqrt_pd(a.hi);
    v2 p = _mm_mul_pd(r, r);
    v2 e = fused_add(negate(p), r, r);
    v2 residual = _mm_add_pd(_mm_sub_pd(_mm_sub_pd(a.hi, p), e), a.lo);
    return vdd_quick(r, _mm_div_pd(residual, _mm_add_pd(r, r)));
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

#include "../apple_arm64/log_table.inc"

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
    v2 u2_hi = broadcast_lane(seed.distance.hi, 1), u2_lo = broadcast_lane(seed.distance.lo, 1);
    v2 sign = v2_pair(-1, 1);
    v2 u1_hi = _mm_mul_pd(broadcast_lane(seed.distance.hi, 0), sign);
    v2 u1_lo = _mm_mul_pd(broadcast_lane(seed.distance.lo, 0), sign);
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

#include "../apple_arm64/recurrence_coefficients.inc"

/* a*b with the rounding error and cross terms left in the low part, not
 * renormalized: hi + lo is the double-double product. */
static inline vdd vdd_mul_lazy(vdd a, vdd b)
{
    v2 p = _mm_mul_pd(a.hi, b.hi);
    v2 e = fused_add(negate(p), a.hi, b.hi);
    return (vdd){p, _mm_add_pd(e, fused_add(_mm_mul_pd(a.lo, b.hi), a.hi, b.lo))};
}

/* alpha*current + beta*previous + forcing. The high part is one product and
 * one sum, so the loop-carried chain is a multiply and an add. The rounding
 * errors of both, found exactly by FMA and TwoSum, and the cross terms go to
 * the low part, which is never renormalized: hi + lo carries the
 * double-double value and |lo| stays within a few ulps of the summands. */
static inline vdd recurrence_step(vdd alpha, vdd beta, vdd forcing, vdd previous, vdd current)
{
    /* Everything but alpha*current is ready one step early. */
    v2 rp = _mm_mul_pd(beta.hi, previous.hi);
    v2 rp_error = fused_add(negate(rp), beta.hi, previous.hi);
    vdd rest = vdd_two_sum(rp, forcing.hi);
    v2 rest_cross = fused_add(_mm_mul_pd(beta.lo, previous.hi), beta.hi, previous.lo);
    v2 rest_lo = _mm_add_pd(_mm_add_pd(rest.lo, rp_error), _mm_add_pd(rest_cross, forcing.lo));

    v2 p = _mm_mul_pd(alpha.hi, current.hi);
    v2 p_error = fused_add(negate(p), alpha.hi, current.hi);
    vdd s = vdd_two_sum(p, rest.hi);
    v2 cross = fused_add(_mm_mul_pd(alpha.lo, current.hi), alpha.hi, current.lo);
    return (vdd){s.hi, _mm_add_pd(s.lo, _mm_add_pd(_mm_add_pd(p_error, cross), rest_lo))};
}

/* Lane 0 advances I1: k m[k] = B[(k+1)%2] + (2k-1) a m[k-1] - (k-1) c m[k-2].
 * Lane 1 advances X[k] = 2p X[k-1] - (p^2+q^2) X[k-2] + m[k-2], which is the
 * I3 (p,q)=(a,b) or I12 recurrence. The reciprocal of k is folded into the
 * tabulated coefficients. The state stays unnormalized (see recurrence_step);
 * each output is the double nearest hi + lo. Lane 0 never reads lane 1.
 * I5 and I7 use the four-lane recurrence in nearby_moments.c. */
static inline void pair_recurrence(int64_t n, double a, double b, double p, double q,
                                   vdd previous, vdd current, vdd bounds,
                                   double *out0, double *out1)
{
    const v2 centers = v2_pair(a, p), widths = v2_pair(b, q);
    const vdd minus_radius_sq = vdd_neg(vdd_mul_add(vdd_number(centers), vdd_number(centers),
                                                    vdd_prod(widths, widths)));
    /* Lane 0 of each holds the forcing bound B[(k+1)%2] for odd or even k. */
    const vdd odd_bound = bounds;
    const vdd even_bound = {swap_lanes(bounds.hi), swap_lanes(bounds.lo)};
    out0[0] = get_lane(previous.hi, 0);
    out1[0] = get_lane(previous.hi, 1);
    out0[1] = get_lane(current.hi, 0);
    out1[1] = get_lane(current.hi, 1);
#define PAIR_RECURRENCE_STEP(k, bound)                                                     \
    do {                                                                                   \
        const double *c = recurrence_coefficients[k];                                     \
        const vdd alpha = vdd_mul_lazy(vdd_number(centers), (vdd){_mm_loadu_pd(c), _mm_loadu_pd(c + 2)}); \
        const vdd beta = vdd_mul_lazy(minus_radius_sq, (vdd){_mm_loadu_pd(c + 4), _mm_loadu_pd(c + 6)}); \
        /* Lane 0 forcing B[(k+1)%2]/k; lane 1 forcing m[k-2]. */                        \
        const vdd source = {_mm_unpacklo_pd((bound).hi, previous.hi), _mm_unpacklo_pd((bound).lo, previous.lo)}; \
        const vdd forcing = vdd_mul_lazy(source, (vdd){_mm_loadu_pd(c + 8), _mm_loadu_pd(c + 10)}); \
        const vdd next = recurrence_step(alpha, beta, forcing, previous, current);         \
        const v2 value = _mm_add_pd(next.hi, next.lo);                                       \
        store_lane(out0 + (k), value, 0);                                               \
        store_lane(out1 + (k), value, 1);                                               \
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

#pragma GCC pop_options
