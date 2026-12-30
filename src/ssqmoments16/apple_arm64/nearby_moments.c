#include "dd_neon.h"
#include <complex.h>

/* Nearby-root I1/I3/I5/I7 and I12 seeds and recurrences in double-double.
 * Domains and formulas match the binary128 Fortran routines; each entry
 * returns nonzero when the caller must use that fallback. */

static inline int single_supported(double a, double b)
{
    return fabs(a) >= 1e-8 && fabs(a) <= 1.1 && b >= 0.001 && b <= 0.5;
}

typedef struct {
    dd first, second;
    vdd inverse, parts, offset, width_sq;  /* also used for I5 and I7 */
} i3_seed;

static inline i3_seed seed_i3(double a, double b, vdd distance)
{
    /* I3(0) = (1+a)/(b^2 u1) + (1-a)/(b^2 u2), I3(1) = 1/u1 - 1/u2 + a I3(0).
     * Beyond an end the two parts of I3(0) cancel. Their sum is exactly
     * 4a / (u1 u2 ((1+a) u2 - (1-a) u1)), whose denominator adds terms of
     * one sign, as in the binary128 routine. */
    vdd offset = vdd_two_sum(v2_splat(1), v2_pair(a, -a));
    vdd inverse = vdd_div(vdd_number(v2_splat(1)), distance);
    vdd width_sq = vdd_prod(v2_splat(b), v2_splat(b)), parts = vdd_number(v2_splat(0));
    dd i3_first;
    if (fabs(a) > 1) {
        vdd swapped = {vextq_f64(distance.hi, distance.hi, 1),
                       vextq_f64(distance.lo, distance.lo, 1)};
        vdd cross = vdd_mul(offset, swapped);
        dd product = dd_mul(vdd_lane0(distance), vdd_lane1(distance));
        i3_first = dd_div((dd){4*a, 0}, dd_mul(product, dd_sub(vdd_lane0(cross), vdd_lane1(cross))));
    } else {
        parts = vdd_div(offset, vdd_mul(width_sq, distance));
        i3_first = dd_add(vdd_lane1(parts), vdd_lane0(parts));
    }
    dd i3_second = dd_mul_add((dd){a, 0}, i3_first, dd_sub(vdd_lane0(inverse), vdd_lane1(inverse)));
    return (i3_seed){i3_first, i3_second, inverse, parts, offset, width_sq};
}

int ssqmoments16_single_nearby_r64(int64_t n, double a, double b, double *i1, double *i3, double *i5, int max_power,
                                   double *i7)
{
    b = fabs(b);
    /* Near the symmetry axis, tiny odd moments need the binary128 seeds. */
    if (n < 2 || n > 24 || !single_supported(a, b)) return 1;
    single_seed seed = seed_single(a, b);
    double unused[24];
    vdd previous, current;
    if (max_power == 1) {
        /* Lane 1 is idle; lane 0 is the same arithmetic as the dual path. */
        previous = (vdd){v2_pair(seed.first.hi, 0), v2_pair(seed.first.lo, 0)};
        current = (vdd){v2_pair(seed.second.hi, 0), v2_pair(seed.second.lo, 0)};
        pair_recurrence(n, a, b, a, b, previous, current, seed.bounds, i1, unused, 0, 0, 0);
        return 0;
    }
    i3_seed x = seed_i3(a, b, seed.distance);
    dd i3_first = x.first, i3_second = x.second;
    previous = (vdd){v2_pair(seed.first.hi, i3_first.hi), v2_pair(seed.first.lo, i3_first.lo)};
    current = (vdd){v2_pair(seed.second.hi, i3_second.hi), v2_pair(seed.second.lo, i3_second.lo)};
    if (max_power < 5) {
        pair_recurrence(n, a, b, a, b, previous, current, seed.bounds, i1, i3, 0, 0, 0);
        return 0;
    }
    /* I5(0) = sum over the ends of the I3(0) part times (1/u^2 + 2/b^2)/3,
     * I5(1) = (1/u1^3 - 1/u2^3)/3 + a I5(0). Beyond an end the parts cancel
     * as for I3. From a point s beyond a, with u its distance to the root,
     * the tail integral of 1/|t-z|^5 is (2u+s) / (3 u^3 (u+s)^2), all terms
     * of one sign; I5(0) is the tail from the near end less the tail from
     * the far end, as in the binary128 routine.
     * I7 follows it: the I3(0) part times (3/u^4 + (4/b^2)(1/u^2 + 2/b^2))/15,
     * I7(1) = (1/u1^5 - 1/u2^5)/5 + a I7(0), and the tail
     * (3(u+s)^2 + 3u(u+s) + 2u^2) / (15 u^5 (u+s)^3). */
    vdd inverse = x.inverse, parts = x.parts;
    vdd offset = x.offset, width_sq = x.width_sq;
    const dd three = {3, 0}, five = {5, 0}, fifteen = {15, 0};
    const int seventh = max_power == 7;
    vdd inverse_sq = vdd_mul(inverse, inverse);
    vdd cube = vdd_mul(inverse_sq, inverse), fifth_power = vdd_mul(cube, inverse_sq);
    dd higher[4] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
    if (fabs(a) > 1) {
        v2 sign = a > 0 ? v2_pair(1, -1) : v2_pair(-1, 1);
        vdd s = {vmulq_f64(offset.hi, sign), vmulq_f64(offset.lo, sign)};
        vdd sum = vdd_add(seed.distance, s), sum_sq = vdd_mul(sum, sum), twice = vdd_add(sum, seed.distance);
        vdd tail = vdd_div(vdd_mul(twice, cube), sum_sq);
        dd near = a > 0 ? vdd_lane1(tail) : vdd_lane0(tail), far = a > 0 ? vdd_lane0(tail) : vdd_lane1(tail);
        higher[0] = dd_div(dd_sub(near, far), three);
        if (seventh) {
            vdd numerator = vdd_mul_add(vdd_number(v2_splat(3)), vdd_mul(sum, twice),
                                        vdd_mul(vdd_number(v2_splat(2)), vdd_mul(seed.distance, seed.distance)));
            tail = vdd_div(vdd_mul(numerator, fifth_power), vdd_mul(sum_sq, sum));
            near = a > 0 ? vdd_lane1(tail) : vdd_lane0(tail);
            far = a > 0 ? vdd_lane0(tail) : vdd_lane1(tail);
            higher[2] = dd_div(dd_sub(near, far), fifteen);
        }
    } else {
        vdd two_over = vdd_div(vdd_number(v2_splat(2)), width_sq), factor = vdd_add(inverse_sq, two_over);
        vdd terms = vdd_mul(parts, factor);
        higher[0] = dd_div(dd_add(vdd_lane1(terms), vdd_lane0(terms)), three);
        if (seventh) {
            vdd four_over = {vaddq_f64(two_over.hi, two_over.hi), vaddq_f64(two_over.lo, two_over.lo)};
            terms = vdd_mul(parts, vdd_mul_add(four_over, factor,
                                               vdd_mul(vdd_number(v2_splat(3)), vdd_mul(inverse_sq, inverse_sq))));
            higher[2] = dd_div(dd_add(vdd_lane1(terms), vdd_lane0(terms)), fifteen);
        }
    }
    higher[1] = dd_mul_add((dd){a, 0}, higher[0], dd_div(dd_sub(vdd_lane0(cube), vdd_lane1(cube)), three));
    if (seventh)
        higher[3] = dd_mul_add((dd){a, 0}, higher[2],
                               dd_div(dd_sub(vdd_lane0(fifth_power), vdd_lane1(fifth_power)), five));
    pair_recurrence(n, a, b, a, b, previous, current, seed.bounds, i1, i3, higher, i5, seventh ? i7 : 0);
    return 0;
}

typedef struct {
    dd m0, m1, x0, x1;
    vdd bounds;
} coupled_seed;

/* Binary64 Horner tail of S, one endpoint per lane. Both term counts
 * are constant at the call sites so the odd reciprocals fold at compile time. */
static inline __attribute__((always_inline)) vcdd dual_series_tail(v2 xr, v2 xi, int terms)
{
    v2 tr = v2_splat(1.0/(2*terms-1)), ti = v2_splat(0);
    for (int k = terms-2; k >= 8; --k) {
        v2 nr = vfmsq_f64(vmulq_f64(xr, tr), xi, ti);
        v2 ni = vfmaq_f64(vmulq_f64(xr, ti), xi, tr);
        tr = vaddq_f64(nr, v2_splat(1.0/(2*k+1)));
        ti = ni;
    }
    return (vcdd){vdd_number(tr), vdd_number(ti)};
}

/* I12 for nearby roots z=a+ib and w=p+iq. With c = w-a and delta = c^2+b^2,
 * J = 2 [v S(delta v^2)] from the right to the left endpoint, where
 * v = 1/(b + c u), u = s/(sqrt(s^2+b^2)+b), S(x) = sum x^k/(2k+1).
 * The I1 seeds are exactly those of ssqmoments16_single_nearby_r64. */
static int seed_dual(int64_t n, double a, double b, double p, double q, coupled_seed *out)
{
    b = fabs(b); q = fabs(q);
    /* Retain the short-recurrence domain and binary128 near the symmetry
     * axis, where odd moments can be tiny. */
    /* At 8 nodes the recurrence is short, and the weights need the moments only to an absolute error. */
    if (n == 8 ? !(fabs(a)<=1.5 && b>=0.002 && b<=0.7 && q>=0.001)
               : !(n>=2 && n<=24 && fabs(a)>=1e-8 && fabs(a)<=1.1 && b>=0.002 && b<=0.25 && q>=0.001)) return 0;
    double dx = p-a, dy = q-b;
    double delta_re = dx*dx-dy*(q+b), delta_im = 2*dx*q;
    /* eta = |delta|/b^2. Compare squares without a square root or division. */
    const double delta2 = delta_re*delta_re + delta_im*delta_im;
    const double b4 = (b*b)*(b*b);
    if (!(delta2 <= (0.15*0.15)*b4)) return 0;
    const int short_series = delta2 <= (0.04*0.04)*b4;
    if (n != 8 && dx*dx+dy*dy < 1e-26) return 0;

    single_seed seed = seed_single(a, b);

    /* Both endpoints share each operation: lane 0 is t=-1, lane 1 is t=1. */
    dd c_re = dd_two_sum(p, -a);
    vdd cr = vdd_splat(c_re);
    vdd b_lanes = vdd_number(v2_splat(b));
    vdd s = vdd_two_sum(v2_pair(-1, 1), v2_splat(-a));
    vdd u = vdd_div(s, vdd_add(seed.distance, b_lanes));
    vcdd v = {vdd_mul_add(cr, u, b_lanes), vdd_mul(vdd_number(v2_splat(q)), u)};
    vdd norm = vdd_dot2(v.re, v.re, v.im, v.im);
    vdd inverse_norm = vdd_div(vdd_number(v2_splat(1)), norm);
    vcdd w = {vdd_mul(v.re, inverse_norm), vdd_neg(vdd_mul(v.im, inverse_norm))};
    /* delta = (c - ib)(c + ib) = c_re^2 - (q-b)(q+b) + 2i c_re q */
    dd minus = dd_two_sum(q, -b), plus = dd_two_sum(q, b);
    dd delta_real = dd_sub(dd_mul(c_re, c_re), dd_mul(minus, plus));
    dd delta_imag = dd_mul(c_re, (dd){2*q, 0});
    vcdd delta = {vdd_splat(delta_real), vdd_splat(delta_imag)};
    vcdd x = vcdd_mul(delta, vcdd_mul(w, w));

    /* |x| <= r = 2*eta/(1+sqrt(1-eta^2)). Use 15 or 22 terms so the
     * truncation bound r^N/((2*N+1)*(1-r)) leaves margin for cancellation
     * between endpoints. Keep k=0..7 in double-double in both cases. */
    vcdd sum = short_series ? dual_series_tail(x.re.hi, x.im.hi, 15)
                            : dual_series_tail(x.re.hi, x.im.hi, 22);
    for (int k = 7; k >= 0; --k) {
        double reciprocal = 1.0/(2*k+1);
        dd coefficient = {reciprocal, fma(-(2*k+1), reciprocal, 1.0) * reciprocal};
        vcdd product = vcdd_mul(x, sum);
        sum.re = vdd_add(product.re, vdd_splat(coefficient));
        sum.im = product.im;
    }
    vcdd primitive = vcdd_mul(w, sum);
    dd j_re = dd_sub(vdd_lane0(primitive.re), vdd_lane1(primitive.re));
    dd j_im = dd_sub(vdd_lane0(primitive.im), vdd_lane1(primitive.im));
    j_re = (dd){2*j_re.hi, 2*j_re.lo};
    j_im = (dd){2*j_im.hi, 2*j_im.lo};
    dd first = dd_div(j_im, (dd){q, 0});
    dd second = dd_mul_add((dd){p, 0}, first, j_re);

    *out = (coupled_seed){seed.first, seed.second, first, second, seed.bounds};
    return 1;
}

static inline vdd pack(dd x, dd y)
{
    return (vdd){v2_pair(x.hi,y.hi), v2_pair(x.lo,y.lo)};
}

int ssqmoments16_dual_nearby_r64(int64_t n, double a, double b, double p, double q, double *i12, double *i1)
{
    coupled_seed seed;
    if (!seed_dual(n,a,b,p,q,&seed)) return 1;
    double unused[24];
    pair_recurrence(n, a, fabs(b), p, fabs(q), pack(seed.m0,seed.x0), pack(seed.m1,seed.x1),
                    seed.bounds, i1 ? i1 : unused, i12, 0, 0, 0);
    return 0;
}

/* One target per lane. The I1 recurrence uses the first coefficient
 * of each table pair. I3 (p=a, q=b) and I12 use the same second recurrence
 * with constant multipliers and the unrounded I1[k-2] as forcing. */
static inline vdd coefficient(const double *c)
{
    return (vdd){v2_splat(c[0]), v2_splat(c[2])};
}

static inline vdd minus_norm_sq(v2 a, v2 b)
{
    return vdd_neg(vdd_mul_add(vdd_number(a), vdd_number(a), vdd_prod(b,b)));
}

static inline void store_pair(double *out, int n, int k, v2 x)
{
    out[k] = x[0];
    out[n+k] = x[1];
}

static inline void coupled_recurrence_two(int n, const coupled_seed s[2], v2 a, v2 b, v2 p, v2 q,
                                          double *out, double *i1)
{
    const vdd center = vdd_number(a), radius = minus_norm_sq(a,b);
    const vdd alpha = vdd_number(p+p), beta = minus_norm_sq(p,q);
    const vdd bounds[2] = {pack(vdd_lane1(s[0].bounds), vdd_lane1(s[1].bounds)),
                           pack(vdd_lane0(s[0].bounds), vdd_lane0(s[1].bounds))};
    vdd m0 = pack(s[0].m0,s[1].m0), m1 = pack(s[0].m1,s[1].m1);
    vdd x0 = pack(s[0].x0,s[1].x0), x1 = pack(s[0].x1,s[1].x1);
    if (i1) {
        store_pair(i1,n,0,m0.hi);
        store_pair(i1,n,1,m1.hi);
    }
    if (out) {
        store_pair(out,n,0,x0.hi);
        store_pair(out,n,1,x1.hi);
    }
    for (int k = 2; k < n; ++k) {
        const double *c = recurrence_coefficients[k];
        vdd m = recurrence_step(vdd_mul_lazy(center,coefficient(c)),
                                vdd_mul_lazy(radius,coefficient(c+4)),
                                vdd_mul_lazy(bounds[k%2],coefficient(c+8)), m0, m1);
        if (out) {
            vdd x = recurrence_step(alpha, beta, m0, x0, x1);
            store_pair(out,n,k,x.hi+x.lo);
            x0 = x1;
            x1 = x;
        }
        if (i1) store_pair(i1,n,k,m.hi+m.lo);
        m0 = m1;
        m1 = m;
    }
}

static int single_two(int64_t n, const double complex z[2], double *i1, double *i3)
{
    if (n != 16 && n != 24) return 0;
    const v2 a = v2_pair(creal(z[0]), creal(z[1]));
    const v2 b = vabsq_f64(v2_pair(cimag(z[0]), cimag(z[1])));
    if (!single_supported(a[0], b[0]) || !single_supported(a[1], b[1])) return 0;

    coupled_seed seeds[2];
    for (int j = 0; j < 2; ++j) {
        single_seed m = seed_single(a[j], b[j]);
        seeds[j] = (coupled_seed){.m0=m.first, .m1=m.second, .bounds=m.bounds};
        if (i3) {
            i3_seed x = seed_i3(a[j], b[j], m.distance);
            seeds[j].x0 = x.first;
            seeds[j].x1 = x.second;
        }
    }
    /* Remainder rules need only I1. Specialize away the second recurrence. */
    if (!i3) coupled_recurrence_two((int)n,seeds,a,b,a,b,0,i1);
    else if (n == 16) coupled_recurrence_two(16,seeds,a,b,a,b,i3,i1);
    else coupled_recurrence_two(24,seeds,a,b,a,b,i3,i1);
    return 1;
}

static int dual_two(int64_t n, const double complex z[2], const double complex w[2], double *i12)
{
    if (n != 16 && n != 24) return 0;
    coupled_seed seeds[2];
    v2 a,b,p,q;
    for (int i = 0; i < 2; ++i) {
        a[i] = creal(z[i]);
        b[i] = fabs(cimag(z[i]));
        p[i] = creal(w[i]);
        q[i] = fabs(cimag(w[i]));
        if (!seed_dual(n,a[i],b[i],p[i],q[i],seeds+i)) return 0;
    }
    if (n == 16) coupled_recurrence_two(16,seeds,a,b,p,q,i12,0);
    else coupled_recurrence_two(24,seeds,a,b,p,q,i12,0);
    return 1;
}

int ssqmoments16_apply_gl_r64(int64_t n, const double *hi, const double *lo, double *moments);

/* Two interior, nonreal swaps. Leave exterior roots and exceptional seeds
 * to the original single-root rule, which handles endpoint cancellation. */
static int remainder_two(int64_t n, const double complex z[2], const double *t,
                         const double *hi, const double *lo, int depth,
                         double *w1, double complex c[2][3])
{
    const v2 a = v2_pair(creal(z[0]), creal(z[1]));
    const v2 b = v2_pair(cimag(z[0]), cimag(z[1]));
    if (depth < 1 || depth > 3 || fabs(a[0]) > 1 || fabs(a[1]) > 1) return 0;
    if (!single_two(n,z,w1,0)) return 0;
    ssqmoments16_apply_gl_r64(n,hi,lo,w1);

    /* Endpoint terms for K3, K5, K7. Keep the sign of each imaginary part. */
    const v2 one = v2_splat(1), left = -one-a, right = one-a;
    v2 l = one/v2_pair(hypot(left[0],b[0]), hypot(left[1],b[1]));
    v2 r = one/v2_pair(hypot(right[0],b[0]), hypot(right[1],b[1]));
    const v2 l2 = l*l, r2 = r*r;
    v2 re[3], im[3];
    re[0] = l-r;
    im[0] = (right*r-left*l)/b;
    for (int j = 1; j < depth; ++j) {
        l *= l2;
        r *= r2;
        re[j] = (l-r)/(2*j+1);
        im[j] = ((right*r-left*l)+(2*j)*im[j-1]/b)/b/(2*j+1);
    }
    for (int64_t k = 0; k < n; ++k) {
        const v2 d = v2_splat(t[k])-a;
        w1[k] *= hypot(d[0],b[0]);
        w1[n+k] *= hypot(d[1],b[1]);
        const v2 inv = one/vsqrtq_f64(d*d+b*b);
        const v2 inv2 = inv*inv, x = d*inv, y = b*inv;
        v2 weight = v2_pair(w1[k],w1[n+k]);
        for (int j = 0; j < depth; ++j) {
            weight *= inv2;
            re[j] -= x*weight;
            im[j] -= y*weight;
        }
    }
    for (int j = 0; j < depth; ++j) {
        for (int i = 0; i < 2; ++i) {
            if (!isfinite(re[j][i]) || !isfinite(im[j][i])) return 0;
            c[i][j] = CMPLX(re[j][i],im[j][i]);
        }
    }
    return 1;
}

/* The direct weights of 1/|t-z| and, with w3, of 1/|t-z|^3. */
static int weights_two(int64_t n, const double complex z[2], const double *t,
                       const double *hi, const double *lo, double *w1, double *w3)
{
    if (!single_two(n,z,w1,w3)) return 0;
    ssqmoments16_apply_gl_r64(n,hi,lo,w1);
    if (w3) ssqmoments16_apply_gl_r64(n,hi,lo,w3);
    for (int j = 0; j < 2; ++j)
        for (int64_t k = 0; k < n; ++k) {
            const double dist = hypot(t[k]-creal(z[j]),cimag(z[j]));
            w1[n*j+k] *= dist;
            if (w3) w3[n*j+k] *= dist*dist*dist;
        }
    return 1;
}

/* Two targets at a time. A last one alone, and both of a pair that a kernel
 * above leaves, go to the caller. */
int ssqmoments16_single_weights_r64(int64_t n, int64_t count, const double complex *z, const double *t,
                                    const double *hi, const double *lo, int max_power,
                                    double *w1, double *w3, int *done, double complex *c)
{
    int64_t left = count;
    for (int64_t j = 0; j < count; ++j) done[j] = 0;
    if (!c && max_power != 1 && max_power != 3) return 1;
    for (int64_t j = 0; j+1 < count; j += 2) {
        if (!(c ? remainder_two(n,z+j,t,hi,lo,(max_power-1)/2,w1+n*j,(double complex (*)[3])(c+3*j))
                : weights_two(n,z+j,t,hi,lo,w1+n*j,max_power == 3 ? w3+n*j : 0))) continue;
        done[j] = done[j+1] = 1;
        left -= 2;
    }
    return left != 0;
}

int ssqmoments16_dual_weights_r64(int64_t n, int64_t count, const double complex *z, const double complex *w,
                                  const double *hi, const double *lo, double *weights, int *done)
{
    int64_t left = count;
    for (int64_t j = 0; j < count; ++j) done[j] = 0;
    for (int64_t j = 0; j+1 < count; j += 2) {
        if (!dual_two(n,z+j,w+j,weights+n*j)) continue;
        ssqmoments16_apply_gl_r64(n,hi,lo,weights+n*j);
        done[j] = done[j+1] = 1;
        left -= 2;
    }
    return left != 0;
}
