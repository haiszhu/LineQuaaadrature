#pragma GCC push_options
#pragma GCC target("avx2,fma")
#include "dd_avx2.h"

/* I1,I3,I5,I7 advance in lockstep. Each higher power takes its forcing
 * term from the preceding lane two degrees back. Use the same error-free
 * product and sum ordering as the paired I1/I3 and I1/I12 recurrence. */
typedef __m256d vec;
typedef struct { vec hi,lo; } wide;

static inline wide product_sum(wide a,wide b,wide c)
{
    vec p=a.hi*b.hi,hi=p+c.hi,part=hi-p;
    vec sum_error=(p-(hi-part))+(c.hi-part);
    vec prod_error=_mm256_fmsub_pd(a.hi,b.hi,p);
    vec cross=_mm256_fmadd_pd(a.hi,b.lo,a.lo*b.hi);
    return (wide){hi,(sum_error+prod_error)+(cross+c.lo)};
}

static inline wide expand(vdd pair)
{
    return (wide){_mm256_set_m128d(broadcast_lane(pair.hi,1),pair.hi),
                  _mm256_set_m128d(broadcast_lane(pair.lo,1),pair.lo)};
}

static inline wide start_row(vdd lower,dd f,dd s)
{
    return (wide){_mm256_set_m128d(v2_pair(f.hi,s.hi),lower.hi),
                  _mm256_set_m128d(v2_pair(f.lo,s.lo),lower.lo)};
}

static inline vec shift_power(vec row,double endpoint)
{
    return _mm256_blend_pd(_mm256_permute4x64_pd(row,_MM_SHUFFLE(2,1,0,0)),
                           _mm256_set1_pd(endpoint),1);
}

static void higher_moments(int n,double a,double b,wide prev,wide cur,vdd bounds,
                           double *i1,double *i3,double *i5,double *i7)
{
    vdd x=vdd_number(v2_splat(a));
    vdd minus_r2=vdd_neg(vdd_mul_add(x,x,vdd_prod(v2_splat(b),v2_splat(b))));
    double *out[4]={i1,i3,i5,i7};
    int powers=i7?4:3;
    for(int l=0;l<powers;l++){
        out[l][0]=prev.hi[l];
        out[l][1]=cur.hi[l];
    }
    for(int k=2;k<n;k++){
        const double *c=recurrence_coefficients[k];
        wide alpha=expand(vdd_mul_lazy(x,(vdd){_mm_loadu_pd(c),_mm_loadu_pd(c+2)}));
        wide beta=expand(vdd_mul_lazy(minus_r2,(vdd){_mm_loadu_pd(c+4),_mm_loadu_pd(c+6)}));
        vdd f=vdd_mul_lazy(bounds,(vdd){v2_splat(c[8]),v2_splat(c[10])});
        wide forcing={shift_power(prev.hi,f.hi[(k+1)%2]),shift_power(prev.lo,f.lo[(k+1)%2])};
        wide rest=product_sum(beta,prev,forcing);
        wide next=product_sum(alpha,cur,rest);
        vec result=next.hi+next.lo;
        for(int l=0;l<powers;l++)out[l][k]=result[l];
        prev=cur;
        cur=next;
    }
}

/* Nearby-root I1/I3/I5/I7 and I12 seeds and recurrences in double-double.
 * Domains and formulas match the binary128 Fortran routines; each entry
 * returns 0 when the caller must use that fallback. */

int ssqmoments16_single_nearby(int64_t n, double a, double b, double *i1, double *i3, double *i5, int max_power, double *i7)
{
    if (max_power>7 || (max_power==7 && !i7)) return 0;
    b = fabs(b);
    /* Near the symmetry axis, tiny odd moments need the binary128 seeds. */
    if (!(n>=2 && n<=24 && fabs(a)>=1e-8 && fabs(a)<=1.1 && b>=0.001 && b<=0.5)) return 0;
    single_seed seed = seed_single(a, b);
    double unused[24];
    vdd previous, current;
    if (max_power == 1) {
        /* Lane 1 is idle; lane 0 is the same arithmetic as the dual path. */
        previous = (vdd){v2_pair(seed.first.hi, 0), v2_pair(seed.first.lo, 0)};
        current = (vdd){v2_pair(seed.second.hi, 0), v2_pair(seed.second.lo, 0)};
        pair_recurrence(n, a, b, a, b, previous, current, seed.bounds, i1, unused);
        return 1;
    }
    /* I3(0) = (1+a)/(b^2 u1) + (1-a)/(b^2 u2), I3(1) = 1/u1 - 1/u2 + a I3(0).
     * Beyond an end the two parts of I3(0) cancel. Their sum is exactly
     * 4a / (u1 u2 ((1+a) u2 - (1-a) u1)), whose denominator adds terms of
     * one sign, as in the binary128 routine. */
    vdd offset = vdd_two_sum(v2_splat(1), v2_pair(a, -a));
    vdd inverse = vdd_div(vdd_number(v2_splat(1)), seed.distance);
    vdd width_sq = vdd_prod(v2_splat(b), v2_splat(b)), parts = vdd_number(v2_splat(0));
    dd i3_first;
    if (fabs(a) > 1) {
        vdd swapped = {swap_lanes(seed.distance.hi),
                       swap_lanes(seed.distance.lo)};
        vdd cross = vdd_mul(offset, swapped);
        dd product = dd_mul(vdd_lane0(seed.distance), vdd_lane1(seed.distance));
        i3_first = dd_div((dd){4*a, 0}, dd_mul(product, dd_sub(vdd_lane0(cross), vdd_lane1(cross))));
    } else {
        parts = vdd_div(offset, vdd_mul(width_sq, seed.distance));
        i3_first = dd_add(vdd_lane1(parts), vdd_lane0(parts));
    }
    dd i3_second = dd_mul_add((dd){a, 0}, i3_first, dd_sub(vdd_lane0(inverse), vdd_lane1(inverse)));
    previous = (vdd){v2_pair(seed.first.hi, i3_first.hi), v2_pair(seed.first.lo, i3_first.lo)};
    current = (vdd){v2_pair(seed.second.hi, i3_second.hi), v2_pair(seed.second.lo, i3_second.lo)};
    if (max_power < 5) {
        pair_recurrence(n, a, b, a, b, previous, current, seed.bounds, i1, i3);
        return 1;
    }
    /* I5(0) = sum over the ends of the I3(0) part times (1/u^2 + 2/b^2)/3,
     * I5(1) = (1/u1^3 - 1/u2^3)/3 + a I5(0). Beyond an end the parts cancel
     * as for I3. From a point s beyond a, with u its distance to the root,
     * the tail integral of 1/|t-z|^5 is (2u+s) / (3 u^3 (u+s)^2), all terms
     * of one sign; I5(0) is the tail from the near end less the tail from
     * the far end, as in the binary128 routine. */
    const dd three = {3, 0};
    vdd inverse_sq = vdd_mul(inverse, inverse);
    vdd cube = vdd_mul(inverse_sq, inverse);
    dd fifth[2];
    if (fabs(a) > 1) {
        v2 sign = a > 0 ? v2_pair(1, -1) : v2_pair(-1, 1);
        vdd s = {_mm_mul_pd(offset.hi, sign), _mm_mul_pd(offset.lo, sign)};
        vdd sum = vdd_add(seed.distance, s);
        vdd tail = vdd_div(vdd_mul(vdd_add(sum, seed.distance), cube), vdd_mul(sum, sum));
        dd near = a > 0 ? vdd_lane1(tail) : vdd_lane0(tail), far = a > 0 ? vdd_lane0(tail) : vdd_lane1(tail);
        fifth[0] = dd_div(dd_sub(near, far), three);
    } else {
        vdd terms = vdd_mul(parts, vdd_add(inverse_sq, vdd_div(vdd_number(v2_splat(2)), width_sq)));
        fifth[0] = dd_div(dd_add(vdd_lane1(terms), vdd_lane0(terms)), three);
    }
    fifth[1] = dd_mul_add((dd){a, 0}, fifth[0], dd_div(dd_sub(vdd_lane0(cube), vdd_lane1(cube)), three));
    dd seventh[2]={{0,0},{0,0}};
    if(max_power==7){
        vdd inv5=vdd_mul(cube,inverse_sq);
        if(fabs(a)>1){
            /* Use the noncancelling exterior tails from single_root_moments_r128.
             * With u=distance, s=axial offset, h=u/(u+s), each tail is
             * (3+3h+2h^2)/(15 u^5 (u+s)). */
            v2 sign=a>0?v2_pair(1,-1):v2_pair(-1,1);
            vdd s={offset.hi*sign,offset.lo*sign};
            vdd sum=vdd_add(seed.distance,s),h=vdd_div(seed.distance,sum);
            vdd num=vdd_add(vdd_splat(three),vdd_mul(h,vdd_add(vdd_splat(three),vdd_add(h,h))));
            vdd tail=vdd_div(vdd_mul(num,inv5),sum);
            dd near=a>0?vdd_lane1(tail):vdd_lane0(tail), far=a>0?vdd_lane0(tail):vdd_lane1(tail);
            seventh[0]=dd_div(dd_sub(near,far),(dd){15,0});
        }else{
            vdd terms=vdd_mul(parts,vdd_mul(inverse_sq,inverse_sq));
            dd extra=dd_div(dd_mul((dd){4,0},fifth[0]),vdd_lane0(width_sq));
            seventh[0]=dd_div(dd_add(dd_add(vdd_lane0(terms),vdd_lane1(terms)),extra),(dd){5,0});
        }
        dd boundary=dd_div(dd_sub(vdd_lane0(inv5),vdd_lane1(inv5)),(dd){5,0});
        seventh[1]=dd_mul_add((dd){a,0},seventh[0],boundary);
    }
    higher_moments(n,a,b,start_row(previous,fifth[0],seventh[0]),start_row(current,fifth[1],seventh[1]),
                   seed.bounds,i1,i3,i5,max_power==7?i7:NULL);
    return 1;
}

/* I12 for nearby roots z=a+ib and w=p+iq. With c = w-a and delta = c^2+b^2,
 * J = 2 [v S(delta v^2)] from the right to the left endpoint, where
 * v = 1/(b + c u), u = s/(sqrt(s^2+b^2)+b), S(x) = sum x^k/(2k+1).
 * When i1 is not NULL it also receives the I1 moments, bit for bit those of
 * ssqmoments16_single_nearby with max_power=1. */
int ssqmoments16_dual_nearby_i1(int64_t n, double a, double b, double p, double q, double *i12, double *i1)
{
    b = fabs(b); q = fabs(q);
    /* A narrow subset of the existing series domain. Leave margin at dispatch
     * boundaries so rounding cannot select an unstable forward recurrence.
     * Near the symmetry axis, retain binary128 for tiny odd moments. Up to
     * 0.1 past either end the binary128 fallback seeds the same recurrence;
     * these seeds agree with it to 1 ulp. */
    if (!(n>=2 && n<=24 && fabs(a)>=1e-8 && fabs(a)<=1.1 && b>=0.002 && b<=0.25 && q>=0.001)) return 0;
    double dx = p-a, dy = q-b;
    double delta_re = dx*dx-dy*(q+b), delta_im = 2*dx*q;
    if (!(delta_re*delta_re+delta_im*delta_im < 0.00009*b*b*b*b)) return 0;
    if (dx*dx+dy*dy < 1e-26) return 0;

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

    /* |x| < 0.0095 at both endpoints. Terms k >= 8 lie below 7e-17 * |x|^8 / 17
     * of the sum, so their binary64 Horner tail adds < 1e-33 error. */
    v2 xr = x.re.hi, xi = x.im.hi;
    v2 tr = v2_splat(1.0/29), ti = v2_splat(0);
    for (int k = 13; k >= 8; --k) {
        v2 nr = fused_sub(_mm_mul_pd(xr, tr), xi, ti);
        v2 ni = fused_add(_mm_mul_pd(xr, ti), xi, tr);
        tr = _mm_add_pd(nr, v2_splat(1.0/(2*k+1)));
        ti = ni;
    }
    vcdd sum = {vdd_number(tr), vdd_number(ti)};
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

    vdd previous = {v2_pair(seed.first.hi, first.hi), v2_pair(seed.first.lo, first.lo)};
    vdd current = {v2_pair(seed.second.hi, second.hi), v2_pair(seed.second.lo, second.lo)};
    double unused[24];
    pair_recurrence(n, a, b, p, q, previous, current, seed.bounds, i1 ? i1 : unused, i12);
    return 1;
}

int ssqmoments16_dual_nearby(int64_t n, double a, double b, double p, double q, double *i12)
{
    return ssqmoments16_dual_nearby_i1(n, a, b, p, q, i12, 0);
}

#pragma GCC pop_options
