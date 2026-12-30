#pragma GCC push_options
#pragma GCC target("avx2,fma")
#include "dd_avx2.h"
#include <complex.h>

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
 * returns nonzero when the caller must use that fallback. */

int ssqmoments16_single_nearby_r64(int64_t n, double a, double b, double *i1, double *i3, double *i5, int max_power, double *i7)
{
    if (max_power>7 || (max_power==7 && !i7)) return 1;
    b = fabs(b);
    /* Near the symmetry axis, tiny odd moments need the binary128 seeds. */
    if (!(n>=2 && n<=24 && fabs(a)>=1e-8 && fabs(a)<=1.1 && b>=0.001 && b<=0.5)) return 1;
    single_seed seed = seed_single(a, b);
    double unused[24];
    vdd previous, current;
    if (max_power == 1) {
        /* Lane 1 is idle; lane 0 is the same arithmetic as the dual path. */
        previous = (vdd){v2_pair(seed.first.hi, 0), v2_pair(seed.first.lo, 0)};
        current = (vdd){v2_pair(seed.second.hi, 0), v2_pair(seed.second.lo, 0)};
        pair_recurrence(n, a, b, a, b, previous, current, seed.bounds, i1, unused);
        return 0;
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
        return 0;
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
    return 0;
}

/* One lane per target. The two endpoints use the same coefficient series. */
typedef struct { wide re, im; } complex_wide;

static inline wide renorm(vec hi, vec lo)
{
    vec sum = hi+lo;
    return (wide){sum,lo-(sum-hi)};
}

static inline wide dot2(wide a, wide b, wide c, wide d)
{
    vec p = a.hi*b.hi, q = c.hi*d.hi, s = p+q, back = s-p;
    vec err = (p-(s-back))+(q-back);
    vec ep = _mm256_fmsub_pd(a.hi,b.hi,p), eq = _mm256_fmsub_pd(c.hi,d.hi,q);
    vec cross = _mm256_fmadd_pd(a.hi,b.lo,a.lo*b.hi)+_mm256_fmadd_pd(c.hi,d.lo,c.lo*d.hi);
    return renorm(s,err+((ep+eq)+cross));
}

static inline complex_wide mul_complex(complex_wide x, complex_wide y)
{
    wide neg = {-x.im.hi,-x.im.lo};
    return (complex_wide){dot2(x.re,y.re,neg,y.im),dot2(x.re,y.im,x.im,y.re)};
}

static inline complex_wide primitive(complex_wide w, complex_wide x, int long_mask)
{
    vec xr = x.re.hi, xi = x.im.hi, tr = {0}, ti = {0};
    /* Extend k=15..21 only for the lanes with eta > 0.04. */
    if (long_mask) {
        __m256i bits = _mm256_and_si256(_mm256_set1_epi64x(long_mask),_mm256_setr_epi64x(1,2,4,8));
        __m256i mask = _mm256_cmpgt_epi64(bits,_mm256_setzero_si256());
        tr = _mm256_set1_pd(1./43);
        #pragma GCC unroll 6
        for (int k = 20; k >= 15; --k) {
            vec nr = _mm256_fnmadd_pd(xi,ti,xr*tr);
            ti = _mm256_fmadd_pd(xi,tr,xr*ti);
            tr = nr + 1.0/(2*k+1);
        }
        tr = _mm256_and_pd(tr,_mm256_castsi256_pd(mask));
        ti = _mm256_and_pd(ti,_mm256_castsi256_pd(mask));
    }
    #pragma GCC unroll 7
    for (int k = 14; k >= 8; --k) {
        vec nr = _mm256_fnmadd_pd(xi,ti,xr*tr);
        ti = _mm256_fmadd_pd(xi,tr,xr*ti);
        tr = nr + 1.0/(2*k+1);
    }
    complex_wide sum = {{tr,{0}},{ti,{0}}};
    for (int k = 7; k >= 0; --k) {
        const double inv = 1.0/(2*k+1);
        const vec c = _mm256_set1_pd(inv);
        sum = mul_complex(x,sum);
        vec h = sum.re.hi+c, back = h-sum.re.hi;
        vec err = (sum.re.hi-(h-back))+(c-back);
        sum.re = renorm(h,err+(sum.re.lo+fma(-(2*k+1),inv,1.0)*inv));
    }
    return mul_complex(w,sum);
}

/* I12 for nearby roots z=a+ib and w=p+iq. With c = w-a and delta = c^2+b^2,
 * J = 2 [v S(delta v^2)] from the right to the left endpoint, where
 * v = 1/(b + c u), u = s/(sqrt(s^2+b^2)+b), S(x) = sum x^k/(2k+1). */
typedef struct { dd m0, m1, x0, x1; vdd bounds; } dual_seed;

static int prepare_dual(int64_t n, double a, double b, double p, double q,
                        dual_seed *out, vcdd *wx, vcdd *arg)
{
    b = fabs(b); q = fabs(q);
    /* At 8 nodes the recurrence is short, and the weights need the moments only to an absolute error. */
    if (n == 8 ? !(fabs(a)<=1.5 && b>=0.002 && b<=0.7 && q>=0.001)
               : !(n>=2 && n<=24 && fabs(a)>=1e-8 && fabs(a)<=1.1 && b>=0.002 && b<=0.25 && q>=0.001)) return 0;
    double dx = p-a, dy = q-b;
    double delta_re = dx*dx-dy*(q+b), delta_im = 2*dx*q;
    /* eta = |(w-a)^2 + b^2| / b^2. Keep the low eight terms in double-double. */
    const double delta2 = delta_re*delta_re + delta_im*delta_im, b4 = (b*b)*(b*b);
    if (!(delta2 <= (0.15*0.15)*b4)) return 0;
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

    *out = (dual_seed){seed.first,seed.second,{0,0},{0,0},seed.bounds};
    *wx = w;
    *arg = x;
    return delta2 <= (0.04*0.04)*b4 ? 15 : 22;
}

/* Transpose endpoint pairs once. Rejected lanes stay zero. */
static int seed_dual(int64_t n, int count, const double complex *z, const double complex *roots, dual_seed *s)
{
    complex_wide w[2] = {0}, x[2] = {0};
    int mask = 0, long_mask = 0;
    for (int j = 0; j < count; ++j) {
        vcdd v, u;
        int terms = prepare_dual(n,creal(z[j]),cimag(z[j]),creal(roots[j]),cimag(roots[j]),s+j,&v,&u);
        if (!terms) continue;
        mask |= 1<<j;
        if (terms == 22) long_mask |= 1<<j;
        for (int i = 0; i < 2; ++i) {
            w[i].re.hi[j] = v.re.hi[i]; w[i].re.lo[j] = v.re.lo[i];
            w[i].im.hi[j] = v.im.hi[i]; w[i].im.lo[j] = v.im.lo[i];
            x[i].re.hi[j] = u.re.hi[i]; x[i].re.lo[j] = u.re.lo[i];
            x[i].im.hi[j] = u.im.hi[i]; x[i].im.lo[j] = u.im.lo[i];
        }
    }
    if (!mask) return 0;
    complex_wide left = primitive(w[0],x[0],long_mask), right = primitive(w[1],x[1],long_mask);
    for (int j = 0; j < count; ++j) {
        if (!(mask & (1<<j))) continue;
        dd re = dd_sub((dd){left.re.hi[j],left.re.lo[j]},(dd){right.re.hi[j],right.re.lo[j]});
        dd im = dd_sub((dd){left.im.hi[j],left.im.lo[j]},(dd){right.im.hi[j],right.im.lo[j]});
        s[j].x0 = dd_div((dd){2*im.hi,2*im.lo},(dd){fabs(cimag(roots[j])),0});
        s[j].x1 = dd_mul_add((dd){creal(roots[j]),0},s[j].x0,(dd){2*re.hi,2*re.lo});
    }
    return mask;
}

int ssqmoments16_dual_nearby_r64(int64_t n, double a, double b, double p, double q, double *i12, double *i1)
{
    dual_seed seed;
    double complex z = CMPLX(a,b), w = CMPLX(p,q);
    if (!seed_dual(n,1,&z,&w,&seed)) return 1;
    b = fabs(b); q = fabs(q);
    vdd previous = {v2_pair(seed.m0.hi, seed.x0.hi), v2_pair(seed.m0.lo, seed.x0.lo)};
    vdd current = {v2_pair(seed.m1.hi, seed.x1.hi), v2_pair(seed.m1.lo, seed.x1.lo)};
    double unused[24];
    pair_recurrence(n, a, b, p, q, previous, current, seed.bounds, i1 ? i1 : unused, i12);
    return 0;
}

/* Each SIMD lane advances one I1 and one I12. Keep I1[k-2] unrounded. */
static inline wide scale(wide x, const double *c)
{
    vec h = _mm256_set1_pd(c[0]), l = _mm256_set1_pd(c[2]), p = x.hi*h;
    return (wide){p, _mm256_fmsub_pd(x.hi,h,p) + _mm256_fmadd_pd(x.hi,l,x.lo*h)};
}

/* Match the low-part summation order of recurrence_step in dd_avx2.h. */
static inline wide step(wide alpha, wide beta, wide forcing, wide prev, wide cur)
{
    wide rest = product_sum(beta,prev,forcing);
    vec p = alpha.hi*cur.hi, hi = p+rest.hi, back = hi-p;
    vec sum_error = (p-(hi-back))+(rest.hi-back);
    vec prod_error = _mm256_fmsub_pd(alpha.hi,cur.hi,p);
    vec cross = _mm256_fmadd_pd(alpha.hi,cur.lo,alpha.lo*cur.hi);
    return (wide){hi,sum_error+((prod_error+cross)+rest.lo)};
}

extern int ssqmoments16_gl_four_avx2(int n, const double *hi, const double *lo,
                                     const vec *moments, double *out);

/* One single root per AVX2 lane. Depth zero requests direct I1/I3 weights.
 * Otherwise form I1 and the signed K3/K5/K7 corrections. The returned bits
 * select completed columns. The caller handles the remaining roots singly. */
static int single_four(int64_t n, const double complex z[4], const double *t,
                       const double *hi, const double *lo, int depth,
                       double *w1, double *w3, double complex correction[4][3])
{
    if ((n != 16 && n != 24) || depth < 0 || depth > 3) return 0;
    int mask = 0;
    /* Inactive lanes use a harmless nonzero width in the correction. */
    vec b = _mm256_set1_pd(1);
    wide center = {0}, radius = {0}, bounds[2] = {0};
    wide m0 = {0}, m1 = {0}, x0 = {0}, x1 = {0};
    for (int j = 0; j < 4; ++j) {
        double a = creal(z[j]), width = fabs(cimag(z[j]));
        if (!(fabs(a) >= 1e-8 && fabs(a) <= 1 && width >= 0.001 && width <= 0.5)) continue;
        mask |= 1<<j;
        b[j] = cimag(z[j]);
        single_seed s = seed_single(a,width);
        vdd h = vdd_number(v2_splat(a)), sq = vdd_prod(v2_splat(width),v2_splat(width));
        dd norm = vdd_lane0(vdd_neg(vdd_mul_add(h,h,sq)));
        center.hi[j] = a;
        radius.hi[j] = norm.hi;
        radius.lo[j] = norm.lo;
        for (int k = 0; k < 2; ++k) {
            bounds[k].hi[j] = s.bounds.hi[1-k];
            bounds[k].lo[j] = s.bounds.lo[1-k];
        }
        m0.hi[j] = s.first.hi;  m0.lo[j] = s.first.lo;
        m1.hi[j] = s.second.hi; m1.lo[j] = s.second.lo;
        if (!depth) {
            vdd offset = vdd_two_sum(v2_splat(1),v2_pair(a,-a));
            vdd parts = vdd_div(offset,vdd_mul(sq,s.distance));
            vdd inv = vdd_div(vdd_number(v2_splat(1)),s.distance);
            dd f = dd_add(vdd_lane1(parts),vdd_lane0(parts));
            dd g = dd_mul_add((dd){a,0},f,dd_sub(vdd_lane0(inv),vdd_lane1(inv)));
            x0.hi[j] = f.hi; x0.lo[j] = f.lo;
            x1.hi[j] = g.hi; x1.lo[j] = g.lo;
        }
    }
    if (!mask) return 0;

    vec i1[24], i3[24];
    i1[0] = m0.hi; i1[1] = m1.hi;
    i3[0] = x0.hi; i3[1] = x1.hi;
    for (int k = 2; k < n; ++k) {
        const double *c = recurrence_coefficients[k];
        wide m = step(scale(center,c),scale(radius,c+4),scale(bounds[k%2],c+8),m0,m1);
        if (!depth) {
            /* I3 needs the unrounded I1 from two degrees back. */
            wide x = step((wide){2*center.hi,center.lo},radius,m0,x0,x1);
            i3[k] = x.hi+x.lo;
            x0 = x1; x1 = x;
        }
        i1[k] = m.hi+m.lo;
        m0 = m1; m1 = m;
    }
    if (!ssqmoments16_gl_four_avx2(n,hi,lo,i1,w1)) return 0;
    if (!depth && !ssqmoments16_gl_four_avx2(n,hi,lo,i3,w3)) return 0;

    /* Finish each contiguous column before accumulating the four remainders. */
    for (int j = 0; j < 4; ++j) {
        if (!(mask & (1<<j))) continue;
        double *p1 = w1+n*j, *p3 = w3+n*j;
        for (int k = 0; k < n; k += 4) {
            vec d = _mm256_loadu_pd(t+k)-_mm256_set1_pd(center.hi[j]);
            vec square = d*d+_mm256_set1_pd(b[j]*b[j]), dist = _mm256_sqrt_pd(square);
            _mm256_storeu_pd(p1+k,_mm256_loadu_pd(p1+k)*dist);
            if (!depth) _mm256_storeu_pd(p3+k,_mm256_loadu_pd(p3+k)*(square*dist));
        }
    }
    if (!depth) return mask;

    /* Interior endpoint terms. Keep the sign of each imaginary part. */
    const vec one = _mm256_set1_pd(1), left = -one-center.hi, right = one-center.hi;
    vec re[3], im[3];
    vec l = one/_mm256_sqrt_pd(left*left+b*b), r = one/_mm256_sqrt_pd(right*right+b*b);
    const vec l2 = l*l, r2 = r*r;
    re[0] = l-r;
    im[0] = (right*r-left*l)/b;
    for (int k = 1; k < depth; ++k) {
        l *= l2; r *= r2;
        re[k] = (l-r)/(2*k+1);
        im[k] = ((right*r-left*l)+(2*k)*im[k-1]/b)/b/(2*k+1);
    }
    for (int k = 0; k < n; ++k) {
        vec d = _mm256_set1_pd(t[k])-center.hi;
        vec weight = _mm256_setr_pd(w1[k],w1[n+k],w1[2*n+k],w1[3*n+k]);
        vec inv = one/_mm256_sqrt_pd(d*d+b*b);
        vec inv2 = inv*inv, x = d*inv, y = b*inv;
        #pragma GCC unroll 3
        for (int h = 0; h < depth; ++h) {
            weight *= inv2;
            re[h] -= x*weight;
            im[h] -= y*weight;
        }
    }
    for (int k = 0; k < depth; ++k)
        for (int j = 0; j < 4; ++j) {
            if (!isfinite(re[k][j]) || !isfinite(im[k][j])) mask &= ~(1<<j);
            correction[j][k] = CMPLX(re[k][j],im[k][j]);
        }
    return mask;
}

/* Return the bit mask of completed weight columns. The caller handles
 * unsupported roots individually, preserving the original precision rules. */
static int dual_four(int64_t n, const double complex *z, const double complex *w,
                     const double *hi, const double *lo, double *out)
{
    if (n != 16 && n != 24) return 0;
    dual_seed seeds[4];
    int mask = seed_dual(n,4,z,w,seeds);
    if (!mask) return 0;
    wide center = {0}, radius = {0}, alpha = {0}, beta = {0}, bounds[2] = {0};
    wide m0 = {0}, m1 = {0}, x0 = {0}, x1 = {0};
    for (int j = 0; j < 4; ++j) {
        if (!(mask & (1<<j))) continue;
        const double a = creal(z[j]), b = fabs(cimag(z[j])), p = creal(w[j]), q = fabs(cimag(w[j]));
        dual_seed s = seeds[j];
        v2 h = v2_pair(a,p), v = v2_pair(b,q);
        vdd norm = vdd_neg(vdd_mul_add(vdd_number(h),vdd_number(h),vdd_prod(v,v)));
        center.hi[j] = a; alpha.hi[j] = 2*p;
        radius.hi[j] = norm.hi[0]; radius.lo[j] = norm.lo[0];
        beta.hi[j] = norm.hi[1]; beta.lo[j] = norm.lo[1];
        for (int i = 0; i < 2; ++i) {
            bounds[i].hi[j] = s.bounds.hi[1-i];
            bounds[i].lo[j] = s.bounds.lo[1-i];
        }
        m0.hi[j] = s.m0.hi; m0.lo[j] = s.m0.lo;
        m1.hi[j] = s.m1.hi; m1.lo[j] = s.m1.lo;
        x0.hi[j] = s.x0.hi; x0.lo[j] = s.x0.lo;
        x1.hi[j] = s.x1.hi; x1.lo[j] = s.x1.lo;
    }
    vec moments[24];
    moments[0] = x0.hi;
    moments[1] = x1.hi;
    for (int k = 2; k < n; ++k) {
        const double *c = recurrence_coefficients[k];
        wide x = step(alpha,beta,m0,x0,x1);
        wide m = step(scale(center,c),scale(radius,c+4),scale(bounds[k%2],c+8),m0,m1);
        moments[k] = x.hi+x.lo;
        m0 = m1; m1 = m;
        x0 = x1; x1 = x;
    }
    return ssqmoments16_gl_four_avx2(n,hi,lo,moments,out) ? mask : 0;
}

#pragma GCC pop_options

static int flags(int mask, int64_t count, int *done)
{
    int64_t left = count;
    for (int64_t j = 0; j < count; ++j) {
        done[j] = (mask>>j)&1;
        left -= done[j];
    }
    return left != 0;
}

/* Four lanes. A short group repeats its last root in the lanes left over. */
int ssqmoments16_single_weights_r64(int64_t n, int64_t count, const double complex *z, const double *t,
                                    const double *hi, const double *lo, int max_power,
                                    double *w1, double *w3, int *done, double complex *c)
{
    double complex roots[4];
    if (count < 1 || (!c && max_power != 3)) return flags(0,count,done);
    for (int64_t j = 0; j < 4; ++j) roots[j] = z[j < count ? j : count-1];
    return flags(single_four(n,roots,t,hi,lo,c ? (max_power-1)/2 : 0,w1,w3,(double complex (*)[3])c),count,done);
}

/* Full groups only. The caller takes the last one to three targets singly. */
int ssqmoments16_dual_weights_r64(int64_t n, int64_t count, const double complex *z, const double complex *w,
                                  const double *hi, const double *lo, double *weights, int *done)
{
    return flags(count == 4 ? dual_four(n,z,w,hi,lo,weights) : 0,count,done);
}
