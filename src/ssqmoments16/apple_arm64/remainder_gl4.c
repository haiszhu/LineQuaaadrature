/* Singularity swap weights and first dual moments of order-4 edges in FP64, two
 * roots per vector. The recurrences of the 16- and 24-node rules carry
 * double-double arithmetic because they lose digits over many steps. A GL4 or
 * GL5 rule takes three or four steps, and plain FP64 keeps about 1e-13. */
#include "dd_neon.h"
#include <complex.h>
#include <math.h>
#include <stdint.h>

/* log by the atanh series after exponent reduction, truncated below 3e-13. */
static inline v2 log_pair(v2 x)
{
    const uint64x2_t bits = vreinterpretq_u64_f64(x);
    int64x2_t e = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(bits, 52)), vdupq_n_s64(1023));
    v2 m = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(bits, vdupq_n_u64(0x000FFFFFFFFFFFFFull)),
                                           vdupq_n_u64(0x3FF0000000000000ull)));
    const uint64x2_t big = vcgtq_f64(m, v2_splat(1.4142135623730951));
    m = vbslq_f64(big, vmulq_n_f64(m, 0.5), m);
    e = vsubq_s64(e, vreinterpretq_s64_u64(big));
    const v2 one = v2_splat(1);
    const v2 s = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one)), s2 = vmulq_f64(s, s);
    v2 p = v2_splat(1.0/13);
    p = vfmaq_f64(v2_splat(1.0/11), p, s2);
    p = vfmaq_f64(v2_splat(1.0/9), p, s2);
    p = vfmaq_f64(v2_splat(1.0/7), p, s2);
    p = vfmaq_f64(v2_splat(1.0/5), p, s2);
    p = vfmaq_f64(v2_splat(1.0/3), p, s2);
    const v2 twice = vaddq_f64(s, s);
    const v2 f = vcvtq_f64_s64(e);
    const v2 tail = vfmaq_f64(vmulq_n_f64(f, 1.90821492927058770002e-10), vmulq_f64(twice, s2), p);
    return vfmaq_n_f64(vaddq_f64(twice, tail), f, 6.93147180369123816490e-01);
}

/* Real and imaginary parts of z[j], z[j+1]; the last of an odd count repeats. */
static inline v2 load_real(const double *zp, int64_t j, int64_t m)
{
    return j+1 < m ? vld2q_f64(zp + 2*j).val[0] : v2_splat(zp[2*j]);
}

static inline v2 load_imag(const double *zp, int64_t j, int64_t m)
{
    return j+1 < m ? vld2q_f64(zp + 2*j).val[1] : v2_splat(zp[2*j+1]);
}

/* All ones in the lanes holding an infinity or a NaN. */
static inline uint64x2_t not_finite(v2 x)
{
    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(vsubq_f64(x, x), v2_splat(0)))));
}

/* A symmetric rule's transform for remainder_symmetric. Symmetric nodes
 * pair node k with node N-1-k through the parity of the moment: lam(-+t) =
 * e -+ o, with e from m0, m2 (and m4) and o from m1, m3; the GL5 middle
 * node takes e alone. The factors 1/2, 1/6 and 1/24 of m2, m3 and m4 are
 * folded into the transform. */
typedef struct {
    double e0a, e2a, o1a, o3a, e0b, e2b, o1b, o3b, e4a, e4b, e0m, e2m, e4m, ta, tb;
} symmetric_rule;

/* The nodes must be symmetric, t = -t2, -t1, t1, t2 (GL5 with 0 between),
 * and so must the transform: otherwise it returns -1 for the general path. */
static int symmetric_prepare(const double *t, const double *hi, const double *lo, const int N, symmetric_rule *r)
{
    double T[25];
    for (int i = 0; i < N*N; ++i) T[i] = hi[i] + lo[i];
    if (t[0] != -t[N-1] || t[1] != -t[N-2] || (N == 5 && t[2] != 0)) return -1;
    for (int k = 0; k < N; ++k)
        for (int i = 0; i < N/2; ++i)
            if (T[N-1-i+N*k] != (k % 2 ? -T[i+N*k] : T[i+N*k])) return -1;
    /* The middle node's odd moments vanish up to rounding of the transform. */
    if (N == 5)
        for (int k = 1; k < N; k += 2)
            if (fabs(T[2+N*k]) > 1e-14*fabs(T[2])) return -1;
    r->e0a = T[N-1]; r->e2a = T[N-1+2*N]*0.5; r->o1a = T[N-1+N]; r->o3a = T[N-1+3*N]/6;
    r->e0b = T[N-2]; r->e2b = T[N-2+2*N]*0.5; r->o1b = T[N-2+N]; r->o3b = T[N-2+3*N]/6;
    r->e4a = N == 5 ? T[N-1+4*N]/24 : 0; r->e4b = N == 5 ? T[N-2+4*N]/24 : 0;
    r->e0m = N == 5 ? T[2] : 0; r->e2m = N == 5 ? T[2+2*N]*0.5 : 0; r->e4m = N == 5 ? T[2+4*N]/24 : 0;
    r->ta = t[N-1]; r->tb = t[N-2];
    return 0;
}

/* The first two passes over a block of m targets: the endpoint distances
 * and the log argument of every target, then the logarithm. Each pass is
 * short enough for the core to overlap many targets. One division for the
 * log argument. */
static inline __attribute__((always_inline))
void symmetric_log(int64_t m, const double *zp, double *u1s, double *u2s, double *m0s, uint64x2_t *bad)
{
    const v2 one = v2_splat(1), zero = v2_splat(0);
    for (int64_t j = 0; j < m; j += 2) {
        const v2 a = load_real(zp, j, m), b = load_imag(zp, j, m);
        const v2 s = vmulq_f64(b, b), L = vaddq_f64(one, a), R = vsubq_f64(one, a);
        const v2 u1 = vsqrtq_f64(vfmaq_f64(s, L, L)), u2 = vsqrtq_f64(vfmaq_f64(s, R, R));
        const v2 aa = vabsq_f64(a), x = vsubq_f64(one, aa);
        const v2 umax = vmaxq_f64(u1, u2), umin = vminq_f64(u1, u2);
        const v2 arg2 = vaddq_f64(vaddq_f64(one, aa), umax);
        const uint64x2_t inside = vcgtq_f64(x, zero);
        /* arg2/arg1 with arg1 = s/(umin+x) inside, umin-x outside */
        const v2 ratio = vdivq_f64(vbslq_f64(inside, vmulq_f64(arg2, vaddq_f64(umin, x)), arg2),
                                   vbslq_f64(inside, s, vsubq_f64(umin, x)));
        *bad = vorrq_u64(*bad, vceqq_f64(b, zero));
        vst1q_f64(u1s + j, u1);
        vst1q_f64(u2s + j, u2);
        vst1q_f64(m0s + j, ratio);
    }
    for (int64_t j = 0; j < m; j += 2) vst1q_f64(m0s + j, log_pair(vld1q_f64(m0s + j)));
}

/* The third pass: recurrence, transform and, with D >= 1, the K3 (D == 2:
 * K3 and K5) corrections of the block's targets j0:j0+m-1, in w1(N,count)
 * and c(D,count). The formulas are those of rsqrt_pow_remainder_moments_r64,
 * with one division for the imaginary endpoint term. */
static inline __attribute__((always_inline))
void symmetric_weights(int64_t j0, int64_t m, const double *zp, const double *u1s, const double *u2s,
                       const double *m0s, const symmetric_rule *r, double *w1, double complex *c,
                       v2 *check, const int N, const int D)
{
    const v2 one = v2_splat(1), zero = v2_splat(0);
    const uint64x2_t sign = vdupq_n_u64(0x8000000000000000ull);
    const double e0a = r->e0a, e2a = r->e2a, o1a = r->o1a, o3a = r->o3a;
    const double e0b = r->e0b, e2b = r->e2b, o1b = r->o1b, o3b = r->o3b;
    const double e4a = r->e4a, e4b = r->e4b, e0m = r->e0m, e2m = r->e2m, e4m = r->e4m;
    const double ta = r->ta, tb = r->tb;
    for (int64_t j = 0; j < m; j += 2) {
        const v2 a = load_real(zp, j, m), b = load_imag(zp, j, m);
        const v2 s = vmulq_f64(b, b), cc = vfmaq_f64(s, a, a), L = vaddq_f64(one, a), R = vsubq_f64(one, a);
        const v2 u1 = vld1q_f64(u1s + j), u2 = vld1q_f64(u2s + j), m0 = vld1q_f64(m0s + j);
        const v2 dif = vsubq_f64(u2, u1), sum = vaddq_f64(u2, u1);
        /* m1, 2 m2, 6 m3 */
        const v2 m1 = vfmaq_f64(dif, a, m0);
        const v2 a3 = vmulq_n_f64(a, 3);
        const v2 m2 = vfmsq_f64(vfmaq_f64(sum, a3, m1), cc, m0);
        const v2 m3 = vfmsq_f64(vfmaq_f64(vaddq_f64(dif, dif), vaddq_f64(a3, vaddq_f64(a, a)), m2),
                                vmulq_n_f64(cc, 4), m1);
        /* 24 m4 = 6 sum + 7 a (6 m3) - 9 c (2 m2) */
        const v2 m4 = N == 5 ? vfmsq_f64(vfmaq_f64(vmulq_n_f64(sum, 6), vmulq_n_f64(a, 7), m3),
                                         vmulq_n_f64(cc, 9), m2) : zero;
        const v2 il = vdivq_f64(one, u1), ir = vdivq_f64(one, u2);
        /* K3 endpoint terms: inside (R/u2 + L/u1)/b; outside, from the
         * same-sign endpoint tails, sign(a) b (1/(u2 er) - 1/(u1 el)). */
        const uint64x2_t inside = vcltq_f64(vabsq_f64(a), one);
        const v2 el = vaddq_f64(u1, vabsq_f64(L)), er = vaddq_f64(u2, vabsq_f64(R));
        const v2 sb = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(b), vandq_u64(vreinterpretq_u64_f64(a), sign)));
        const v2 re0 = vsubq_f64(il, ir);
        const v2 im = vdivq_f64(vbslq_f64(inside, vfmaq_f64(vmulq_f64(R, ir), L, il),
                                          vmulq_f64(sb, vfmsq_f64(vmulq_f64(ir, el), il, er))),
                                vbslq_f64(inside, b, vmulq_f64(el, er)));
        /* lam(-+t) = e -+ o for t = ta, tb. */
        v2 ea = vfmaq_n_f64(vmulq_n_f64(m0, e0a), m2, e2a), oa = vfmaq_n_f64(vmulq_n_f64(m1, o1a), m3, o3a);
        v2 eb = vfmaq_n_f64(vmulq_n_f64(m0, e0b), m2, e2b), ob = vfmaq_n_f64(vmulq_n_f64(m1, o1b), m3, o3b);
        if (N == 5) {
            ea = vfmaq_n_f64(ea, m4, e4a);
            eb = vfmaq_n_f64(eb, m4, e4b);
        }
        const v2 lam0 = vsubq_f64(ea, oa), lam3 = vaddq_f64(ea, oa);
        const v2 lam1 = vsubq_f64(eb, ob), lam2 = vaddq_f64(eb, ob);
        const v2 d0 = vsubq_f64(v2_splat(-ta), a), d1 = vsubq_f64(v2_splat(-tb), a);
        const v2 d2 = vsubq_f64(v2_splat(tb), a), d3 = vsubq_f64(v2_splat(ta), a);
        const v2 D0 = vfmaq_f64(s, d0, d0), D1 = vfmaq_f64(s, d1, d1), D2 = vfmaq_f64(s, d2, d2), D3 = vfmaq_f64(s, d3, d3);
        const v2 out0 = vmulq_f64(lam0, vsqrtq_f64(D0)), out1 = vmulq_f64(lam1, vsqrtq_f64(D1));
        const v2 out2 = vmulq_f64(lam2, vsqrtq_f64(D2)), out3 = vmulq_f64(lam3, vsqrtq_f64(D3));
        const v2 q0 = vdivq_f64(lam0, D0), q1 = vdivq_f64(lam1, D1), q2 = vdivq_f64(lam2, D2), q3 = vdivq_f64(lam3, D3);
        v2 qsum = vaddq_f64(vaddq_f64(q0, q1), vaddq_f64(q2, q3));
        v2 re = vfmsq_f64(vfmsq_f64(vfmsq_f64(vfmsq_f64(re0, d0, q0), d1, q1), d2, q2), d3, q3);
        v2 outm = zero;
        if (N == 5) {
            /* The middle node t = 0: d = -a, lam = e. */
            const v2 lamm = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(m0, e0m), m2, e2m), m4, e4m);
            const v2 Dm = vfmaq_f64(s, a, a);
            outm = vmulq_f64(lamm, vsqrtq_f64(Dm));
            const v2 qm = vdivq_f64(lamm, Dm);
            qsum = vaddq_f64(qsum, qm);
            re = vfmaq_f64(re, a, qm);
        }
        const v2 imag = vfmsq_f64(im, b, qsum);
        v2 re5 = zero, imag5 = zero;
        if (D == 2) {
            /* K5: the endpoint terms with the cubes of 1/u1 and 1/u2, and at
             * the nodes lam/D^2. */
            const v2 il3 = vmulq_f64(vmulq_f64(il, il), il), ir3 = vmulq_f64(vmulq_f64(ir, ir), ir);
            const v2 over = vdivq_f64(one, vbslq_f64(inside, vmulq_n_f64(s, 3), vmulq_f64(el, er)));
            const v2 tl = vmulq_f64(vmulq_f64(sb, er), over), tr = vmulq_f64(vmulq_f64(sb, el), over);
            const v2 pl = vfmaq_n_f64(one, vmulq_f64(tl, tl), 1.0/3), pr = vfmaq_n_f64(one, vmulq_f64(tr, tr), 1.0/3);
            const v2 inner = vmulq_f64(vfmaq_f64(vaddq_f64(im, im), b, vfmaq_f64(vmulq_f64(R, ir3), L, il3)), over);
            const v2 exterior = vmulq_n_f64(vfmsq_f64(vmulq_f64(vmulq_f64(pr, tr), ir3), vmulq_f64(pl, tl), il3), 0.5);
            const v2 h0 = vdivq_f64(q0, D0), h1 = vdivq_f64(q1, D1), h2 = vdivq_f64(q2, D2), h3 = vdivq_f64(q3, D3);
            v2 hsum = vaddq_f64(vaddq_f64(h0, h1), vaddq_f64(h2, h3));
            re5 = vmulq_n_f64(vsubq_f64(il3, ir3), 1.0/3);
            re5 = vfmsq_f64(vfmsq_f64(vfmsq_f64(vfmsq_f64(re5, d0, h0), d1, h1), d2, h2), d3, h3);
            if (N == 5) {
                const v2 hm = vdivq_f64(vdivq_f64(vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(m0, e0m), m2, e2m), m4, e4m), cc), cc);
                hsum = vaddq_f64(hsum, hm);
                re5 = vfmaq_f64(re5, a, hm);
            }
            imag5 = vfmsq_f64(vbslq_f64(inside, inner, exterior), b, hsum);
            *check = vfmaq_f64(vfmaq_f64(*check, re5, zero), imag5, zero);
        }
        /* A nonfinite lam or distance makes a q, and so re or imag,
         * nonfinite: these two cover the weights. Without K3 the
         * weights are checked themselves. */
        if (D) *check = vfmaq_f64(vfmaq_f64(*check, re, zero), imag, zero);
        else *check = vfmaq_f64(*check, vaddq_f64(vaddq_f64(vaddq_f64(out0, out1), vaddq_f64(out2, out3)), outm), zero);
        double *wj = w1 + N*(j0+j);
        if (N == 4) {
            vst1q_f64(wj, vzip1q_f64(out0, out1));
            vst1q_f64(wj+2, vzip1q_f64(out2, out3));
        } else {
            /* GL5 order: -tb is node 1, the middle node 2, tb node 3. */
            vst1q_f64(wj, vzip1q_f64(out0, out1));
            wj[2] = vgetq_lane_f64(outm, 0);
            vst1q_f64(wj+3, vzip1q_f64(out2, out3));
        }
        if (D) vst1q_f64((double *)&c[D*(j0+j)], vzip1q_f64(re, imag));
        if (D == 2) vst1q_f64((double *)&c[D*(j0+j)+1], vzip1q_f64(re5, imag5));
        if (j+1 < m) {
            if (N == 4) {
                vst1q_f64(wj+4, vzip2q_f64(out0, out1));
                vst1q_f64(wj+6, vzip2q_f64(out2, out3));
            } else {
                vst1q_f64(wj+5, vzip2q_f64(out0, out1));
                wj[7] = vgetq_lane_f64(outm, 1);
                vst1q_f64(wj+8, vzip2q_f64(out2, out3));
            }
            if (D) vst1q_f64((double *)&c[D*(j0+j+1)], vzip2q_f64(re, imag));
            if (D == 2) vst1q_f64((double *)&c[D*(j0+j+1)+1], vzip2q_f64(re5, imag5));
        }
    }
}

enum { SYMMETRIC_BLOCK = 64 };

/* The rule's weights w1(N,count) and D corrections c(D,count) of count roots. */
static inline __attribute__((always_inline))
int remainder_symmetric(int64_t count, const double complex *z, const double *t, const double *hi,
                        const double *lo, double *w1, double complex *c, const int N, const int D)
{
    double u1s[SYMMETRIC_BLOCK], u2s[SYMMETRIC_BLOCK], m0s[SYMMETRIC_BLOCK];
    symmetric_rule r;
    if (symmetric_prepare(t, hi, lo, N, &r)) return 0;
    uint64x2_t bad = vdupq_n_u64(0);
    v2 check = v2_splat(0);
    for (int64_t j0 = 0; j0 < count; j0 += SYMMETRIC_BLOCK) {
        const int64_t m = count-j0 < SYMMETRIC_BLOCK ? count-j0 : SYMMETRIC_BLOCK;
        const double *zp = (const double *)(z + j0);
        symmetric_log(m, zp, u1s, u2s, m0s, &bad);
        symmetric_weights(j0, m, zp, u1s, u2s, m0s, &r, w1, c, &check, N, D);
    }
    bad = vorrq_u64(bad, not_finite(check));
    return !(vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1));
}

/* n = 4 or 5 nodes, depth = 0 to 2 corrections (K3, K5). Returns 0 when every
 * root succeeded; otherwise 1, and the caller recomputes all of them. */
int ssqmoments16_remainder_gl4_r64(int64_t n, int64_t count, const double complex *z, const double *t,
                                   const double *hi, const double *lo, int64_t depth, double *w1,
                                   double complex *c)
{
    if (n == 4 && depth == 1) return !remainder_symmetric(count, z, t, hi, lo, w1, c, 4, 1);
    if (n == 5 && depth == 0) return !remainder_symmetric(count, z, t, hi, lo, w1, c, 5, 0);
    if (n == 5 && depth == 1) return !remainder_symmetric(count, z, t, hi, lo, w1, c, 5, 1);
    if (n == 5 && depth == 2) return !remainder_symmetric(count, z, t, hi, lo, w1, c, 5, 2);
    return 1;
}

/* atan in Cephes' rational form, about 1e-16 relative. */
static inline v2 atan2_pair(v2 y, v2 x)
{
    static const double P[5] = {-8.750608600031904122785E-1, -1.615753718733365076637E1,
                                -7.500855792314704667340E1, -1.228866684490136173410E2,
                                -6.485021904942025371773E1};
    static const double Q[5] = {2.485846490142306297962E1, 1.650270098316988542046E2,
                                4.328810604912902668951E2, 4.853903996359136964868E2,
                                1.945506571482613964425E2};
    const v2 ax = vabsq_f64(x), ay = vabsq_f64(y);
    const v2 t = vdivq_f64(vminq_f64(ax, ay), vmaxq_f64(ax, ay));
    const uint64x2_t mid = vcgtq_f64(t, v2_splat(0.66));
    const v2 one = v2_splat(1);
    const v2 u = vbslq_f64(mid, vdivq_f64(vsubq_f64(t, one), vaddq_f64(t, one)), t);
    const v2 z = vmulq_f64(u, u);
    v2 p = vfmaq_n_f64(v2_splat(P[1]), z, P[0]);
    p = vfmaq_f64(v2_splat(P[2]), p, z);
    p = vfmaq_f64(v2_splat(P[3]), p, z);
    p = vfmaq_f64(v2_splat(P[4]), p, z);
    v2 q = vaddq_f64(z, v2_splat(Q[0]));
    q = vfmaq_f64(v2_splat(Q[1]), q, z);
    q = vfmaq_f64(v2_splat(Q[2]), q, z);
    q = vfmaq_f64(v2_splat(Q[3]), q, z);
    q = vfmaq_f64(v2_splat(Q[4]), q, z);
    v2 r = vfmaq_f64(u, vmulq_f64(u, z), vdivq_f64(p, q));
    r = vaddq_f64(r, vbslq_f64(mid, v2_splat(0.78539816339744830962 + 3.061616997868383e-17), v2_splat(0)));
    r = vbslq_f64(vcgtq_f64(ay, ax), vsubq_f64(v2_splat(1.57079632679489661923), r), r);
    r = vbslq_f64(vcltq_f64(x, v2_splat(0)), vsubq_f64(v2_splat(3.14159265358979323846), r), r);
    const uint64x2_t sign = vandq_u64(vreinterpretq_u64_f64(y), vdupq_n_u64(0x8000000000000000ull));
    return vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(r), sign));
}

typedef struct { v2 re, im; } pair_complex;

static inline pair_complex complex_mul(pair_complex x, pair_complex y)
{
    return (pair_complex){vfmsq_f64(vmulq_f64(x.re, y.re), x.im, y.im),
                           vfmaq_f64(vmulq_f64(x.re, y.im), x.im, y.re)};
}

static inline pair_complex complex_div(pair_complex x, pair_complex y)
{
    const v2 scale = vdivq_f64(v2_splat(1), vfmaq_f64(vmulq_f64(y.re, y.re), y.im, y.im));
    return (pair_complex){vmulq_f64(vfmaq_f64(vmulq_f64(x.re, y.re), x.im, y.im), scale),
                           vmulq_f64(vfmsq_f64(vmulq_f64(x.im, y.re), x.re, y.im), scale)};
}

/* Principal square root. */
static inline pair_complex complex_sqrt(pair_complex x)
{
    const v2 modulus = vsqrtq_f64(vfmaq_f64(vmulq_f64(x.re, x.re), x.im, x.im));
    const v2 t = vsqrtq_f64(vmulq_n_f64(vaddq_f64(modulus, vabsq_f64(x.re)), 0.5));
    /* sqrt(0) = 0: avoid 0/0. */
    const v2 s = vbslq_f64(vceqq_f64(t, v2_splat(0)), v2_splat(0), vdivq_f64(x.im, vaddq_f64(t, t)));
    const uint64x2_t negative = vcltq_f64(x.re, v2_splat(0));
    const uint64x2_t sign = vandq_u64(vreinterpretq_u64_f64(x.im), vdupq_n_u64(0x8000000000000000ull));
    const v2 signed_t = vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(t), sign));
    return (pair_complex){vbslq_f64(negative, vabsq_f64(s), t), vbslq_f64(negative, signed_t, s)};
}

/* j_log_argument of dual_root_moments.f90. */
static inline pair_complex log_argument(v2 s, v2 r, v2 b2, pair_complex c, pair_complex delta)
{
    const pair_complex common = {vfmaq_f64(b2, c.re, s), vmulq_f64(c.im, s)};
    const pair_complex offset = {vmulq_f64(delta.re, r), vmulq_f64(delta.im, r)};
    const pair_complex sc = {vsubq_f64(s, c.re), vnegq_f64(c.im)};
    const uint64x2_t aligned = vcgeq_f64(vfmaq_f64(vmulq_f64(common.re, offset.re), common.im, offset.im),
                                         v2_splat(0));
    const pair_complex plus = complex_div(sc, (pair_complex){vaddq_f64(common.re, offset.re),
                                                             vaddq_f64(common.im, offset.im)});
    const pair_complex minus = complex_div((pair_complex){vsubq_f64(offset.re, common.re),
                                                          vsubq_f64(offset.im, common.im)},
                                          (pair_complex){vmulq_f64(b2, sc.re), vmulq_f64(b2, sc.im)});
    return (pair_complex){vbslq_f64(aligned, plus.re, minus.re), vbslq_f64(aligned, plus.im, minus.im)};
}

/* log(1+x)/x: a short series near zero, else the complex log. */
static inline pair_complex log_ratio(pair_complex x)
{
    const v2 one = v2_splat(1);
    const v2 x2 = vfmaq_f64(vmulq_f64(x.re, x.re), x.im, x.im);
    const uint64x2_t small = vcltq_f64(x2, v2_splat(0.05*0.05));
    pair_complex series = {v2_splat(0), v2_splat(0)}, general = series;
    if (vgetq_lane_u64(small, 0) | vgetq_lane_u64(small, 1)) {
        /* sum_{k=1}^{12} (-x)^(k-1)/k by Horner, below 2e-17 for |x| < 0.05 */
        series.re = v2_splat(1.0/12);
        for (int k = 11; k >= 1; --k)
            series = (pair_complex){vfmsq_f64(vfmsq_f64(v2_splat(1.0/k), series.re, x.re), vnegq_f64(series.im), x.im),
                                     vnegq_f64(vfmaq_f64(vmulq_f64(series.re, x.im), series.im, x.re))};
    }
    if (!(vgetq_lane_u64(small, 0) & vgetq_lane_u64(small, 1))) {
        const pair_complex y = {vaddq_f64(one, x.re), x.im};
        const pair_complex logy = {vmulq_n_f64(log_pair(vfmaq_f64(vmulq_f64(y.re, y.re), y.im, y.im)), 0.5),
                                    atan2_pair(y.im, y.re)};
        general = complex_div(logy, x);
    }
    return (pair_complex){vbslq_f64(small, series.re, general.re), vbslq_f64(small, series.im, general.im)};
}

/* The |center| > 1 form of i12_first_two: reflect a > 1 to a < -1,
 * form kappa from same-sign endpoint terms and J = kappa log(1+x)/x with
 * x = delta kappa. */
static inline pair_complex exterior_j(v2 a, v2 b2, pair_complex c, pair_complex delta)
{
    const v2 one = v2_splat(1);
    const uint64x2_t reflect = vcgtq_f64(a, one);
    const v2 center = vbslq_f64(reflect, vnegq_f64(a), a);
    c.re = vbslq_f64(reflect, vnegq_f64(c.re), c.re);
    delta.im = vbslq_f64(reflect, vnegq_f64(delta.im), delta.im);
    const v2 sl = vnegq_f64(vaddq_f64(one, center)), sr = vsubq_f64(one, center);
    const v2 rl = vsqrtq_f64(vfmaq_f64(b2, sl, sl)), rr = vsqrtq_f64(vfmaq_f64(b2, sr, sr));
    const pair_complex plus = {vaddq_f64(delta.re, c.re), vaddq_f64(delta.im, c.im)};
    const pair_complex rational = complex_div((pair_complex){b2, v2_splat(0)}, plus);
    const uint64x2_t aligned = vcgeq_f64(vfmaq_f64(vmulq_f64(delta.re, c.re), delta.im, c.im), v2_splat(0));
    const pair_complex dmc = {vbslq_f64(aligned, rational.re, vsubq_f64(delta.re, c.re)),
                               vbslq_f64(aligned, rational.im, vsubq_f64(delta.im, c.im))};
    const v2 first = vdivq_f64(vfmsq_f64(vmulq_f64(sr, sr), sl, sl), vfmaq_f64(vmulq_f64(sr, rl), sl, rr));
    const v2 second = vmulq_n_f64(vaddq_f64(vdivq_f64(one, vaddq_f64(sl, rl)), vdivq_f64(one, vaddq_f64(sr, rr))), 2);
    const v2 scale = vdivq_f64(second, vaddq_f64(rl, rr));
    const pair_complex factor = {vfmsq_f64(first, scale, c.re), vnegq_f64(vmulq_f64(scale, c.im))};
    const pair_complex fd = complex_mul(factor, dmc);
    const pair_complex numerator = {vaddq_f64(v2_splat(2), fd.re), fd.im};
    const v2 inverse_rs = vdivq_f64(one, vaddq_f64(rr, sr));
    const pair_complex grow = {vfmaq_f64(one, delta.re, inverse_rs), vmulq_f64(delta.im, inverse_rs)};
    const pair_complex gd = complex_mul(grow, dmc);
    const pair_complex denominator = complex_mul((pair_complex){vaddq_f64(sr, gd.re), gd.im},
                                                (pair_complex){vsubq_f64(sl, c.re), vnegq_f64(c.im)});
    const pair_complex kap = complex_div(numerator, denominator);
    pair_complex j = complex_mul(kap, log_ratio(complex_mul(delta, kap)));
    j.re = vbslq_f64(reflect, vnegq_f64(j.re), j.re);
    return j;
}

/* I12(0:1) of two pairs, z = a + ib (b >= 0) and w = p + iq (q > 0), with
 * the endpoint distances u1 = |-1-z| and u2 = |1-z|: the forms of
 * dual_root_moments.f90's i12_first_two in FP64. */
static inline void dual_first_two(v2 a, v2 b, v2 p, v2 q, v2 u1, v2 u2, v2 *i12)
{
    const v2 one = v2_splat(1), b2 = vmulq_f64(b, b);
    const pair_complex c = {vsubq_f64(p, a), q};
    /* delta^2 = (c - ib)(c + ib) */
    const pair_complex delta_sq = complex_mul((pair_complex){c.re, vsubq_f64(c.im, b)},
                                             (pair_complex){c.re, vaddq_f64(c.im, b)});
    const v2 dsq2 = vfmaq_f64(vmulq_f64(delta_sq.re, delta_sq.re), delta_sq.im, delta_sq.im);
    const v2 limit = vmulq_n_f64(b2, 0.01);
    const uint64x2_t series = vandq_u64(vandq_u64(vcgeq_f64(b, vmulq_n_f64(vaddq_f64(one, vabsq_f64(a)), 0.001)),
                                                  vcleq_f64(vabsq_f64(a), v2_splat(1.1))),
                                        vcltq_f64(dsq2, vmulq_f64(limit, limit)));
    const uint64x2_t interior = vcleq_f64(vabsq_f64(a), one);
    const v2 sl = vnegq_f64(vaddq_f64(one, a)), sr = vsubq_f64(one, a);
    pair_complex j = {v2_splat(0), v2_splat(0)}, js = j;
    const uint64x2_t any_series = series, any_log = vbicq_u64(interior, series);
    const uint64x2_t any_exterior = vbicq_u64(vbicq_u64(vdupq_n_u64(~0ull), interior), series);
    if (vgetq_lane_u64(any_series, 0) | vgetq_lane_u64(any_series, 1)) {
        const v2 ul = vdivq_f64(sl, vaddq_f64(u1, b)), ur = vdivq_f64(sr, vaddq_f64(u2, b));
        pair_complex vl = {vfmaq_f64(b, c.re, ul), vmulq_f64(c.im, ul)};
        pair_complex vr = {vfmaq_f64(b, c.re, ur), vmulq_f64(c.im, ur)};
        vl = complex_div((pair_complex){one, v2_splat(0)}, vl);
        vr = complex_div((pair_complex){one, v2_splat(0)}, vr);
        const pair_complex left = complex_mul(delta_sq, complex_mul(vl, vl));
        const pair_complex right = complex_mul(delta_sq, complex_mul(vr, vr));
        pair_complex fl = {v2_splat(0), v2_splat(0)}, fr = fl;
        for (int k = 10; k >= 2; --k) {
            fl = complex_mul(left, (pair_complex){vaddq_f64(v2_splat(1.0/(2*k+1)), fl.re), fl.im});
            fr = complex_mul(right, (pair_complex){vaddq_f64(v2_splat(1.0/(2*k+1)), fr.re), fr.im});
        }
        /* L/3 + L fl = L (1/3 + fl) */
        const pair_complex tl = complex_mul(vl, complex_mul(left, (pair_complex){vaddq_f64(fl.re, v2_splat(1.0/3)), fl.im}));
        const pair_complex tr = complex_mul(vr, complex_mul(right, (pair_complex){vaddq_f64(fr.re, v2_splat(1.0/3)), fr.im}));
        js.re = vmulq_n_f64(vaddq_f64(vsubq_f64(vl.re, vr.re), vsubq_f64(tl.re, tr.re)), 2);
        js.im = vmulq_n_f64(vaddq_f64(vsubq_f64(vl.im, vr.im), vsubq_f64(tl.im, tr.im)), 2);
    }
    if (vgetq_lane_u64(any_log, 0) | vgetq_lane_u64(any_log, 1)) {
        const pair_complex delta = complex_sqrt(delta_sq);
        const pair_complex x = complex_div(log_argument(sr, u2, b2, c, delta),
                                          log_argument(sl, u1, b2, c, delta));
        const pair_complex logx = {vmulq_n_f64(log_pair(vfmaq_f64(vmulq_f64(x.re, x.re), x.im, x.im)), 0.5),
                                    atan2_pair(x.im, x.re)};
        j = complex_div(logx, delta);
    }
    if (vgetq_lane_u64(any_exterior, 0) | vgetq_lane_u64(any_exterior, 1)) {
        const pair_complex je = exterior_j(a, b2, c, complex_sqrt(delta_sq));
        j.re = vbslq_f64(interior, j.re, je.re);
        j.im = vbslq_f64(interior, j.im, je.im);
    }
    j.re = vbslq_f64(series, js.re, j.re);
    j.im = vbslq_f64(series, js.im, j.im);
    i12[0] = vdivq_f64(j.im, q);
    i12[1] = vfmaq_f64(j.re, p, i12[0]);
}

/* The series in x = delta^2 u^2 below stops at x^4, a truncation below
 * 6.5e-12 relative over the check's sweep. */
enum { DUAL_SERIES_TERMS = 4 };

/* I12(0:1) of count pairs of a distance root z and a projected root w, in
 * i12(2,count): J = int dt/(|t-z| (t-w)) with I12(0) = Im J/q and
 * I12(1) = Re J + p I12(0). z = a + ib, w = p + iq, b, q > 0.
 *
 * Every pair takes the series of dual_first_two in one pass:
 * J = 2 (h(vl) - h(vr)) with h(v) = atanh(delta v)/delta, vl = 1/(b + c ul),
 * vr = 1/(b + c ur), ul = -(1+a)/(u1+b), ur = (1-a)/(u2+b), c = w - a and
 * delta^2 = c^2 + b^2, is 2 atanh(delta u)/delta with
 * u = (vl - vr)/(1 - delta^2 vl vr) = (ur - ul)/(b (ul+ur) + c (ul ur - 1)),
 * so J = 2 u sum_k x^k/(2k+1). Its test is |delta^2| < b^2/100, out to
 * |a| = 3. Pairs that fail it are redone afterwards by dual_first_two. No
 * logarithm or GL transform is needed. Returns 1 when every moment is finite. */
int ssqmoments16_dual_first_two_neon(int64_t count, const double complex *z, const double complex *w, double *i12)
{
    enum { BLOCK = 64 };
    const v2 one = v2_splat(1), zero = v2_splat(0);
    uint64x2_t bad = vdupq_n_u64(0);
    v2 check[4] = {zero, zero, zero, zero};
    int64_t slow[BLOCK+1];
    for (int64_t j0 = 0; j0 < count; j0 += BLOCK) {
        const int64_t m = count-j0 < BLOCK ? count-j0 : BLOCK;
        const double *zp = (const double *)(z + j0), *wp = (const double *)(w + j0);
        double *out = i12 + 2*j0;
        int64_t ns = 0;
        double VR[BLOCK], VI[BLOCK], DRE[BLOCK], DIM[BLOCK];
        /* Stage 1: u and delta^2, two divisions. */
        for (int64_t j = 0; j < m; j += 2) {
            const v2 a = load_real(zp, j, m), b = vabsq_f64(load_imag(zp, j, m));
            const v2 p = load_real(wp, j, m), q = vabsq_f64(load_imag(wp, j, m));
            const v2 s = vmulq_f64(b, b), L = vaddq_f64(one, a), R = vsubq_f64(one, a);
            const v2 u1 = vsqrtq_f64(vfmaq_f64(s, L, L)), u2 = vsqrtq_f64(vfmaq_f64(s, R, R));
            const v2 cr = vsubq_f64(p, a);
            const v2 dre = vfmaq_f64(vfmsq_f64(vmulq_f64(cr, cr), q, q), b, b), dim = vmulq_f64(vaddq_f64(cr, cr), q);
            const uint64x2_t series = vandq_u64(vcgeq_f64(b, vmulq_n_f64(vaddq_f64(one, vabsq_f64(a)), 0.001)),
                                                vcltq_f64(vfmaq_f64(vmulq_f64(dre, dre), dim, dim),
                                                          vmulq_n_f64(vmulq_f64(s, s), 1e-4)));
            bad = vorrq_u64(bad, vorrq_u64(vceqq_f64(b, zero), vceqq_f64(q, zero)));
            /* u with ul = -L/el, ur = R/er over el er: (R el + L er) / (b (R el - L er)
             * - c (L R + el er)), one division. */
            const v2 el = vaddq_f64(u1, b), er = vaddq_f64(u2, b);
            const v2 N = vfmaq_f64(vmulq_f64(R, el), L, er), M = vfmsq_f64(vmulq_f64(R, el), L, er);
            const v2 G = vnegq_f64(vfmaq_f64(vmulq_f64(L, R), el, er));
            const v2 x = vfmaq_f64(vmulq_f64(b, M), cr, G), y = vmulq_f64(q, G);
            const v2 scale = vdivq_f64(N, vfmaq_f64(vmulq_f64(x, x), y, y));
            vst1q_f64(VR + j, vmulq_f64(x, scale));
            vst1q_f64(VI + j, vnegq_f64(vmulq_f64(y, scale)));
            vst1q_f64(DRE + j, dre);
            vst1q_f64(DIM + j, dim);
            slow[ns] = j;
            ns += (int64_t)(~vgetq_lane_u64(series, 0) & 1);
            if (j+1 < m) {
                slow[ns] = j+1;
                ns += (int64_t)(~vgetq_lane_u64(series, 1) & 1);
            }
        }
        /* Stage 2: the series, J and the moments. Lanes that failed the
         * series test are overwritten below. */
        for (int64_t j = 0; j < m; j += 2) {
            const v2 vr = vld1q_f64(VR + j), vi = vld1q_f64(VI + j), dre = vld1q_f64(DRE + j), dim = vld1q_f64(DIM + j);
            const v2 p = load_real(wp, j, m), q = vabsq_f64(load_imag(wp, j, m));
            const v2 sq_re = vfmsq_f64(vmulq_f64(vr, vr), vi, vi), sq_im = vmulq_f64(vaddq_f64(vr, vr), vi);
            const v2 x_re = vfmsq_f64(vmulq_f64(dre, sq_re), dim, sq_im);
            const v2 x_im = vfmaq_f64(vmulq_f64(dre, sq_im), dim, sq_re);
            /* The first Horner step, from the real constant. */
            v2 f_re = vfmaq_f64(v2_splat(1.0/(2*DUAL_SERIES_TERMS-1)), x_re, v2_splat(1.0/(2*DUAL_SERIES_TERMS+1)));
            v2 f_im = vmulq_n_f64(x_im, 1.0/(2*DUAL_SERIES_TERMS+1));
            for (int k = DUAL_SERIES_TERMS-2; k >= 0; --k) {
                const v2 next_re = vfmsq_f64(vmulq_f64(f_re, x_re), f_im, x_im);
                f_im = vfmaq_f64(vmulq_f64(f_re, x_im), f_im, x_re);
                f_re = vaddq_f64(next_re, v2_splat(1.0/(2*k+1)));
            }
            const v2 j_re = vmulq_n_f64(vfmsq_f64(vmulq_f64(vr, f_re), vi, f_im), 2);
            const v2 j_im = vmulq_n_f64(vfmaq_f64(vmulq_f64(vr, f_im), vi, f_re), 2);
            const v2 m0 = vdivq_f64(j_im, q), m1 = vfmaq_f64(j_re, p, m0);
            vst1q_f64(out + 2*j, vzip1q_f64(m0, m1));
            if (j+1 < m) vst1q_f64(out + 2*j+2, vzip2q_f64(m0, m1));
        }
        /* Pairs that failed the series test, two at a time. */
        if (ns & 1) slow[ns] = slow[ns-1];
        for (int64_t i = 0; i < ns; i += 2) {
            const int64_t j = slow[i], l = slow[i+1];
            const v2 a = v2_pair(zp[2*j], zp[2*l]), b = vabsq_f64(v2_pair(zp[2*j+1], zp[2*l+1]));
            const v2 p = v2_pair(wp[2*j], wp[2*l]), q = vabsq_f64(v2_pair(wp[2*j+1], wp[2*l+1]));
            const v2 s = vmulq_f64(b, b), L = vaddq_f64(one, a), R = vsubq_f64(one, a);
            v2 m12[2];
            dual_first_two(a, b, p, q, vsqrtq_f64(vfmaq_f64(s, L, L)), vsqrtq_f64(vfmaq_f64(s, R, R)), m12);
            vst1q_f64(out + 2*j, vzip1q_f64(m12[0], m12[1]));
            vst1q_f64(out + 2*l, vzip2q_f64(m12[0], m12[1]));
        }
        for (int64_t j = 0; j < m; ++j) check[j & 3] = vfmaq_f64(check[j & 3], vld1q_f64(out + 2*j), zero);
    }
    bad = vorrq_u64(bad, not_finite(vaddq_f64(vaddq_f64(check[0], check[1]), vaddq_f64(check[2], check[3]))));
    return !(vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1));
}
