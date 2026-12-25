/* Singularity swap weights of order-8 edges in FP64, Apple ARM64 NEON.
 *
 * For z = a+ib, b > 0, and the moments m_k = int t^k/|t-z| dt,
 *   k m_k = [t^(k-1) |t-z|] + (2k-1) a m_(k-1) - (k-1) |z|^2 m_(k-2),
 * upward from m_0. The recurrence amplifies rounding like rho^k, rho the
 * Bernstein ellipse of z. For order 8 and rho < 5 that leaves 1e-11 in m_7,
 * which only meets the seventh power in the integrand. Eight roots go together,
 * which hides the latency. */
#include <arm_neon.h>
#include <complex.h>
#include <stdint.h>
#include <string.h>

typedef float64x2_t v2;
enum { W = 4 };
#define INLINE static inline __attribute__((always_inline))
#define EACH _Pragma("clang loop unroll(full)") for (int w = 0; w < W; ++w)
/* Keeps the values of x together: clang would order the code one vector after
 * the other, and the core does not look ahead far enough to overlap them. */
#define TOGETHER(x) __asm__ volatile("" : "+w"((x)[0]), "+w"((x)[1]), "+w"((x)[2]), "+w"((x)[3]))
INLINE v2 both(double a) { return vdupq_n_f64(a); }

/* log(n/d) for normal n, d > 0: n/d = 2^k (1+s)/(1-s) with |s| < 0.203, and
 * log((1+s)/(1-s)) = 2 (s + s^3 L(s^2)) with L of degree 6. */
INLINE void log_ratio(const v2 *n, const v2 *d, v2 *y)
{
    static const double c[7] = {0.33333333333333498, 0.19999999999607823, 0.14285714437722175, 0.11111089059069977,
                                0.090924280455854184, 0.07638892368565714, 0.075857400541129508};
    v2 e[W], s[W], z[W], z2[W], p[W];
    EACH {
        const int64x2_t k = vshrq_n_s64(vaddq_s64(vsubq_s64(vreinterpretq_s64_f64(n[w]), vreinterpretq_s64_f64(d[w])),
                                                  vdupq_n_s64(1ll << 51)), 52);
        const v2 f = vreinterpretq_f64_s64(vsubq_s64(vreinterpretq_s64_f64(n[w]), vshlq_n_s64(k, 52)));
        e[w] = vcvtq_f64_s64(k);
        s[w] = (f - d[w])/(f + d[w]);
    }
    TOGETHER(s);
    EACH { z[w] = s[w]*s[w]; z2[w] = z[w]*z[w]; }
    TOGETHER(z2);
    EACH p[w] = (c[4] + z[w]*c[5]) + z2[w]*c[6];
    EACH p[w] = ((c[0] + z[w]*c[1]) + z2[w]*(c[2] + z[w]*c[3])) + (z2[w]*z2[w])*p[w];
    TOGETHER(p);
    EACH y[w] = e[w]*0.69314718055994530942 + 2*(s[w] + s[w]*(z[w]*p[w]));
}

/* The leading coefficients of the Legendre polynomials: with m_k = lead_k u_k
 *   u_k = a u_(k-1) - p (k-1)/k lead_(k-2)/lead_k u_(k-2) + ends/(k lead_k). */
static const double lead[8] = {1, 1, 1.5, 2.5, 4.375, 7.875, 14.4375, 26.8125};

/* One batch of 2 W roots, see below, with hi(k,j) times lead_k. */
INLINE void batch(const double _Complex *z, const double *t, const double *hi, double *w1, double _Complex *c, double _Complex *c5,
                  double *lambda)
{
    const v2 one = both(1);
    v2 q[8][W], root[8][W], a[W], b[W], b2[W], p[W], u1[W], u2[W], r1[W], r2[W], s1[W], s2[W], n[W], d[W], odd[W], even[W], m[8][W], v[8][W], l[8][W];
    uint64x2_t out[W];
    EACH {
        const v2 za = vld1q_f64((const double *)(z + 2*w)), zb = vld1q_f64((const double *)(z + 2*w + 1));
        a[w] = vuzp1q_f64(za, zb); b[w] = vuzp2q_f64(za, zb);
        b2[w] = b[w]*b[w]; p[w] = a[w]*a[w] + b2[w];
        u1[w] = one + a[w]; u2[w] = one - a[w];        /* from the first end, to the second */
        r1[w] = vsqrtq_f64(u1[w]*u1[w] + b2[w]); r2[w] = vsqrtq_f64(u2[w]*u2[w] + b2[w]);
    }
    TOGETHER(r1); TOGETHER(r2);
    EACH {
        const uint64x2_t left = vcltzq_f64(u1[w]), right = vcltzq_f64(u2[w]);
        s1[w] = r1[w] + vabsq_f64(u1[w]); s2[w] = r2[w] + vabsq_f64(u2[w]);
        out[w] = vorrq_u64(left, right);
        n[w] = vbslq_f64(out[w], vbslq_f64(right, s1[w], s2[w]), s1[w]*s2[w]);
        d[w] = vbslq_f64(out[w], vbslq_f64(right, s2[w], s1[w]), b2[w]);
    }
    TOGETHER(n); TOGETHER(d);
    /* |t_j-z|: the square roots run beside the chain from here to the moments */
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; j += 2) {
        EACH {
            const v2 d0 = t[j] - a[w], d1 = t[j + 1] - a[w];
            q[j][w] = d0*d0 + b2[w]; q[j + 1][w] = d1*d1 + b2[w];
            root[j][w] = vsqrtq_f64(q[j][w]); root[j + 1][w] = vsqrtq_f64(q[j + 1][w]);
        }
        TOGETHER(root[j]); TOGETHER(root[j + 1]);
        if (!j) log_ratio(n, d, m[0]);
    }
    EACH { odd[w] = r2[w] - r1[w]; even[w] = r2[w] + r1[w]; m[1][w] = odd[w] + a[w]*m[0][w]; }
    TOGETHER(m[1]);
#pragma clang loop unroll(full)
    for (int k = 2; k < 8; ++k) {
        const double end = 1/(k*lead[k]), back = (k - 1)*lead[k - 2]/(k*lead[k]);
        const v2 *ends = k & 1 ? odd : even;
        EACH m[k][w] = (ends[w]*end - (p[w]*back)*m[k - 2][w]) + a[w]*m[k - 1][w];
        TOGETHER(m[k]);
    }
    v2 kr[W], ki[W], nr[W], ni[W];
    EACH kr[w] = ki[w] = nr[w] = ni[w] = both(0);
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const double *h = hi + j;
        EACH {
            const v2 e = (m[0][w]*h[0] + m[2][w]*h[16]) + (m[4][w]*h[32] + m[6][w]*h[48]);
            const v2 o = (m[1][w]*h[8] + m[3][w]*h[24]) + (m[5][w]*h[40] + m[7][w]*h[56]);
            l[j][w] = e + o; l[7 - j][w] = e - o;
            v[j][w] = l[j][w]*root[j][w]; v[7 - j][w] = l[7 - j][w]*root[7 - j][w];
        }
        if (!c) continue;
        EACH {
            const v2 q0 = q[j][w], q1 = q[7 - j][w], d0 = t[j] - a[w], d1 = t[7 - j] - a[w];
            const v2 iq = 1/(q0*q1), f0 = l[j][w]*(q1*iq), f1 = l[7 - j][w]*(q0*iq);
            kr[w] += f0*d0 + f1*d1;
            ki[w] += f0 + f1;
            if (!c5) continue;
            const v2 g0 = f0*(q1*iq), g1 = f1*(q0*iq);
            nr[w] += g0*d0 + g1*d1;
            ni[w] += g0 + g1;
        }
    }
    EACH
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; j += 2) {
            vst1q_f64(w1 + 16*w + j, vzip1q_f64(v[j][w], v[j + 1][w]));
            vst1q_f64(w1 + 16*w + 8 + j, vzip2q_f64(v[j][w], v[j + 1][w]));
            if (!lambda) continue;
            vst1q_f64(lambda + 16*w + j, vzip1q_f64(l[j][w], l[j + 1][w]));
            vst1q_f64(lambda + 16*w + 8 + j, vzip2q_f64(l[j][w], l[j + 1][w]));
        }
    if (c) EACH {
        /* int 1/|t-z|^3: the ends on both sides of a, or on one */
        const v2 ir = 1/(r1[w]*r2[w]), sum = u2[w]*r1[w] + u1[w]*r2[w];
        const v2 in = sum*ir/b2[w], ex = -4*a[w]*ir/(u2[w]*r1[w] - u1[w]*r2[w]);
        const v2 re = odd[w]*ir - kr[w], im = b[w]*(vbslq_f64(out[w], ex, in) - ki[w]);
        vst1q_f64((double *)(c + 2*w), vzip1q_f64(re, im)); vst1q_f64((double *)(c + 2*w + 1), vzip2q_f64(re, im));
        if (!c5) continue;
        /* int 1/|t-z|^5: outside, the tails from each end to infinity */
        const v2 i1 = 1/(r1[w]*r1[w]*r1[w]), i2 = 1/(r2[w]*r2[w]*r2[w]);
        const v2 t1 = (2*r1[w] + vabsq_f64(u1[w]))*i1/(3*s1[w]*s1[w]), t2 = (2*r2[w] + vabsq_f64(u2[w]))*i2/(3*s2[w]*s2[w]);
        const v2 in5 = (u1[w]*i1 + u2[w]*i2 + 2*in)/(3*b2[w]);
        const v2 re5 = (i1 - i2)*(1./3) - nr[w], im5 = b[w]*(vbslq_f64(out[w], vabsq_f64(t1 - t2), in5) - ni[w]);
        vst1q_f64((double *)(c5 + 2*w), vzip1q_f64(re5, im5)); vst1q_f64((double *)(c5 + 2*w + 1), vzip2q_f64(re5, im5));
    }
}

/* w1(8,count) = |t_j-z| lambda_j, lambda the weights of 1/|t-z| at the nodes
 * t, through hi(8,8) of rsqrt_pow_integrals_prepare_gl_transform_r64. The
 * weights themselves go to lambda(8,count), given or null. With
 * c, also the remainder
 *   K3 = int (t-conj(z))/|t-z|^3 dt - sum_j lambda_j (t_j-conj(z))/|t_j-z|^2
 * of rsqrt_pow_remainder_moments_r64, and with c5 the next one, K5 with |t-z|^5
 * and |t_j-z|^4. Any root with b > 0 is taken. Returns 0. */
int ssqmoments16_remainder_gl8_r64(int64_t count, const double _Complex *z, const double *t, const double *hi,
                                   double *w1, double _Complex *c, double _Complex *c5, double *lambda)
{
    double scaled[64];
    for (int k = 0; k < 8; ++k) for (int j = 0; j < 8; ++j) scaled[8*k + j] = lead[k]*hi[8*k + j];
    int64_t i = 0;
    for (; i + 2*W <= count; i += 2*W) {
        double *l = lambda ? lambda + 8*i : 0;
        if (!c) batch(z + i, t, scaled, w1 + 8*i, 0, 0, l);
        else if (!c5) batch(z + i, t, scaled, w1 + 8*i, c + i, 0, l);
        else batch(z + i, t, scaled, w1 + 8*i, c + i, c5 + i, l);
    }
    const int rest = (int)(count - i);
    if (!rest) return 0;
    double _Complex zr[2*W], cr[2*W], cr5[2*W];
    double wr[16*W], lr[16*W];
    for (int k = 0; k < 2*W; ++k) zr[k] = z[i + (k < rest ? k : 0)];
    batch(zr, t, scaled, wr, cr, cr5, lr);
    memcpy(w1 + 8*i, wr, 8*rest*sizeof *wr);
    if (lambda) memcpy(lambda + 8*i, lr, 8*rest*sizeof *lr);
    if (c) memcpy(c + i, cr, rest*sizeof *cr);
    if (c5) memcpy(c5 + i, cr5, rest*sizeof *cr5);
    return 0;
}
