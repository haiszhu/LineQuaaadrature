/* Singularity swap weights of order-4 edges, on 8 Gauss nodes, in FP64, AVX2:
 * order 8's remainder_gl8.c with the remainders side by side. To be tuned for
 * x86, only the Apple version was. Not run on Linux yet. The formulas are those
 * of apple_arm64/remainder_gl4.c. Eight roots go together. */
#pragma GCC target("avx2,fma")
#include <complex.h>
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

typedef __m256d v4;
enum { W = 2, ROOTS = 4*W };
#define INLINE static inline __attribute__((always_inline))
#define EACH _Pragma("GCC unroll 2") for (int w = 0; w < W; ++w)
INLINE v4 both(double a) { return _mm256_set1_pd(a); }
INLINE v4 size(v4 a) { return _mm256_andnot_pd(both(-0.0), a); }

/* log(n/d) for normal n, d > 0: n/d = 2^k (1+s)/(1-s) with |s| < 0.203, and
 * log((1+s)/(1-s)) = 2 (s + s^3 L(s^2)) with L of degree 6. */
INLINE v4 log_ratio(v4 n, v4 d)
{
    static const double c[7] = {0.33333333333333498, 0.19999999999607823, 0.14285714437722175, 0.11111089059069977,
                                0.090924280455854184, 0.07638892368565714, 0.075857400541129508};
    /* k + 1024 in the low bits, and as a double through the exponent of 2^52 */
    const __m256i base = _mm256_set1_epi64x(1024ll << 52), ni = _mm256_castpd_si256(n);
    const __m256i k = _mm256_srli_epi64(_mm256_add_epi64(_mm256_sub_epi64(ni, _mm256_castpd_si256(d)),
                                                         _mm256_set1_epi64x((1024ll << 52) + (1ll << 51))), 52);
    const v4 f = _mm256_castsi256_pd(_mm256_sub_epi64(ni, _mm256_sub_epi64(_mm256_slli_epi64(k, 52), base)));
    const v4 e = _mm256_castsi256_pd(_mm256_or_si256(k, _mm256_castpd_si256(both(0x1p52)))) - (0x1p52 + 1024);
    const v4 s = (f - d)/(f + d), z = s*s, z2 = z*z;
    v4 p = (c[4] + z*c[5]) + z2*c[6];
    p = ((c[0] + z*c[1]) + z2*(c[2] + z*c[3])) + (z2*z2)*p;
    return e*0.69314718055994530942 + 2*(s + s*(z*p));
}

INLINE void transpose(const v4 *a, double *o, int stride)
{
    const v4 l0 = _mm256_unpacklo_pd(a[0], a[1]), h0 = _mm256_unpackhi_pd(a[0], a[1]);
    const v4 l1 = _mm256_unpacklo_pd(a[2], a[3]), h1 = _mm256_unpackhi_pd(a[2], a[3]);
    _mm256_storeu_pd(o, _mm256_permute2f128_pd(l0, l1, 0x20)); _mm256_storeu_pd(o + stride, _mm256_permute2f128_pd(h0, h1, 0x20));
    _mm256_storeu_pd(o + 2*stride, _mm256_permute2f128_pd(l0, l1, 0x31)); _mm256_storeu_pd(o + 3*stride, _mm256_permute2f128_pd(h0, h1, 0x31));
}
INLINE void put_complex(double _Complex *c, const int stride, v4 re, v4 im)
{
    const v4 l = _mm256_unpacklo_pd(re, im), h = _mm256_unpackhi_pd(re, im);
    _mm_storeu_pd((double *)c, _mm256_castpd256_pd128(l)); _mm_storeu_pd((double *)(c + stride), _mm256_castpd256_pd128(h));
    _mm_storeu_pd((double *)(c + 2*stride), _mm256_extractf128_pd(l, 1)); _mm_storeu_pd((double *)(c + 3*stride), _mm256_extractf128_pd(h, 1));
}

/* The leading coefficients of the Legendre polynomials: with m_k = lead_k u_k
 *   u_k = a u_(k-1) - p (k-1)/k lead_(k-2)/lead_k u_(k-2) + ends/(k lead_k). */
static const double lead[8] = {1, 1, 1.5, 2.5, 4.375, 7.875, 14.4375, 26.8125};

/* One batch of roots, see below, with hi(k,j) times lead_k. */
INLINE void batch(const double _Complex *z, const double *t, const double *hi, double *w1, double _Complex *c, const int depth)
{
    v4 a[W], b[W], b2[W], p[W], u1[W], u2[W], r1[W], r2[W], s1[W], s2[W], out[W], odd[W], even[W], m[8][W], v[W][8], l[W][8];
    EACH {
        const v4 z0 = _mm256_loadu_pd((const double *)(z + 4*w)), z1 = _mm256_loadu_pd((const double *)(z + 4*w + 2));
        a[w] = _mm256_permute4x64_pd(_mm256_unpacklo_pd(z0, z1), 0xD8); b[w] = _mm256_permute4x64_pd(_mm256_unpackhi_pd(z0, z1), 0xD8);
        b2[w] = b[w]*b[w]; p[w] = a[w]*a[w] + b2[w];
        u1[w] = 1 + a[w]; u2[w] = 1 - a[w];        /* from the first end, to the second */
        r1[w] = _mm256_sqrt_pd(u1[w]*u1[w] + b2[w]); r2[w] = _mm256_sqrt_pd(u2[w]*u2[w] + b2[w]);
    }
    EACH {
        s1[w] = r1[w] + size(u1[w]); s2[w] = r2[w] + size(u2[w]);
        out[w] = _mm256_or_pd(u1[w], u2[w]);       /* by the sign bit, as is every choice below */
        const v4 n = _mm256_blendv_pd(s1[w]*s2[w], _mm256_blendv_pd(s2[w], s1[w], u2[w]), out[w]);
        const v4 d = _mm256_blendv_pd(b2[w], _mm256_blendv_pd(s1[w], s2[w], u2[w]), out[w]);
        m[0][w] = log_ratio(n, d);
        odd[w] = r2[w] - r1[w]; even[w] = r2[w] + r1[w]; m[1][w] = odd[w] + a[w]*m[0][w];
    }
#pragma GCC unroll 6
    for (int k = 2; k < 8; ++k) {
        const double end = 1/(k*lead[k]), back = (k - 1)*lead[k - 2]/(k*lead[k]);
        const v4 *ends = k & 1 ? odd : even;
        EACH m[k][w] = (ends[w]*end - (p[w]*back)*m[k - 2][w]) + a[w]*m[k - 1][w];
    }
    v4 kr[W], ki[W], nr[W], ni[W];
    EACH kr[w] = ki[w] = nr[w] = ni[w] = both(0);
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
        const double *h = hi + j;
        EACH {
            const v4 e = (m[0][w]*h[0] + m[2][w]*h[16]) + (m[4][w]*h[32] + m[6][w]*h[48]);
            const v4 o = (m[1][w]*h[8] + m[3][w]*h[24]) + (m[5][w]*h[40] + m[7][w]*h[56]);
            const v4 d0 = t[j] - a[w], d1 = t[7 - j] - a[w], l0 = e + o, l1 = e - o;
            const v4 q0 = d0*d0 + b2[w], q1 = d1*d1 + b2[w];
            l[w][j] = l0; l[w][7 - j] = l1;
            v[w][j] = l0*_mm256_sqrt_pd(q0); v[w][7 - j] = l1*_mm256_sqrt_pd(q1);
            if (!depth) continue;
            const v4 iq = 1/(q0*q1), f0 = l0*(q1*iq), f1 = l1*(q0*iq);
            kr[w] = kr[w] + (f0*d0 + f1*d1);
            ki[w] = ki[w] + (f0 + f1);
            if (depth < 2) continue;
            const v4 g0 = f0*(q1*iq), g1 = f1*(q0*iq);
            nr[w] = nr[w] + (g0*d0 + g1*d1);
            ni[w] = ni[w] + (g0 + g1);
        }
    }
    EACH {
        transpose(v[w], w1 + 32*w, 8); transpose(v[w] + 4, w1 + 32*w + 4, 8);
    }
    if (depth) EACH {
        /* int 1/|t-z|^3: the ends on both sides of a, or on one */
        const v4 ir = 1/(r1[w]*r2[w]), sum = u2[w]*r1[w] + u1[w]*r2[w];
        const v4 in = sum*ir/b2[w], ex = -4*a[w]*ir/(u2[w]*r1[w] - u1[w]*r2[w]);
        put_complex(c + depth*4*w, depth, odd[w]*ir - kr[w], b[w]*(_mm256_blendv_pd(in, ex, out[w]) - ki[w]));
        if (depth < 2) continue;
        /* int 1/|t-z|^5: outside, the tails from each end to infinity */
        const v4 i1 = 1/(r1[w]*r1[w]*r1[w]), i2 = 1/(r2[w]*r2[w]*r2[w]);
        const v4 t1 = (2*r1[w] + size(u1[w]))*i1/(3*s1[w]*s1[w]), t2 = (2*r2[w] + size(u2[w]))*i2/(3*s2[w]*s2[w]);
        const v4 in5 = (u1[w]*i1 + u2[w]*i2 + 2*in)/(3*b2[w]);
        put_complex(c + depth*4*w + 1, depth, (i1 - i2)*(1./3) - nr[w], b[w]*(_mm256_blendv_pd(in5, size(t1 - t2), out[w]) - ni[w]));
    }
}

/* w1(8,count) = |t_j-z| lambda_j, lambda the weights of 1/|t-z| at the nodes
 * t, through hi(8,8) of rsqrt_pow_integrals_prepare_gl_transform_r64. With
 * depth = 1 also the remainder
 *   K3 = int (t-conj(z))/|t-z|^3 dt - sum_j lambda_j (t_j-conj(z))/|t_j-z|^2
 * of rsqrt_pow_remainder_moments_r64 in c(depth,count), and with depth = 2 the
 * next one, K5 with |t-z|^5 and |t_j-z|^4. Any root with b > 0 is taken.
 * Returns 0, or 1 where the rule has not n = 8 nodes or without
 * AVX2. */
int ssqmoments16_remainder_gl4_r64(int64_t n, int64_t count, const double _Complex *z, const double *t, const double *hi,
                                   const double *lo, int64_t depth, double *w1, double _Complex *c)
{
    (void)lo;
    if (n != 8 || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return 1;
    double scaled[64];
    for (int k = 0; k < 8; ++k) for (int j = 0; j < 8; ++j) scaled[8*k + j] = lead[k]*hi[8*k + j];
    int64_t i = 0;
    for (; i + ROOTS <= count; i += ROOTS) {
        if (depth == 0) batch(z + i, t, scaled, w1 + 8*i, 0, 0);
        else if (depth == 1) batch(z + i, t, scaled, w1 + 8*i, c + i, 1);
        else batch(z + i, t, scaled, w1 + 8*i, c + 2*i, 2);
    }
    const int rest = (int)(count - i);
    if (!rest) return 0;
    double _Complex zr[ROOTS], cr[2*ROOTS];
    double wr[8*ROOTS];
    for (int k = 0; k < ROOTS; ++k) zr[k] = z[i + (k < rest ? k : 0)];
    if (depth == 0) batch(zr, t, scaled, wr, 0, 0);
    else if (depth == 1) batch(zr, t, scaled, wr, cr, 1);
    else batch(zr, t, scaled, wr, cr, 2);
    memcpy(w1 + 8*i, wr, 8*rest*sizeof *wr);
    if (depth) memcpy(c + depth*i, cr, depth*rest*sizeof *cr);
    return 0;
}
