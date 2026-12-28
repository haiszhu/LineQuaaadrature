/* Singularity swap weights and first moments' remainders of order-4 edges in FP64, AVX2. The formulas are those of
 * apple_arm64/remainder_gl4.c, with the end terms of remainder_gl8.c. Eight roots go together. A GL4 or GL5 rule
 * takes three or four steps of the recurrence, so plain FP64 keeps about 1e-13. */
#pragma GCC target("avx2,fma")
#include <complex.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef __m256d v4;
enum { MOST = 2 };
#define INLINE static inline __attribute__((always_inline))
#define EACH _Pragma("GCC unroll 2") for (int w = 0; w < W; ++w)
INLINE v4 both(double a) { return _mm256_set1_pd(a); }
INLINE v4 size(v4 a) { return _mm256_andnot_pd(both(-0.0), a); }
/* a b + c and c - a b. The Makefile builds this file without contraction. */
INLINE v4 madd(v4 a, v4 b, v4 c) { return _mm256_fmadd_pd(a, b, c); }
INLINE v4 nmadd(v4 a, v4 b, v4 c) { return _mm256_fnmadd_pd(a, b, c); }

/* log(n/d) for normal n, d > 0, as in remainder_gl8.c: n/d = 2^k (1+s)/(1-s) with |s| < 0.203, and
 * log((1+s)/(1-s)) = 2 (s + s^3 L(s^2)) with L of degree 6. */
INLINE v4 log_ratio(v4 n, v4 d)
{
    static const double c[7] = {0.33333333333333498, 0.19999999999607823, 0.14285714437722175, 0.11111089059069977,
                                0.090924280455854184, 0.07638892368565714, 0.075857400541129508};
    const __m256i base = _mm256_set1_epi64x(1024ll << 52), ni = _mm256_castpd_si256(n);
    const __m256i k = _mm256_srli_epi64(_mm256_add_epi64(_mm256_sub_epi64(ni, _mm256_castpd_si256(d)),
                                                         _mm256_set1_epi64x((1024ll << 52) + (1ll << 51))), 52);
    const v4 f = _mm256_castsi256_pd(_mm256_sub_epi64(ni, _mm256_sub_epi64(_mm256_slli_epi64(k, 52), base)));
    const v4 e = _mm256_castsi256_pd(_mm256_or_si256(k, _mm256_castpd_si256(both(0x1p52)))) - (0x1p52 + 1024);
    const v4 s = (f - d)/(f + d), z = s*s, z2 = z*z;
    v4 p = madd(z2, both(c[6]), madd(z, both(c[5]), both(c[4])));
    p = madd(z2, p, madd(z, both(c[3]), both(c[2])));
    p = madd(z2, p, madd(z, both(c[1]), both(c[0])));
    return madd(e, both(0.69314718055994530942), 2*madd(s*z, p, s));
}

/* Rows and columns exchanged. */
INLINE void transpose(v4 a, v4 b, v4 c, v4 d, double *o, int stride)
{
    const v4 l0 = _mm256_unpacklo_pd(a, b), h0 = _mm256_unpackhi_pd(a, b), l1 = _mm256_unpacklo_pd(c, d), h1 = _mm256_unpackhi_pd(c, d);
    _mm256_storeu_pd(o, _mm256_permute2f128_pd(l0, l1, 0x20)); _mm256_storeu_pd(o + stride, _mm256_permute2f128_pd(h0, h1, 0x20));
    _mm256_storeu_pd(o + 2*stride, _mm256_permute2f128_pd(l0, l1, 0x31)); _mm256_storeu_pd(o + 3*stride, _mm256_permute2f128_pd(h0, h1, 0x31));
}

/* The transform of a symmetric rule, t = -ta, -tb, (0,) tb, ta: node -+t has the weight e -+ o, with e from the moments
 * m0, m2 (, m4) and o from m1, m3. The middle node takes e alone. The recurrence below gives 2 m2, 6 m3 and 24 m4,
 * whose factors are in here. */
typedef struct { double e[3][3], o[2][2], ta, tb; } symmetric_rule;

/* Returns 0 if the nodes or the transform are not symmetric. */
static int prepare(const double *t, const double *hi, const double *lo, int N, symmetric_rule *r)
{
    static const double factor[5] = {1, 1, 0.5, 1.0/6, 1.0/24};
    double T[5][5];
    for (int k = 0; k < N; ++k) for (int i = 0; i < N; ++i) T[k][i] = hi[N*k + i] + lo[N*k + i];
    if (t[0] != -t[N - 1] || t[1] != -t[N - 2] || (N == 5 && t[2] != 0)) return 0;
    for (int k = 0; k < N; ++k) {
        for (int i = 0; i < N/2; ++i) if (T[k][N - 1 - i] != (k & 1 ? -T[k][i] : T[k][i])) return 0;
        if (N == 5 && (k & 1) && fabs(T[k][2]) > 1e-14*fabs(T[0][2])) return 0;
    }
    memset(r, 0, sizeof *r);
    for (int i = 0; i < N - 2; ++i)                  /* the nodes ta, tb and 0 */
        for (int k = 0; k < N; ++k) {
            if (!(k & 1)) r->e[i][k/2] = factor[k]*T[k][N - 1 - i];
            else if (i < 2) r->o[i][k/2] = factor[k]*T[k][N - 1 - i];
        }
    r->ta = t[N - 1]; r->tb = t[N - 2];
    return 1;
}

/* W vectors of roots z = a + ib: w1(N,:), lambda_k |t_k - z| with lambda the weights of 1/|t-z|, and the D remainders
 * c(D,:) of 1/|t-z|^3 and 1/|t-z|^5. bad collects 0 times every result, and all ones where b = 0. */
INLINE void batch(const int W, const int N, const int D, const double _Complex *z, const symmetric_rule *r, double *w1,
                  double _Complex *c, v4 *bad)
{
    const v4 zero = both(0), one = both(1);
    v4 a[MOST], b[MOST], s[MOST], cc[MOST], L[MOST], R[MOST], u1[MOST], u2[MOST], s1[MOST], s2[MOST], out[MOST], m[5][MOST];
    EACH {
        const v4 z0 = _mm256_loadu_pd((const double *)(z + 4*w)), z1 = _mm256_loadu_pd((const double *)(z + 4*w + 2));
        a[w] = _mm256_permute4x64_pd(_mm256_unpacklo_pd(z0, z1), 0xD8); b[w] = _mm256_permute4x64_pd(_mm256_unpackhi_pd(z0, z1), 0xD8);
        s[w] = b[w]*b[w]; cc[w] = madd(a[w], a[w], s[w]);
        L[w] = one + a[w]; R[w] = one - a[w];          /* from the first end, to the second */
        u1[w] = _mm256_sqrt_pd(madd(L[w], L[w], s[w])); u2[w] = _mm256_sqrt_pd(madd(R[w], R[w], s[w]));
        *bad = _mm256_or_pd(*bad, _mm256_cmp_pd(b[w], zero, _CMP_EQ_OQ));
    }
    /* m0 = int 1/|t-z| dt and its recurrence. out: a root beyond an end, by the sign bit, as is every choice below. */
    EACH {
        s1[w] = u1[w] + size(L[w]); s2[w] = u2[w] + size(R[w]); out[w] = _mm256_or_pd(L[w], R[w]);
        const v4 n = _mm256_blendv_pd(s1[w]*s2[w], _mm256_blendv_pd(s2[w], s1[w], R[w]), out[w]);
        const v4 d = _mm256_blendv_pd(s[w], _mm256_blendv_pd(s1[w], s2[w], R[w]), out[w]);
        m[0][w] = log_ratio(n, d);
    }
    EACH {
        const v4 odd = u2[w] - u1[w], even = u2[w] + u1[w];
        m[1][w] = madd(a[w], m[0][w], odd);
        m[2][w] = nmadd(cc[w], m[0][w], madd(3*a[w], m[1][w], even));
        m[3][w] = nmadd(4*cc[w], m[1][w], madd(5*a[w], m[2][w], 2*odd));
        if (N == 5) m[4][w] = nmadd(9*cc[w], m[2][w], madd(7*a[w], m[3][w], 6*even));
    }
    EACH {
        v4 e[3], o[2], l[5], dist[5], d2[5], sum = zero, re = zero, im = zero;
#pragma GCC unroll 3
        for (int i = 0; i < N - 2; ++i) {
            e[i] = madd(m[2][w], both(r->e[i][1]), m[0][w]*r->e[i][0]);
            if (N == 5) e[i] = madd(m[4][w], both(r->e[i][2]), e[i]);
            if (i < 2) o[i] = madd(m[3][w], both(r->o[i][1]), m[1][w]*r->o[i][0]);
        }
        /* the nodes -ta, -tb, tb, ta, 0 */
        l[0] = e[0] - o[0]; l[1] = e[1] - o[1]; l[2] = e[1] + o[1]; l[3] = e[0] + o[0];
        dist[0] = -r->ta - a[w]; dist[1] = -r->tb - a[w]; dist[2] = r->tb - a[w]; dist[3] = r->ta - a[w];
        if (N == 5) { l[4] = e[2]; dist[4] = -a[w]; d2[4] = cc[w]; }
        v4 weight[5];
#pragma GCC unroll 5
        for (int k = 0; k < N; ++k) {
            if (k < 4) d2[k] = madd(dist[k], dist[k], s[w]);
            weight[k] = l[k]*_mm256_sqrt_pd(d2[k]);
            if (!D) sum = sum + weight[k];
        }
        double *o1 = w1 + 4*N*w;
        if (N == 4) transpose(weight[0], weight[1], weight[2], weight[3], o1, 4);
        else {
            transpose(weight[0], weight[1], weight[4], weight[2], o1, 5);
            const __m128d lo = _mm256_castpd256_pd128(weight[3]), hi = _mm256_extractf128_pd(weight[3], 1);
            _mm_storel_pd(o1 + 4, lo); _mm_storeh_pd(o1 + 9, lo); _mm_storel_pd(o1 + 14, hi); _mm_storeh_pd(o1 + 19, hi);
        }
        if (!D) { *bad = _mm256_or_pd(*bad, _mm256_cmp_pd(sum - sum, zero, _CMP_NEQ_UQ)); continue; }
        /* 1/d2 at the four nodes from one division. The end terms of 1/|t-z|^3, over the ends on both sides of a or on
         * one, and the middle node share another. */
        const v4 outer = d2[0]*d2[3], inner = d2[1]*d2[2], pairs = one/(outer*inner), io = inner*pairs, ii = outer*pairs;
        const v4 ends = u1[w]*u2[w], g1 = R[w]*u1[w], g2 = L[w]*u2[w];
        const v4 den = _mm256_blendv_pd(s[w], g1 - g2, out[w]), num = _mm256_blendv_pd(g1 + g2, -4*a[w], out[w]);
        v4 q[5], over[5], iu, i3;
        over[0] = d2[3]*io; over[3] = d2[0]*io; over[1] = d2[2]*ii; over[2] = d2[1]*ii;
        if (N == 5) {
            const v4 all = one/((ends*den)*cc[w]), i = cc[w]*all;
            over[4] = (ends*den)*all; iu = den*i; i3 = num*i;
        } else {
            const v4 all = one/(ends*den);
            iu = den*all; i3 = num*all;
        }
#pragma GCC unroll 5
        for (int k = 0; k < N; ++k) { q[k] = l[k]*over[k]; re = madd(q[k], dist[k], re); im = im + q[k]; }
        re = (u2[w] - u1[w])*iu - re; im = b[w]*(i3 - im);
        *bad = _mm256_or_pd(*bad, _mm256_cmp_pd((re + im) - (re + im), zero, _CMP_NEQ_UQ));
        if (D == 1) {
            const v4 lo = _mm256_unpacklo_pd(re, im), hi = _mm256_unpackhi_pd(re, im);
            _mm256_storeu_pd((double *)(c + 4*w), _mm256_permute2f128_pd(lo, hi, 0x20));
            _mm256_storeu_pd((double *)(c + 4*w + 2), _mm256_permute2f128_pd(lo, hi, 0x31));
            continue;
        }
        /* 1/|t-z|^5: outside, the tails from each end to infinity */
        const v4 il = u2[w]*iu, ir = u1[w]*iu, il3 = il*il*il, ir3 = ir*ir*ir, s12 = s1[w]*s1[w], s22 = s2[w]*s2[w];
        const v4 third = one/(3*_mm256_blendv_pd(s[w], s12*s22, out[w]));
        const v4 t1 = (2*u1[w] + size(L[w]))*il3*s22, t2 = (2*u2[w] + size(R[w]))*ir3*s12;
        const v4 in = madd(L[w], il3, madd(R[w], ir3, 2*i3)), i5 = third*_mm256_blendv_pd(in, size(t1 - t2), out[w]);
        v4 re5 = zero, im5 = zero;
#pragma GCC unroll 5
        for (int k = 0; k < N; ++k) { const v4 h = q[k]*over[k]; re5 = madd(h, dist[k], re5); im5 = im5 + h; }
        re5 = (il3 - ir3)*(1.0/3) - re5; im5 = b[w]*(i5 - im5);
        *bad = _mm256_or_pd(*bad, _mm256_cmp_pd((re5 + im5) - (re5 + im5), zero, _CMP_NEQ_UQ));
        transpose(re, im, re5, im5, (double *)(c + 8*w), 4);
    }
}

/* All roots. The last ones go in a batch filled up with the first of them. Returns 0 if every root succeeded. */
INLINE int remainders(const int N, const int D, int64_t count, const double _Complex *z, const double *t, const double *hi,
                      const double *lo, double *w1, double _Complex *c)
{
    symmetric_rule r;
    if (!prepare(t, hi, lo, N, &r)) return 1;
    v4 bad = both(0);
    int64_t i = 0;
    for (; i + 8 <= count; i += 8) batch(2, N, D, z + i, &r, w1 + N*i, D ? c + D*i : 0, &bad);
    for (; i + 4 <= count; i += 4) batch(1, N, D, z + i, &r, w1 + N*i, D ? c + D*i : 0, &bad);
    const int rest = (int)(count - i);
    if (rest) {
        double _Complex zr[4], cr[8];
        double wr[20];
        for (int k = 0; k < 4; ++k) zr[k] = z[i + (k < rest ? k : 0)];
        batch(1, N, D, zr, &r, wr, cr, &bad);
        memcpy(w1 + N*i, wr, N*rest*sizeof *wr);
        if (D) memcpy(c + D*i, cr, D*rest*sizeof *cr);
    }
    return _mm256_movemask_pd(bad) != 0;
}

/* n = 4 or 5 nodes, depth = 0 to 2 remainders. The arguments and the result are those of the ARM kernel: 0 when every
 * root succeeded, otherwise 1, and the caller recomputes all of them. */
int ssqmoments16_remainder_gl4_r64(int64_t n, int64_t count, const double _Complex *z, const double *t, const double *hi,
                                   const double *lo, int64_t depth, double *w1, double _Complex *c)
{
    if (n == 4 && depth == 1) return remainders(4, 1, count, z, t, hi, lo, w1, c);
    if (n == 5 && depth == 0) return remainders(5, 0, count, z, t, hi, lo, w1, 0);
    if (n == 5 && depth == 1) return remainders(5, 1, count, z, t, hi, lo, w1, c);
    if (n == 5 && depth == 2) return remainders(5, 2, count, z, t, hi, lo, w1, c);
    return 1;
}
