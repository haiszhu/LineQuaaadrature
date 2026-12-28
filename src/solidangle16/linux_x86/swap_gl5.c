/* The solid angle on order-4 edges, five nodes each, AVX2: the singularity swap for the pairs with rfc 4 and the
 * sums on the levels for the others. The formula is that of the plain code in asvestas_solid_angle.f90, which
 * interpolates only the smooth H = |t-z|/R and takes the height from the edge's polynomial. A pair takes one lane
 * in the swap; in the levels eight nodes go together, four and their mirror images. */
#pragma GCC target("avx2,fma")
#include <complex.h>
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>

typedef __m256d v4;
/* A root closer to the edge than CLOSE takes the divided differences. */
#define CLOSE 0.01
#define TWO_PI 6.28318530717958647693
enum { N = 5, BLOCK = 128, MOST = BLOCK/4 + 1 };
#define INLINE static inline __attribute__((always_inline))
INLINE v4 both(double a) { return _mm256_set1_pd(a); }
INLINE v4 size(v4 a) { return _mm256_andnot_pd(both(-0.0), a); }
INLINE v4 sign(v4 a) { return _mm256_and_pd(both(-0.0), a); }
/* a or b by the sign bit of m */
INLINE v4 pick(v4 m, v4 a, v4 b) { return _mm256_blendv_pd(b, a, m); }
/* a b + c and c - a b. The Makefile builds this file without contraction. */
INLINE v4 madd(v4 a, v4 b, v4 c) { return _mm256_fmadd_pd(a, b, c); }
INLINE v4 nmadd(v4 a, v4 b, v4 c) { return _mm256_fnmadd_pd(a, b, c); }
INLINE v4 four(const double *a, const int64_t *i) { return _mm256_setr_pd(a[i[0]], a[i[1]], a[i[2]], a[i[3]]); }

/* 1/sqrt(a) and 1/sqrt(b) to 1e-13. One estimate of 12 bits serves both, from the upper halves of the numbers, which
 * a shift and another bias turn into single precision and back; then one step of order four. The numbers have to be in
 * the range of single precision, which fits() checks for the edges and the targets. */
INLINE void inverse_sqrt(v4 a, v4 b, v4 *ra, v4 *rb)
{
    const __m256i bias = _mm256_set1_epi32(896 << 20), zero = _mm256_setzero_si256();
    const __m256i high = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castpd_ps(a), _mm256_castpd_ps(b), 0xDD));
    const __m256 y = _mm256_rsqrt_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(high, bias), 3)));
    const __m256i back = _mm256_add_epi32(_mm256_srli_epi32(_mm256_castps_si256(y), 3), bias);
    const v4 ya = _mm256_castsi256_pd(_mm256_unpacklo_epi32(zero, back)), yb = _mm256_castsi256_pd(_mm256_unpackhi_epi32(zero, back));
    const v4 ea = nmadd(a*ya, ya, both(1)), eb = nmadd(b*yb, yb, both(1));
    *ra = madd(ya*ea, madd(ea, madd(ea, both(0.3125), both(0.375)), both(0.5)), ya);
    *rb = madd(yb*eb, madd(eb, madd(eb, both(0.3125), both(0.375)), both(0.5)), yb);
}
INLINE int fits(double square) { return square > 1e-26 && square < 1e30; }

/* Rows and columns exchanged. */
INLINE void transpose(v4 *a, v4 *b, v4 *c, v4 *d)
{
    const v4 l0 = _mm256_unpacklo_pd(*a, *b), h0 = _mm256_unpackhi_pd(*a, *b), l1 = _mm256_unpacklo_pd(*c, *d), h1 = _mm256_unpackhi_pd(*c, *d);
    *a = _mm256_permute2f128_pd(l0, l1, 0x20); *b = _mm256_permute2f128_pd(h0, h1, 0x20);
    *c = _mm256_permute2f128_pd(l0, l1, 0x31); *d = _mm256_permute2f128_pd(h0, h1, 0x31);
}

/* atan2(y, x), as in swap_gl8.c: atan(u) = u + u^3 A(u^2) for |u| <= tan(pi/8). */
INLINE v4 angle(v4 y, v4 x)
{
    static const double c[10] = {-0.33333333333333248, 0.19999999999898402, -0.14285714266095675, 0.11111109636473215,
                                 -0.090908525552000588, 0.076910551227061225, -0.066496133183949327, 0.05736329855276525,
                                 -0.044833270102766103, 0.022750422838032622};
    const v4 ax = size(x), ay = size(y), lo = _mm256_min_pd(ax, ay), hi = _mm256_max_pd(_mm256_max_pd(ax, ay), both(DBL_MIN));
    const v4 mid = hi*0.41421356237309504880 - lo;
    const v4 u = pick(mid, lo - hi, lo)/pick(mid, lo + hi, hi), z = u*u, z2 = z*z;
    v4 p = madd(both(c[9]), z, both(c[8]));
    p = madd(p, z2, madd(both(c[7]), z, both(c[6])));
    p = madd(p, z2, madd(both(c[5]), z, both(c[4])));
    p = madd(p, z2, madd(both(c[3]), z, both(c[2])));
    p = madd(p, z2, madd(both(c[1]), z, both(c[0])));
    v4 r = madd(u, z*p, u) + pick(mid, both(0.78539816339744830962), both(0));
    r = pick(ax - ay, 1.57079632679489661923 - r, r);
    r = pick(x, 3.14159265358979323846 - r, r);
    return _mm256_or_pd(size(r), sign(y));
}

/* log(n/d) for normal n, d > 0, as in ssqmoments16's remainder_gl8.c. */
INLINE v4 log_ratio(v4 n, v4 d)
{
    static const double c[7] = {0.33333333333333498, 0.19999999999607823, 0.14285714437722175, 0.11111089059069977,
                                0.090924280455854184, 0.07638892368565714, 0.075857400541129508};
    const __m256i base = _mm256_set1_epi64x(1024ll << 52), ni = _mm256_castpd_si256(n);
    const __m256i k = _mm256_srli_epi64(_mm256_add_epi64(_mm256_sub_epi64(ni, _mm256_castpd_si256(d)),
                                                         _mm256_set1_epi64x((1024ll << 52) + (1ll << 51))), 52);
    const v4 f = _mm256_castsi256_pd(_mm256_sub_epi64(ni, _mm256_sub_epi64(_mm256_slli_epi64(k, 52), base)));
    const v4 e = _mm256_castsi256_pd(_mm256_or_si256(k, _mm256_castpd_si256(both(0x1p52)))) - (0x1p52 + 1024);
    const v4 s = (f - d)/(f + d), z = s*s;
    v4 p = both(c[6]);
#pragma GCC unroll 6
    for (int i = 5; i >= 0; --i) p = madd(z, p, both(c[i]));
    return madd(e, both(0.69314718055994530942), 2*madd(s*z, p, s));
}

/* J = int_{-1}^1 dt/(|t-z| (t-w)) for z = a + ib, b > 0, and w = p + iq off the edge. With r1 and r2 the distances of
 * z from the ends and delta^2 = (w-z)(w-conj z),
 *   J = 2/delta atanh(delta u) = 2 u sum_k x^k/(2k+1),  u = 2/(r1 (1-w) - r2 (1+w)),  x = (delta u)^2.
 * With A = (r1+r2)/2 the denominator is 2/A (a - w A^2), and A^2 - 1 comes without a cancellation. So does
 * 1 - x = (w^2-1) (r1 r2 + b^2 - (1-a^2)) u^2/2 for the logarithm that takes over from the series. */
INLINE void series(int n, v4 xr, v4 xi, v4 x_2, v4 *fr, v4 *fi)
{
    /* sum_k x^k/(2k+1), k = 0:n, by division with t^2 - 2 Re x t + |x|^2 */
    v4 b = both(1.0/(2*n + 1)), b2 = both(0);
#pragma GCC unroll 11
    for (int k = n - 1; k > 0; --k) { const v4 next = madd(xr + xr, b, nmadd(x_2, b2, both(1.0/(2*k + 1)))); b2 = b; b = next; }
    *fr = madd(xr, b, nmadd(x_2, b2, both(1))); *fi = xi*b;
}
INLINE void dual_moment(v4 a, v4 b, v4 p, v4 q, v4 *jr, v4 *ji)
{
    const v4 one = both(1), L = one + a, R = one - a, b2 = b*b, x1 = madd(L, L, b2), x2 = madd(R, R, b2);
    v4 r1, r2, fr, fi;
    inverse_sqrt(x1, x2, &r1, &r2);
    r1 = r1*x1; r2 = r2*x2;
    /* A - 1 = n/d. The division by d waits for the one of u. */
    const v4 s1 = r1 + size(L), s2 = r2 + size(R), d = s1*s2, n = madd(_mm256_max_pd(size(a) - one, both(0)), d, 0.5*b2*(s1 + s2));
    const v4 A = d + n, d2 = d*d, cr = p - a, E = -madd(p, n*(A + d), cr*d2), F = q*(A*A), scale = A*d/madd(E, E, F*F), ur = E*scale, ui = F*scale;
    const v4 dr = nmadd(q - b, q + b, cr*cr), di = 2*cr*q, u2r = nmadd(ui, ui, ur*ur), u2i = 2*ur*ui;
    const v4 xr = nmadd(di, u2i, dr*u2r), xi = madd(dr, u2i, di*u2r), x_2 = madd(xr, xr, xi*xi);
    const int far = _mm256_movemask_pd(_mm256_cmp_pd(x_2, both(0.01), _CMP_NLT_UQ));
    if (_mm256_movemask_pd(_mm256_cmp_pd(x_2, both(1e-4), _CMP_NLT_UQ))) series(11, xr, xi, x_2, &fr, &fi);
    else {
        const v4 sr = nmadd(xi, xi, xr*xr), si = 2*xr*xi;
        const v4 hr = madd(sr, both(1.0/9), madd(xr, both(1.0/7), both(0.2))), hi = madd(si, both(1.0/9), xi*(1.0/7));
        fr = madd(sr, hr, nmadd(si, hi, madd(xr, both(1.0/3), both(1)))); fi = madd(sr, hi, madd(si, hr, xi*(1.0/3)));
    }
    if (far) {
        /* atanh(y) = log((1+y)^2/(1-x))/2 with y = sqrt(x), Re y >= 0 */
        const v4 m = _mm256_sqrt_pd(x_2), t = _mm256_sqrt_pd(0.5*(m + size(xr)) + DBL_MIN), o = 0.5*xi/t;
        const v4 yr = pick(xr, size(o), t), yi = pick(xr, _mm256_or_pd(t, sign(xi)), o);
        const v4 LR = size(L*R), over = r1*r2 + LR, K = b2 + pick(L*R, over, b2*(x1 + R*R)/over);
        const v4 tr = 0.5*K*nmadd(q, q, (p - one)*(p + one)), ti = K*(p*q);
        const v4 hr = nmadd(ti, u2i, tr*u2r), hi = madd(tr, u2i, ti*u2r);            /* 1 - x */
        const v4 zr = one + yr, z2r = nmadd(yi, yi, zr*zr), z2i = 2*zr*yi;
        const v4 lr = 0.5*log_ratio(madd(zr, zr, yi*yi), _mm256_sqrt_pd(madd(hr, hr, hi*hi)));
        const v4 li = 0.5*angle(nmadd(z2r, hi, z2i*hr), madd(z2r, hr, z2i*hi));
        const v4 gr = madd(lr, yr, li*yi)/m, gi = nmadd(lr, yi, li*yr)/m, use = _mm256_cmp_pd(x_2, both(0.01), _CMP_NLT_UQ);
        fr = pick(use, gr, fr); fi = pick(use, gi, fi);
    }
    *jr = 2*nmadd(ui, fi, ur*fr); *ji = 2*madd(ur, fi, ui*fr);
}

/* An edge in the frame (e1, e2, qhat), all from its middle node: the nodes x, their derivatives d, the powers c of
 * t^1 to t^4; the middle node and the ends from the patch's first node. A step s of the projected root leaves about
 * cubic |s|^3. */
typedef struct { double x[N][4], d[N][4], c[N][4], middle[4], end[2][4], over, cubic2; } edge_frame;

/* The rule's constants: the barycentric weights, l_k(w) = l(w) beta_k/(w-t_k), and the powers of the quartic with
 * f(0) = 0 from the sums (even) or differences (odd) of its values at +-t[4] and +-t[3]. */
typedef struct { double beta[N], power[N][2]; } rule;

INLINE v4 turned(const double *x, const v4 *axis) { return madd(both(x[0]), axis[0], madd(both(x[1]), axis[1], both(x[2])*axis[2])); }
static void edge_setup(const double *sx, const double *origin, const double *deriv, const double *ends, const v4 *axis, const rule *r, edge_frame *f)
{
    const v4 mid = turned(sx + 3*(N/2), axis), first = turned(origin, axis);
    v4 x[N], c[N];
#pragma GCC unroll 5
    for (int k = 0; k < N; ++k) {
        const double *s = sx + 3*k, *m = sx + 3*(N/2), y[3] = {s[0] - m[0], s[1] - m[1], s[2] - m[2]};
        x[k] = turned(y, axis);
        _mm256_storeu_pd(f->x[k], x[k]); _mm256_storeu_pd(f->d[k], turned(deriv + 3*k, axis));
    }
    c[0] = both(0);
#pragma GCC unroll 4
    for (int k = 1; k < N; ++k) c[k] = madd(k & 1 ? x[4] - x[0] : x[4] + x[0], both(r->power[k][0]), (k & 1 ? x[3] - x[1] : x[3] + x[1])*r->power[k][1]);
#pragma GCC unroll 5
    for (int k = 0; k < N; ++k) _mm256_storeu_pd(f->c[k], c[k]);
    _mm256_storeu_pd(f->middle, mid - first);
    /* the same bits on the two edges of a vertex */
    for (int k = 0; k < 2; ++k) {
        const double y[3] = {ends[3*k] - origin[0], ends[3*k + 1] - origin[1], ends[3*k + 2] - origin[2]};
        _mm256_storeu_pd(f->end[k], turned(y, axis));
    }
#define SQUARE(k) (c[k][0]*c[k][0] + c[k][1]*c[k][1])
    f->over = 1/SQUARE(1);
    const double c3 = SQUARE(3), c4 = 36*SQUARE(4), cubic = 2*f->over*(SQUARE(2) + 9*c3 + c4) + sqrt(2*f->over*(c3 + c4));
#undef SQUARE
    f->cubic2 = cubic*cubic;
}

/* What the edges add to a target: the product of the ends' gamma(-1) conj(gamma(1)), whose angle is the sum of the
 * edges' phases up to turns, minus the rest, and an estimate of that sum. A phase is minus the turn of gamma. */
typedef struct { double p[2], total, estimate; } target_sum;

/* p w + c */
INLINE void horner(v4 r, v4 i, v4 *pr, v4 *pi, v4 cr, v4 ci)
{
    const v4 next = madd(*pr, r, nmadd(*pi, i, cr));
    *pi = madd(*pr, i, madd(*pi, r, ci)); *pr = next;
}
/* A step of order three on gamma(t) = c1 t + .. + c4 t^4 - (x + iy) at w = wr + i wi: w + s - s^2 gamma''/(2 gamma')
 * with Newton's s = -gamma/gamma'. Returns |s|^2. */
INLINE v4 root_step(const v4 (*c)[2], v4 x, v4 y, v4 *wr, v4 *wi)
{
    const v4 r = *wr, i = *wi;
    v4 fr = c[4][0], fi = c[4][1], dr = fr, di = fi, er = fr, ei = fi;      /* gamma, gamma', gamma''/2 */
    horner(r, i, &fr, &fi, c[3][0], c[3][1]); horner(r, i, &dr, &di, fr, fi); horner(r, i, &er, &ei, dr, di);
    horner(r, i, &fr, &fi, c[2][0], c[2][1]); horner(r, i, &dr, &di, fr, fi); horner(r, i, &er, &ei, dr, di);
    horner(r, i, &fr, &fi, c[1][0], c[1][1]); horner(r, i, &dr, &di, fr, fi);
    horner(r, i, &fr, &fi, -x, -y);
    const v4 inv = -1/madd(dr, dr, di*di), sr = madd(fr, dr, fi*di)*inv, si = nmadd(fr, di, fi*dr)*inv;
    const v4 gr = madd(er, dr, ei*di)*inv, gi = nmadd(er, di, ei*dr)*inv, ur = nmadd(si, gi, sr*gr), ui = madd(sr, gi, si*gr);
    *wr = r + madd(sr, ur, nmadd(si, ui, sr)); *wi = i + madd(sr, ui, madd(si, ur, si));
    return madd(sr, sr, si*si);
}

/* int t^k/R dt, k = 0:3, from the weights u of 1/R over R at the nodes +-t[4], +-t[3] and 0. */
INLINE void store_powers(const v4 *u, const double *t, double unit, double *moments, int64_t stride, const int64_t *id)
{
    const v4 s0 = u[4] + u[0], s1 = u[3] + u[1], d0 = u[4] - u[0], d1 = u[3] - u[1];
    const double a = t[4], b = t[3];
    v4 m0 = (s0 + s1 + u[2])*unit, m1 = madd(d0, both(a), d1*b)*unit;
    v4 m2 = madd(s0, both(a*a), s1*(b*b))*unit, m3 = madd(d0, both(a*a*a), d1*(b*b*b))*unit;
    transpose(&m0, &m1, &m2, &m3);
    _mm256_storeu_pd(moments + stride*id[0], m0); _mm256_storeu_pd(moments + stride*id[1], m1);
    _mm256_storeu_pd(moments + stride*id[2], m2); _mm256_storeu_pd(moments + stride*id[3], m3);
}

/* The weights of four pairs. */
INLINE void load_weights(const double *w1, const int64_t *row, v4 *w)
{
    const double *a = w1 + N*row[0], *b = w1 + N*row[1], *c = w1 + N*row[2], *d = w1 + N*row[3];
    w[0] = _mm256_loadu_pd(a); w[1] = _mm256_loadu_pd(b); w[2] = _mm256_loadu_pd(c); w[3] = _mm256_loadu_pd(d);
    transpose(w, w + 1, w + 2, w + 3);
    w[4] = _mm256_setr_pd(a[4], b[4], c[4], d[4]);
}

/* The pairs of one edge with a root closer than CLOSE, where the pole of the plain sum and J cancel or a node is next
 * to the root: gamma = (t-w) Q, the rest is
 *   sum w1 (a/R) Im(Q'/Q) + Im[sum lambda (P(t)-P(w))/(t-w) + P(w) J],  P = a H,
 * with the divided differences of a and H apart. Overwrites rest and estimate of the pairs k(4). */
static __attribute__((noinline)) void close_pairs(const edge_frame *f, const rule *r, const double *t, const double *wgl, const int64_t *k,
        const double *const x[3], const double *const z[2], const double *const w[2], const double *const J[2], const double *w1, const int64_t *row,
        const int64_t *id, const double *const frame[2], double unit, double *moments, int64_t stride, double *rest, double *estimate)
{
    const v4 zero = both(0), xa = four(x[2], k), za = four(z[0], k), zb = four(z[1], k), wa = four(w[0], k), wb = four(w[1], k);
    const v4 xp = four(x[0], k), xq = four(x[1], k), jr = four(J[0], k), ji = four(J[1], k);
    const int64_t rows[4] = {row[k[0]], row[k[1]], row[k[2]], row[k[3]]}, ids[4] = {id[k[0]], id[k[1]], id[k[2]], id[k[3]]};
    v4 weight[N], Qr[N - 1], Qi[N - 1], Ar[N - 1], Ai[N - 1], H[N], gr[N], gi[N], br[N], bi[N], lambda[N], u[N];
    load_weights(w1, rows, weight);
    /* Q and (a(t)-a(w))/(t-w) by synthetic division */
    Qr[N - 2] = both(f->c[N - 1][0]); Qi[N - 2] = both(f->c[N - 1][1]); Ar[N - 2] = both(f->c[N - 1][2]); Ai[N - 2] = zero;
    for (int i = N - 3; i >= 0; --i) {
        Qr[i] = madd(Qr[i + 1], wa, nmadd(Qi[i + 1], wb, both(f->c[i + 1][0])));
        Qi[i] = madd(Qr[i + 1], wb, madd(Qi[i + 1], wa, both(f->c[i + 1][1])));
        Ar[i] = madd(Ar[i + 1], wa, nmadd(Ai[i + 1], wb, both(f->c[i + 1][2])));
        Ai[i] = madd(Ar[i + 1], wb, Ai[i + 1]*wa);
    }
    const v4 ar = madd(Ar[0], wa, nmadd(Ai[0], wb, -xa)), ai = madd(Ar[0], wb, Ai[0]*wa);
    v4 sum = zero, h = zero, dr = zero, di = zero, nr = zero, ni = zero;
    for (int i = 0; i < N; ++i) {
        const v4 X = f->x[i][0] - xp, Y = f->x[i][1] - xq, a = f->x[i][2] - xa, s1 = t[i] - za, s2 = t[i] - wa;
        /* a target on the node counts as 1e-13 away, as its root does */
        const v4 least = both(1e-26*(f->d[i][0]*f->d[i][0] + f->d[i][1]*f->d[i][1]));
        const v4 R = _mm256_sqrt_pd(_mm256_max_pd(madd(X, X, madd(Y, Y, a*a)), least)), d1 = _mm256_sqrt_pd(madd(s1, s1, zb*zb));
        const v4 g = 1/madd(s2, s2, wb*wb);
        v4 vr = Qr[N - 2], vi = Qi[N - 2], er = zero, ei = zero;
        for (int l = N - 3; l >= 0; --l) {
            er = madd(er, both(t[i]), vr); ei = madd(ei, both(t[i]), vi);
            vr = madd(vr, both(t[i]), Qr[l]); vi = madd(vi, both(t[i]), Qi[l]);
        }
        const v4 hh = nmadd(er, vi, ei*vr)/madd(vr, vr, vi*vi);
        h = madd(hh, both(wgl[i]), h);
        u[i] = weight[i]/R; H[i] = d1/R; lambda[i] = weight[i]/d1;
        sum = madd(u[i]*a, hh, sum);
        gr[i] = s2*g; gi[i] = wb*g; br[i] = gr[i]*r->beta[i]; bi[i] = gi[i]*r->beta[i];
        dr = dr + br[i]; di = di + bi[i]; nr = madd(br[i], H[i], nr); ni = madd(bi[i], H[i], ni);
    }
    if (moments) store_powers(u, t, unit, moments, stride, ids);
    /* H(w), P(w), and a(w) over the sum of b */
    const v4 over = 1/madd(dr, dr, di*di), Hr = madd(nr, dr, ni*di)*over, Hi = nmadd(nr, di, ni*dr)*over;
    const v4 Pr = nmadd(ai, Hi, ar*Hr), Pi = madd(ar, Hi, ai*Hr), cr = madd(ar, dr, ai*di)*over, ci = nmadd(ar, di, ai*dr)*over;
    for (int i = 0; i < N; ++i) {
        v4 sr = zero, si = zero, slope = Ai[N - 2];
        for (int l = 0; l < N; ++l) if (l != i) { const v4 d = H[i] - H[l]; sr = madd(br[l], d, sr); si = madd(bi[l], d, si); }
        for (int l = N - 3; l >= 0; --l) slope = madd(slope, both(t[i]), Ai[l]);
        const v4 er = nmadd(ci, gi[i], cr*gr[i]), ei = madd(cr, gi[i], ci*gr[i]);
        sum = madd(lambda[i], madd(slope, H[i], madd(er, si, ei*sr)), sum);
    }
    sum = madd(Pr, ji, madd(Pi, jr, sum));
    const v4 arc = angle(-2*wb, madd(wa - 1, wa + 1, wb*wb));
    for (int l = 0; l < 4; ++l) {
        double p = wa[l], turn = 0;
        if (fabs(fabs(p) - 1) + fabs(wb[l]) < 1e-4) {
            /* Right above or below a vertex the root holds nothing but rounding at its two edges, and their phases do
             * not add up. The root counted from the end minus the target, the same bits on both, gives phases that
             * do. The rest holds the rounded phase too, as a/R is -1 or 1 there. */
            const int side = p > 0;
            const double s = side ? 1 : -1;
            const double _Complex g1 = __builtin_complex(f->c[1][0], f->c[1][1]), g2 = __builtin_complex(f->c[2][0], f->c[2][1]);
            const double _Complex g3 = __builtin_complex(f->c[3][0], f->c[3][1]), g4 = __builtin_complex(f->c[4][0], f->c[4][1]);
            const double _Complex c1 = g1 + 3*g3 + s*(2*g2 + 4*g4), c2 = g2 + 6*g4 + s*3*g3, c3 = g3 + s*4*g4;
            double _Complex c0 = __builtin_complex(f->end[side][0] - frame[0][ids[l]], f->end[side][1] - frame[1][ids[l]]);
            if (c0 == 0) c0 = __builtin_complex(3e-30, 4e-30);
            double _Complex o = -c0/c1;
            for (int i = 0; i < 2; ++i) o -= (c0 + o*(c1 + o*(c2 + o*c3)))/(c1 + o*(2*c2 + o*3*c3));
            turn = atan2(-2*cimag(o), creal(o)*(creal(o) + 2*s) + cimag(o)*cimag(o)) - arc[l];
        }
        rest[k[l]] = sum[l] - (ar[l] > 0 ? turn : -turn);
        estimate[k[l]] = arc[l] - h[l] + turn;
    }
}

/* The pairs of one edge with rfc 4: the targets id(count), padded to fours, in the frame from the patch's first node,
 * their roots seed(row) and weights w1(:,row). Returns 0 if a projected root does not converge. */
static int swap_edge(int64_t count, const int64_t *id, const int64_t *row, const double *const frame[3], const double (*at)[BLOCK + 4],
                     const edge_frame *f, const rule *r, const double _Complex *seed, const double *t, const double *wgl, const double *w1, double unit, double *moments,
                     int64_t stride, target_sum *sums)
{
    const int64_t nv = (count + 3)/4;
    v4 x[3][MOST], z[2][MOST], w[2][MOST], J[2][MOST], rest[MOST], estimate[MOST], c[N][2];
    for (int k = 0; k < N; ++k) for (int i = 0; i < 2; ++i) c[k][i] = both(f->c[k][i]);
    /* The projected root w, gamma(w) = 0, from the distance root z = a + ib. On a straight edge b^2 is (Im w)^2 plus the
     * square of the height, which is taken off for the start: from z itself, far above a bent edge, the steps can end at
     * another root of gamma. Im w > 0 for a target inside the projected edge. */
    const v4 turn2 = both(f->c[2][1]*f->c[1][0] - f->c[2][0]*f->c[1][1]);
    for (int64_t v = 0; v < nv; ++v) {
        const int64_t *j = id + 4*v, *l = row + 4*v;
#pragma GCC unroll 3
        for (int i = 0; i < 3; ++i) x[i][v] = four(at[i], j);
        const v4 z0 = _mm256_setr_m128d(_mm_loadu_pd((const double *)(seed + l[0])), _mm_loadu_pd((const double *)(seed + l[2])));
        const v4 z1 = _mm256_setr_m128d(_mm_loadu_pd((const double *)(seed + l[1])), _mm_loadu_pd((const double *)(seed + l[3])));
        z[0][v] = _mm256_unpacklo_pd(z0, z1); z[1][v] = _mm256_unpackhi_pd(z0, z1);
        const v4 a = z[0][v], b = z[1][v];
        v4 height = both(f->c[4][2]);
#pragma GCC unroll 4
        for (int k = 3; k >= 0; --k) height = madd(height, a, k ? both(f->c[k][2]) : -x[2][v]);
        w[0][v] = a;
        w[1][v] = _mm256_or_pd(_mm256_sqrt_pd(_mm256_max_pd(nmadd(height*height, both(f->over), b*b), both(0))),
                               sign(nmadd(a*a, turn2, nmadd(x[0][v], c[1][1], x[1][v]*c[1][0]))));
    }
    /* An error of w counts by its ratio to Im w. One step is enough on all but strongly bent edges. */
    for (int it = 0;; ++it) {
        v4 open = both(0);
        for (int64_t v = 0; v < nv; ++v) {
            const v4 s2 = root_step((const v4 (*)[2])c, x[0][v], x[1][v], &w[0][v], &w[1][v]);
            const v4 left = _mm256_and_pd(_mm256_cmp_pd(f->cubic2*(s2*s2*s2), 1e-18*(w[1][v]*w[1][v]), _CMP_NLE_UQ), _mm256_cmp_pd(s2, both(1e-20), _CMP_NLE_UQ));
            open = _mm256_or_pd(open, left);
        }
        if (!_mm256_movemask_pd(open)) break;
        if (it == 12) return 0;
    }

    /* With S = sum lambda/(t-w) the rest is sum w1 (a/R) Im(gamma'/gamma) + Im[(J-S) P(w)]. The close pairs follow below. */
    const double ta = t[4]*t[4], tb = t[3]*t[3];
    v4 near = both(0);
    for (int64_t v = 0; v < nv; ++v) {
        /* right above a straight edge both sides give the same angle */
        w[1][v] = _mm256_or_pd(_mm256_max_pd(size(w[1][v]), both(1e-15)), sign(w[1][v]));
        near = _mm256_or_pd(near, _mm256_min_pd(size(w[1][v]), z[1][v]) - CLOSE);
        dual_moment(z[0][v], z[1][v], w[0][v], w[1][v], &J[0][v], &J[1][v]);
    }
    for (int64_t v = 0; v < nv; ++v) {
        const v4 xp = x[0][v], xq = x[1][v], xa = x[2][v], za = z[0][v], zb2 = z[1][v]*z[1][v], wa = w[0][v], wb = w[1][v], wb2 = wb*wb;
        v4 weight[N], u[N], sum = both(0), h = sum, Hr = sum, Hi = sum, Sr = sum, Si = sum;
        load_weights(w1, row + 4*v, weight);
#pragma GCC unroll 5
        for (int k = 0; k < N; ++k) {
            const v4 X = f->x[k][0] - xp, Y = f->x[k][1] - xq, a = f->x[k][2] - xa, s1 = t[k] - za, s2 = t[k] - wa;
            const v4 plane = madd(X, X, Y*Y), d2 = madd(s1, s1, zb2), q2 = madd(s2, s2, wb2);
            v4 iR, id1;
            inverse_sqrt(madd(a, a, plane), d2, &iR, &id1);
            const v4 inv = 1/(plane*q2), g = plane*inv;
            const v4 slope = nmadd(Y, both(f->d[k][0]), X*f->d[k][1])*(q2*inv), gr = s2*g, gi = wb*g;
            const v4 lambda = weight[k]*id1, H = (d2*id1)*(iR*r->beta[k]);
            u[k] = weight[k]*iR;
            sum = madd(u[k]*a, slope, sum);
            /* the estimate of the phase takes the rule of the middle node */
            if (k == N/2) h = 2*(slope - gi);
            Sr = madd(lambda, gr, Sr); Si = madd(lambda, gi, Si);
            Hr = madd(H, gr, Hr); Hi = madd(H, gi, Hi);
        }
        if (moments) store_powers(u, t, unit, moments, stride, id + 4*v);
        /* H(w) = -l(w) (Hr + i Hi) with l(w) = w (w^2 - ta) (w^2 - tb), and a(w) by division with t^2 - 2 wa t + |w|^2 */
        const v4 n2 = madd(wa, wa, wb2), a2 = wa + wa, vr = nmadd(wb, wb, wa*wa), vi = a2*wb, m0 = vr - ta, m1 = vr - tb;
        const v4 l0 = nmadd(vi, vi, m0*m1), l1 = vi*(m0 + m1), lr = nmadd(wb, l1, wa*l0), li = madd(wa, l1, wb*l0);
        const v4 gr = nmadd(lr, Hr, li*Hi), gi = -madd(lr, Hi, li*Hr);
        const v4 c4 = both(f->c[4][2]), q1 = madd(a2, c4, both(f->c[3][2])), q0 = madd(a2, q1, nmadd(n2, c4, both(f->c[2][2])));
        const v4 q = madd(a2, q0, nmadd(n2, q1, both(f->c[1][2]))), ar = madd(wa, q, nmadd(n2, q0, -xa)), ai = wb*q;
        const v4 Pr = nmadd(ai, gi, ar*gr), Pi = madd(ar, gi, ai*gr);
        rest[v] = madd(J[0][v] - Sr, Pi, madd(J[1][v] - Si, Pr, sum));
        /* The phase is atan2(-2 Im w, |w|^2-1) - int Im(Q'/Q). An estimate is enough, to 4e-3. */
        const v4 cx = n2 - 1, cy = -2*wb, ax = size(cx), ay = size(cy), low = _mm256_min_pd(ax, ay)/_mm256_max_pd(_mm256_max_pd(ax, ay), both(DBL_MIN));
        v4 arc = low*nmadd(both(0.273), low, both(0.78539816339744830962 + 0.273));
        arc = pick(ax - ay, 1.57079632679489661923 - arc, arc);
        arc = pick(cx, 3.14159265358979323846 - arc, arc);
        estimate[v] = _mm256_or_pd(arc, sign(cy)) - h;
    }
    if (_mm256_movemask_pd(near)) {
        const double *zr = (const double *)z[0], *zi = (const double *)z[1], *wi = (const double *)w[1];
        const double *const xs[3] = {(const double *)x[0], (const double *)x[1], (const double *)x[2]}, *const zs[2] = {zr, zi};
        const double *const ws[2] = {(const double *)w[0], wi}, *const Js[2] = {(const double *)J[0], (const double *)J[1]};
        int64_t list[BLOCK + 4], n = 0;
        for (int64_t k = 0; k < count; ++k) { list[n] = k; n += fabs(wi[k]) < CLOSE || zi[k] < CLOSE; }
        for (int64_t k = n; k & 3; ++k) list[k] = list[n - 1];
        for (int64_t k = 0; k < n; k += 4)
            close_pairs(f, r, t, wgl, list + k, xs, zs, ws, Js, w1, row, id, frame, unit, moments, stride, (double *)rest, (double *)estimate);
        for (int64_t k = count; k < 4*nv; ++k) { ((double *)rest)[k] = ((double *)rest)[count - 1]; ((double *)estimate)[k] = ((double *)estimate)[count - 1]; }
    }
    /* A target right on the axis of a vertex: any direction, the same on both edges. */
    for (int64_t v = 0; v < nv; ++v) {
        const int64_t *j = id + 4*v;
        const v4 xp = four(frame[0], j), xq = four(frame[1], j), zero = both(0);
        v4 g[2][2], s[4];
#pragma GCC unroll 2
        for (int k = 0; k < 2; ++k) {
            const v4 a = f->end[k][0] - xp, b = f->end[k][1] - xq, on = _mm256_cmp_pd(madd(a, a, b*b), zero, _CMP_EQ_OQ);
            g[k][0] = _mm256_blendv_pd(a, both(3e-30), on); g[k][1] = _mm256_blendv_pd(b, both(4e-30), on);
        }
        const v4 pr = madd(g[1][0], g[0][0], g[1][1]*g[0][1])*f->over, pi = nmadd(g[1][1], g[0][0], g[1][0]*g[0][1])*f->over;
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) s[i] = _mm256_loadu_pd(sums[j[i]].p);
        transpose(s, s + 1, s + 2, s + 3);
        const v4 re = nmadd(s[1], pi, s[0]*pr);
        s[1] = madd(s[0], pi, s[1]*pr); s[0] = re; s[2] = s[2] - rest[v]; s[3] = s[3] + estimate[v];
        transpose(s, s + 1, s + 2, s + 3);
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) _mm256_storeu_pd(sums[j[i]].p, s[i]);
    }
    return 1;
}

/* Four t > 0 of a level: t, t^2, 3 t^2, 2 t^2, 2 w t and w t^k, k = 0:7. */
typedef struct { v4 t, t2, t3, t4, wt2, w[8]; } level_eight;
/* The nodes -t (0) and t (1) of an edge there: x, |x|^2, w dx/dt as dX and dY, and own = Y dX - X dY. */
typedef struct { v4 x[3], norm, dX, dY, own; } node_four;
/* the targets from the middle node: X, Y, Z, |x|^2, -2X, -2Y, -2Z */
enum { OWN = 3, TWICE = 4, PLACES = 7 };

/* The sums of the entries of four vectors. */
INLINE v4 sums_of(v4 a, v4 b, v4 c, v4 d)
{
    const v4 ab = _mm256_hadd_pd(a, b), cd = _mm256_hadd_pd(c, d);
    return _mm256_permute2f128_pd(ab, cd, 0x21) + _mm256_blend_pd(ab, cd, 12);
}

/* The targets of one level: the angle's sum of (X Y' - Y X')/(R (R-Z)), and int t^k/R dt, k = 0:3, from the same R,
 * with depth 1 also int t^k/R^3 dt and with depth 2 int t^k/R^5 dt, k = 0:more-1. */
INLINE void level(const int depth, const int more, int64_t eights, int64_t count, const int64_t *ids, const node_four (*node)[2], const level_eight *rule,
                  const double (*at)[BLOCK + 4], double unit, double *moments, int64_t stride, target_sum *sums)
{
    /* in passes, as the roots take long to arrive */
    v4 square[count*eights][2], inverse[count*eights][2];
    for (int64_t i = 0, p = 0; i < count; ++i) {
        const int64_t j = ids[i];
        const v4 own = both(at[OWN][j]), X2 = both(at[TWICE][j]), Y2 = both(at[TWICE + 1][j]), Z2 = both(at[TWICE + 2][j]);
        for (int64_t k = 0; k < eights; ++k, ++p)
#pragma GCC unroll 2
            for (int m = 0; m < 2; ++m) {
                const node_four *s = node[k] + m;
                square[p][m] = madd(X2, s->x[0], madd(Y2, s->x[1], madd(Z2, s->x[2], own + s->norm)));
            }
    }
    for (int64_t p = 0; p < count*eights; ++p) inverse_sqrt(square[p][0], square[p][1], inverse[p], inverse[p] + 1);
    for (int64_t i = 0, p = 0; i < count; ++i) {
        const int64_t j = ids[i];
        const v4 X = both(at[0][j]), Y = both(at[1][j]), Z = both(at[2][j]);
        v4 sum = both(0), low[4] = {sum, sum, sum, sum}, high[2][8];
#pragma GCC unroll 2
        for (int d = 0; d < depth; ++d)
#pragma GCC unroll 8
            for (int l = 0; l < more; ++l) high[d][l] = both(0);
        for (int64_t k = 0; k < eights; ++k, ++p) {
            const node_four *s = node[k];
            const v4 *w = rule[k].w;
            v4 o[2] = {inverse[p][0], inverse[p][1]};
#pragma GCC unroll 2
            for (int m = 0; m < 2; ++m)
                sum = madd(madd(X, s[m].dY, nmadd(Y, s[m].dX, s[m].own)), o[m]/(square[p][m]*o[m] - s[m].x[2] + Z), sum);
            const v4 even = o[1] + o[0], odd = o[1] - o[0], q0 = o[0]*o[0], q1 = o[1]*o[1];
#pragma GCC unroll 4
            for (int l = 0; l < 4; ++l) low[l] = madd(l & 1 ? odd : even, w[l], low[l]);
#pragma GCC unroll 2
            for (int d = 0; d < depth; ++d) {
                o[0] = o[0]*q0; o[1] = o[1]*q1;
                const v4 e = o[1] + o[0], f = o[1] - o[0];
#pragma GCC unroll 8
                for (int l = 0; l < more; ++l) high[d][l] = madd(l & 1 ? f : e, w[l], high[d][l]);
            }
        }
        const __m128d half = _mm_add_pd(_mm256_castpd256_pd128(sum), _mm256_extractf128_pd(sum, 1));
        sums[j].total += half[0] + half[1];
        double *u = moments + stride*j, power = unit;
        _mm256_storeu_pd(u, sums_of(low[0], low[1], low[2], low[3])*unit);
#pragma GCC unroll 2
        for (int d = 0; d < depth; ++d) {
            const v4 *g = high[d];
            power *= unit*unit;
            _mm256_storeu_pd(u + 4 + more*d, sums_of(g[0], g[1], g[2], g[3])*power);
            const v4 last = sums_of(g[4], g[5], g[more - 2], g[more - 1])*power;
            if (more == 8) _mm256_storeu_pd(u + 8 + more*d, last);
            else _mm_storeu_pd(u + 8 + more*d, _mm256_castpd256_pd128(last));
        }
    }
}

/* The rules of the four levels. Where nq/4 is odd, zero weights fill the last eight nodes. */
static void level_rules(const int64_t *nq, const double *uniform, level_eight *rule)
{
    for (int l = 0; l < 4; uniform += 18*(nq[l]/4), ++l)
        for (int64_t k = 0; k < nq[l]/4; k += 2, ++rule) {
            const int whole = k + 1 < nq[l]/4;
            const double *a = uniform + 18*k, *b = whole ? a + 18 : a;
            rule->t = _mm256_setr_pd(a[0], a[1], b[0], b[1]);
            rule->t2 = rule->t*rule->t; rule->t3 = 3*rule->t2; rule->t4 = 2*rule->t2;
#pragma GCC unroll 8
            for (int i = 0; i < 8; ++i) {
                const v4 w = _mm256_setr_m128d(_mm_loadu_pd(a + 2 + 2*i), _mm_loadu_pd(b + 2 + 2*i));
                rule->w[i] = whole ? w : _mm256_blend_pd(w, both(0), 12);
            }
            rule->wt2 = 2*rule->w[1];
        }
}

/* The pairs of one edge with rfc 0 to 3, on nq(rfc+1) nodes. */
static void level_edge(const int64_t *count, const int64_t (*ids)[BLOCK + 4], const double (*at)[BLOCK + 4], const edge_frame *f, const int64_t *nq,
                       const level_eight *rule, int64_t nm, double unit, double *moments, int64_t stride, target_sum *sums)
{
    for (int l = 0; l < 4; rule += (nq[l] + 4)/8, ++l) {
        const int64_t eights = (nq[l] + 4)/8;
        if (!count[l]) continue;
        node_four node[eights][2];
        for (int64_t k = 0; k < eights; ++k) {
            const level_eight *q = rule + k;
            node_four *s = node[k];
            const v4 t2 = q->t2;
#pragma GCC unroll 3
            for (int i = 0; i < 3; ++i) {
                const v4 even = t2*madd(t2, both(f->c[4][i]), both(f->c[2][i])), odd = q->t*madd(t2, both(f->c[3][i]), both(f->c[1][i]));
                s[0].x[i] = even - odd; s[1].x[i] = even + odd;
            }
            const v4 px = q->w[0]*madd(q->t3, both(f->c[3][0]), both(f->c[1][0])), qx = q->wt2*madd(q->t4, both(f->c[4][0]), both(f->c[2][0]));
            const v4 py = q->w[0]*madd(q->t3, both(f->c[3][1]), both(f->c[1][1])), qy = q->wt2*madd(q->t4, both(f->c[4][1]), both(f->c[2][1]));
            s[0].dX = px - qx; s[1].dX = px + qx; s[0].dY = py - qy; s[1].dY = py + qy;
#pragma GCC unroll 2
            for (int m = 0; m < 2; ++m) {
                const v4 *x = s[m].x;
                s[m].norm = madd(x[0], x[0], madd(x[1], x[1], x[2]*x[2]));
                s[m].own = nmadd(x[0], s[m].dY, x[1]*s[m].dX);
            }
        }
#define LEVEL(depth, more) level(depth, more, eights, count[l], ids[l], (const node_four (*)[2])node, rule, at, unit, moments, stride, sums)
        if (nm == 4) LEVEL(0, 0); else if (nm == 10) LEVEL(1, 6); else if (nm == 16) LEVEL(2, 6); else LEVEL(2, 8);
#undef LEVEL
    }
}

/* Adds the edge integrals to ias. The arguments and the result are those of the ARM kernel: the number of leading
 * targets that are done, m unless a root did not converge or a result is not finite. */
int64_t solidangle16_swap_gl5_r64(int64_t m, int64_t edges, const double *tx, const double *sx, const double *deriv, const double *ends,
        const int64_t *rfc, const double _Complex *seed, const double *e1, const double *e2, const double *qhat, const double *tgl,
        const double *wgl, const double *w1, const int64_t *nq, const double *uniform, int64_t nm, double scale, double *moments, double *ias)
{
    const v4 axis[3] = {_mm256_setr_pd(e1[0], e2[0], qhat[0], 0), _mm256_setr_pd(e1[1], e2[1], qhat[1], 0), _mm256_setr_pd(e1[2], e2[2], qhat[2], 0)};
    const double a2 = tgl[0]*tgl[0], b2 = tgl[1]*tgl[1], unit = 1/scale;
    const double outer = 1/(2*a2*(a2 - b2)), inner = 1/(2*b2*(b2 - a2)), a = tgl[4], b = tgl[3];
    const rule r = {{outer, inner, 1/(a2*b2), inner, outer}, {{0, 0}, {-outer*a*b2, -inner*b*a2}, {-outer*b2, -inner*a2}, {outer*a, inner*b}, {outer, inner}}};
    /* With nq the pairs with rfc 4 alone have roots and weights, edge by edge. */
    const int packed = nq[0] > 0;
    edge_frame f[edges];
    level_eight levels[packed ? (nq[0] + nq[1] + nq[2] + nq[3])/8 + 4 : 1];
    if (packed) level_rules(nq, uniform, levels);
    /* next[e] is the place of the edge's next pair with rfc 4: past all pairs of the edges before, which one block goes through itself. */
    int64_t next[edges + 1];
    for (int64_t e = 0; e <= edges; ++e) next[e] = 0;
    if (packed && m > BLOCK) for (int64_t j = 0; j < m; ++j) for (int64_t e = 0; e < edges; ++e) next[e + 1] += rfc[edges*j + e] == 4;
    for (int64_t e = 0; e < edges; ++e) {
        next[e + 1] += next[e];
        edge_setup(sx + 3*N*e, sx, deriv + 3*N*e, ends + 6*e, axis, &r, f + e);
        if (!fits(1/f[e].over)) return 0;
    }
    for (int64_t j0 = 0; j0 < m; j0 += BLOCK) {
        const int64_t n = m - j0 < BLOCK ? m - j0 : BLOCK;
        double place[3][BLOCK + 4], at[PLACES][BLOCK + 4];
        target_sum sums[BLOCK + 4];
        v4 bad = both(0);
        const double *const frame[3] = {place[0], place[1], place[2]};
        for (int64_t j = 0; j < n; j += 4) {
            const double *y[4];
            for (int i = 0; i < 4; ++i) y[i] = tx + 3*(j0 + (j + i < n ? j + i : n - 1));
            const v4 d0 = _mm256_setr_pd(y[0][0], y[1][0], y[2][0], y[3][0]) - sx[0], d1 = _mm256_setr_pd(y[0][1], y[1][1], y[2][1], y[3][1]) - sx[1];
            const v4 d2 = _mm256_setr_pd(y[0][2], y[1][2], y[2][2], y[3][2]) - sx[2];
            for (int i = 0; i < 3; ++i) _mm256_storeu_pd(place[i] + j, madd(d0, both(axis[0][i]), madd(d1, both(axis[1][i]), d2*axis[2][i])));
        }
        for (int64_t j = 0; j < n + 3; ++j) sums[j] = (target_sum){{1, 0}, 0, 0};
        for (int64_t e = 0; e < edges; ++e) {
            int64_t ids[5][BLOCK + 4], row[BLOCK + 4], count[5] = {0};
            for (int64_t j = 0; j < n; ++j) { const int64_t l = rfc[edges*(j0 + j) + e]; ids[l][count[l]++] = j; }
            const int64_t swaps = count[4];
            for (int64_t j = 0; j < n; j += 4) {
                v4 square = both(0);
#pragma GCC unroll 3
                for (int i = 0; i < 3; ++i) {
                    const v4 y = _mm256_loadu_pd(place[i] + j) - f[e].middle[i];
                    _mm256_storeu_pd(at[i] + j, y); _mm256_storeu_pd(at[TWICE + i] + j, -2*y);
                    square = madd(y, y, square);
                }
                _mm256_storeu_pd(at[OWN] + j, square);
                bad = _mm256_or_pd(bad, _mm256_cmp_pd(square, both(1e30), _CMP_NLT_UQ));
            }
            double *powers = moments ? moments + nm*(edges*j0 + e) : 0;
            if (packed && swaps < n) level_edge(count, (const int64_t (*)[BLOCK + 4])ids, (const double (*)[BLOCK + 4])at, f + e, nq, levels, nm, unit, powers, nm*edges, sums);
            const int64_t first = next[e];
            next[e] += swaps;
            if (m <= BLOCK) next[e + 1] = next[e];
            if (!swaps) continue;
            for (int64_t k = swaps; k & 3; ++k) ids[4][k] = ids[4][swaps - 1];
            for (int64_t k = 0; k < swaps + 3; ++k) row[k] = packed ? first + (k < swaps ? k : swaps - 1) : edges*(j0 + ids[4][k < swaps ? k : swaps - 1]) + e;
            if (!swap_edge(swaps, ids[4], row, frame, (const double (*)[BLOCK + 4])at, f + e, &r, seed, tgl, wgl, w1, unit, powers, nm*edges, sums)) return j0;
        }
        double add[BLOCK + 4];
        for (int64_t j = 0; j < n; j += 4) {
            v4 p = _mm256_loadu_pd(sums[j].p), q = _mm256_loadu_pd(sums[j + 1].p), total = _mm256_loadu_pd(sums[j + 2].p), estimate = _mm256_loadu_pd(sums[j + 3].p);
            transpose(&p, &q, &total, &estimate);
            const v4 arg = angle(q, p), turns = _mm256_round_pd((estimate - arg)*(1/TWO_PI), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const v4 all = madd(turns, both(TWO_PI), arg) + total;
            _mm256_storeu_pd(add + j, all);
            bad = _mm256_or_pd(bad, _mm256_cmp_pd(all - all, both(0), _CMP_NEQ_UQ));
        }
        if (_mm256_movemask_pd(bad)) return j0;
        for (int64_t j = 0; j < n; ++j) ias[j0 + j] += add[j];
    }
    return m;
}
