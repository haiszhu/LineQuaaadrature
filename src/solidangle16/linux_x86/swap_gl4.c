/* The solid angle on order-4 edges, on 8 Gauss nodes, AVX2: the singularity
 * swap, and at the end of the file the levels of Gauss panels. The method, with
 * its formulas, is that of apple_arm64/swap_gl4.c. Up to sixteen targets go
 * together in the swap: an order-4 patch has 9 to 16 of these pairs on an edge.
 * In the levels eight nodes go together, four and their mirror images. */
#pragma GCC target("avx2,fma")
#include <complex.h>
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>

typedef __m256d v4;
enum { MOST = 4, N = 8, POWERS = 8, TWO = 2+2*POWERS, BLOCK = 256 };   /* vectors of a batch, W = 4, 2 or 1 of them; nodes */
#define INLINE static inline __attribute__((always_inline))
#define EACH _Pragma("GCC unroll 4") for (int w = 0; w < W; ++w)
INLINE v4 both(double a) { return _mm256_set1_pd(a); }
INLINE v4 size(v4 a) { return _mm256_andnot_pd(both(-0.0), a); }
INLINE v4 sign(v4 a) { return _mm256_and_pd(both(-0.0), a); }
/* a or b by the sign bit of m, and a with its sign changed by that bit */
INLINE v4 pick(v4 m, v4 a, v4 b) { return _mm256_blendv_pd(b, a, m); }
INLINE v4 flip(v4 a, v4 m) { return _mm256_xor_pd(a, sign(m)); }

/* a b + c and c - a b */
INLINE v4 madd(v4 a, v4 b, v4 c) { return _mm256_fmadd_pd(a, b, c); }
INLINE v4 nmadd(v4 a, v4 b, v4 c) { return _mm256_fnmadd_pd(a, b, c); }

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

/* atan2(y, x): atan(u) = u + u^3 A(u^2) for |u| <= tan(pi/8). */
INLINE v4 angle(v4 y, v4 x)
{
    static const double c[10] = {-0.33333333333333248, 0.19999999999898402, -0.14285714266095675, 0.11111109636473215,
                                 -0.090908525552000588, 0.076910551227061225, -0.066496133183949327, 0.05736329855276525,
                                 -0.044833270102766103, 0.022750422838032622};
    const v4 ax = size(x), ay = size(y), lo = _mm256_min_pd(ax, ay), hi = _mm256_max_pd(_mm256_max_pd(ax, ay), both(DBL_MIN));
    const v4 mid = hi*0.41421356237309504880 - lo;
    const v4 u = pick(mid, lo - hi, lo)/pick(mid, lo + hi, hi), z = u*u, z2 = z*z;
    v4 p = c[9]*z + c[8], q = c[7]*z + c[6];
    p = ((p*z2 + q)*z2 + (c[5]*z + c[4]))*z2 + (c[3]*z + c[2]);
    p = p*z2 + (c[1]*z + c[0]);
    v4 r = (u + u*(z*p)) + pick(mid, both(0.78539816339744830962), both(0));
    r = pick(ax - ay, 1.57079632679489661923 - r, r);
    r = pick(x, 3.14159265358979323846 - r, r);
    return _mm256_or_pd(size(r), sign(y));
}

/* The edge in the frame (a1, a2, qhat) from its first node: values y, powers
 * c, slopes dy of X and Y at the nodes, the ends, how far the polynomial misses
 * them, the square of the distance that is close to one, and a curvature bound. */
typedef struct { double s0[3], c[3][N], y[3][N], dy[2][N], end[2][3], gap[2][2], close, bow2, beta[N]; } edge_frame;

/* The levels need s0 and c alone. */
static void edge_setup(const double *sx, const double *ends, const double *const axis[3], const double *t,
                       const double *leg, int swap, edge_frame *f)
{
    v4 x[2][3];
    for (int i = 0; i < 3; ++i) {
        f->s0[i] = sx[i];
        for (int h = 0; h < 2; ++h) x[h][i] = _mm256_setr_pd(sx[12*h + i], sx[12*h + 3 + i], sx[12*h + 6 + i], sx[12*h + 9 + i]) - sx[i];
    }
    for (int k = 0; k < 3; ++k) {
        double l[N];
        v4 l0 = both(0), l1 = l0;
        for (int h = 0; h < 2; ++h) _mm256_storeu_pd(f->y[k] + 4*h, x[h][0]*axis[k][0] + x[h][1]*axis[k][1] + x[h][2]*axis[k][2]);
#pragma GCC unroll 8
        for (int j = 0; j < N; ++j) {
            l0 = l0 + _mm256_loadu_pd(leg + N*j)*f->y[k][j]; l1 = l1 + _mm256_loadu_pd(leg + N*j + 4)*f->y[k][j];
        }
        _mm256_storeu_pd(l, l0); _mm256_storeu_pd(l + 4, l1);
        double *const c = f->c[k];
        c[0] = l[0] - 0.5*l[2] + 0.375*l[4] - 0.3125*l[6];
        c[1] = l[1] - 1.5*l[3] + 1.875*l[5] - 2.1875*l[7];
        c[2] = 1.5*l[2] - 3.75*l[4] + 6.5625*l[6];
        c[3] = 2.5*l[3] - 8.75*l[5] + 19.6875*l[7];
        c[4] = 4.375*l[4] - 19.6875*l[6];
        c[5] = 7.875*l[5] - 43.3125*l[7];
        c[6] = 14.4375*l[6];
        c[7] = 26.8125*l[7];
    }
    if (!swap) return;
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 2; ++j) {
            f->end[j][k] = 0;
            for (int i = 0; i < 3; ++i) f->end[j][k] += axis[k][i]*(ends[3*j + i] - sx[i]);
        }
        if (k == 2) break;
        const double *const c = f->c[k];
        const double even = c[0] + c[2] + c[4] + c[6], odd = c[1] + c[3] + c[5] + c[7];
        f->gap[0][k] = (even - odd) - f->end[0][k]; f->gap[1][k] = (even + odd) - f->end[1][k];
        double d[N];
        for (int j = 0; j < N; ++j) d[j] = 7*c[7];
        for (int i = 6; i > 0; --i) for (int j = 0; j < N; ++j) d[j] = d[j]*t[j] + i*c[i];
        for (int j = 0; j < N; ++j) f->dy[k][j] = d[j];
    }
    f->close = 1e-8*(f->c[0][1]*f->c[0][1] + f->c[1][1]*f->c[1][1]);
    for (int j = 0; j < 2; ++j) f->close += 1e4*(f->gap[j][0]*f->gap[j][0] + f->gap[j][1]*f->gap[j][1]);
    double bow = 0;
    for (int k = 2; k < N; ++k) bow += 0.25*k*k*(k - 1)*(k - 1)*(f->c[0][k]*f->c[0][k] + f->c[1][k]*f->c[1][k]);
    f->bow2 = 6*bow/(f->c[0][1]*f->c[0][1] + f->c[1][1]*f->c[1][1]);
}

/* A polynomial of degree 7 at wr + i wi by division with t^2 - 2 wr t + |w|^2,
 * f0 + i f1 = q1 w + (c0 - |w|^2 q2), for all targets. With d0 + i d1 also
 * its derivative. */
INLINE void divide(const int W, const double *c, const v4 *c0, const v4 *wr, const v4 *wi, v4 *f0, v4 *f1, v4 *d0, v4 *d1)
{
    v4 a2[MOST], p[MOST], q1[MOST], q2[MOST], e1[MOST], e2[MOST];
    EACH {
        const v4 c7 = both(c[7]);
        a2[w] = wr[w] + wr[w];
        p[w] = wr[w]*wr[w] + wi[w]*wi[w];
        q2[w] = c[6] + a2[w]*c7;
        q1[w] = (c[5] - p[w]*c7) + a2[w]*q2[w];
        e2[w] = c7;
        e1[w] = q2[w] + a2[w]*c7;
    }
#pragma GCC unroll 4
    for (int i = 4; i > 0; --i) {
        const v4 ci = both(c[i]);
        EACH {
            const v4 q = (ci - p[w]*q2[w]) + a2[w]*q1[w], e = (q1[w] - p[w]*e2[w]) + a2[w]*e1[w];
            q2[w] = q1[w]; q1[w] = q;
            if (d0) { e2[w] = e1[w]; e1[w] = e; }
        }
    }
    EACH { f0[w] = (c0[w] - p[w]*q2[w]) + wr[w]*q1[w]; f1[w] = wi[w]*q1[w]; }
    if (!d0) return;
    EACH { d0[w] = q1[w] - 2*((wi[w]*wi[w])*e2[w]); d1[w] = 2*(wi[w]*(e1[w] - wr[w]*e2[w])); }
}

/* One Newton step sr + i si on gamma; tr - i ti is then -1/gamma'. */
INLINE void newton(const int W, const edge_frame *f, const v4 (*c0)[MOST], v4 *wr, v4 *wi, v4 *tr, v4 *ti, v4 *sr, v4 *si)
{
    v4 u[2][MOST], v[2][MOST], du[2][MOST], dv[2][MOST];
    divide(W, f->c[0], c0[0], wr, wi, u[0], u[1], du[0], du[1]);
    divide(W, f->c[1], c0[1], wr, wi, v[0], v[1], dv[0], dv[1]);
    EACH {
        const v4 t0 = du[0][w] - dv[1][w], t1 = du[1][w] + dv[0][w], id = -1/(t0*t0 + t1*t1);
        const v4 g0 = u[0][w] - v[1][w], g1 = u[1][w] + v[0][w];
        tr[w] = t0*id; ti[w] = t1*id;
        sr[w] = g0*tr[w] + g1*ti[w]; si[w] = g1*tr[w] - g0*ti[w];
        wr[w] = wr[w] + sr[w]; wi[w] = wi[w] + si[w];
    }
}

/* The projected roots wr + i wi of the edge for targets x in the frame and
 * distance roots a + i b, as in the ARM kernel. Returns 0 if a target does not
 * converge. */
INLINE int projected(const int W, const edge_frame *f, const v4 (*x)[MOST], const v4 *a, const v4 *b, v4 *wr, v4 *wi)
{
    const double h0 = f->end[1][0] - f->end[0][0], h1 = f->end[1][1] - f->end[0][1];
    v4 c0[2][MOST], tr[MOST], ti[MOST], sr[MOST], si[MOST], d2[MOST], u[2][MOST], v[2][MOST];
    const v4 (*z)[MOST] = (const v4 (*)[MOST])c0;
    EACH {
        c0[0][w] = f->c[0][0] - x[0][w]; c0[1][w] = f->c[1][0] - x[1][w];
        wr[w] = a[w]; wi[w] = flip(b[w], h0*(x[1][w] - f->end[0][1]) - h1*(x[0][w] - f->end[0][0]));
    }
    for (int it = 0; it < 12; ++it) {
        newton(W, f, z, wr, wi, tr, ti, sr, si);
        EACH d2[w] = sr[w]*sr[w] + si[w]*si[w];
        for (int more = 0; more < 3; ++more) {
            divide(W, f->c[0], z[0], wr, wi, u[0], u[1], 0, 0);
            divide(W, f->c[1], z[1], wr, wi, v[0], v[1], 0, 0);
            v4 open = both(0);
            EACH {
                const v4 g0 = u[0][w] - v[1][w], g1 = u[1][w] + v[0][w];
                v4 dr = g0*tr[w] + g1*ti[w], di = g1*tr[w] - g0*ti[w], order = d2[w];
                const v4 now = dr*dr + di*di;
                /* the error left, 2 bow |d| times |s|^2 for the first d, where d is
                 * below s/4, and else |s|, against 1e-12 |Im w| */
                if (!more) {
                    const v4 pr = sr[w] - 2*dr, pi = si[w] - 2*di, inv = 1/(pr*pr + pi*pi);
                    const v4 ok = _mm256_cmp_pd(16*now, d2[w], _CMP_LT_OQ);
                    const v4 qr = (sr[w]*pr + si[w]*pi)*inv, qi = (si[w]*pr - sr[w]*pi)*inv;
                    const v4 er = dr*qr - di*qi, ei = dr*qi + di*qr;
                    dr = pick(ok, er, dr); di = pick(ok, ei, di);
                    order = pick(ok, order*order, order);
                }
                wr[w] = wr[w] + dr; wi[w] = wi[w] + di;
                open = _mm256_or_pd(open, _mm256_cmp_pd(4*f->bow2*(order*now), 1e-24*(wi[w]*wi[w]) + 1e-60, _CMP_NLE_UQ));
                open = _mm256_or_pd(open, _mm256_cmp_pd(wr[w]*wr[w] + wi[w]*wi[w], both(1e4), _CMP_NLE_UQ));    /* run away */
            }
            if (!_mm256_movemask_pd(open)) return 1;
        }
    }
    return 0;
}

/* (pr + i pi) times (fr + i fi), and in n the turns by which the sum of the
 * two angles leaves (-pi, pi]. */
INLINE void turn(v4 *pr, v4 *pi, v4 fr, v4 fi, v4 *n)
{
    const v4 r = *pr*fr - *pi*fi, i = *pr*fi + *pi*fr, one = both(1), zero = both(0);
    const v4 up = _mm256_andnot_pd(_mm256_or_pd(*pi, fi), i), down = _mm256_andnot_pd(i, _mm256_and_pd(*pi, fi));
    *n = *n + (pick(up, one, zero) - pick(down, one, zero));
    *pr = r; *pi = i;
}

/* The sums over the nodes, with D = |t-z|, rho = |gamma|^2, G = Z H, H = D/R and w1 = D lambda: lambda G Im(gamma'/gamma), lambda/(t-w),
 * and beta H/(t-w), which is H at w up to the nodal polynomial. v are the weights w1/R of 1/R. */
INLINE void node_sums(const int W, const edge_frame *f, const int64_t *row, const v4 (*x)[MOST], const v4 *a, const v4 *b, const v4 *wr,
                      const v4 *wi2, const double *t, const double *w1, v4 (*sum)[MOST], v4 (*v)[MOST])
{
    EACH {
        const double *y[4] = {w1 + N*row[4*w], w1 + N*row[4*w + 1], w1 + N*row[4*w + 2], w1 + N*row[4*w + 3]};
        const v4 X0 = x[0][w], Y0 = x[1][w], Z0 = x[2][w], b2 = b[w]*b[w];
        v4 s0 = both(0), s1 = s0, s2 = s0, s3 = s0, s4 = s0, weight[N];
#pragma GCC unroll 2
        for (int k = 0; k < N; k += 4) {
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) weight[k + i] = _mm256_loadu_pd(y[i] + k);
            transpose(&weight[k], &weight[k + 1], &weight[k + 2], &weight[k + 3]);
        }
#pragma GCC unroll 1
        for (int k = 0; k < N; ++k) {
            const v4 X = f->y[0][k] - X0, Y = f->y[1][k] - Y0, z = f->y[2][k] - Z0, da = t[k] - a[w], dw = t[k] - wr[w];
            const v4 rho = X*X + Y*Y, d2 = da*da + b2, ie = dw*dw + wi2[w], cr = X*f->dy[1][k] - Y*f->dy[0][k];
            v4 iR, iD;
            inverse_sqrt(rho + z*z, d2, &iR, &iD);
            const v4 inv = 1/(rho*ie), g = rho*inv, u = weight[k]*iR;    /* g = 1/|t-w|^2 */
            const v4 le = (weight[k]*iD)*g, he = ((d2*iD)*(iR*f->beta[k]))*g;
            s0 = s0 + (u*z)*(cr*(ie*inv)); s1 = s1 + le*dw; s2 = s2 + le; s3 = s3 + he*dw; s4 = s4 + he;
            v[k][w] = u;
        }
        sum[0][w] = s0; sum[1][w] = s1; sum[2][w] = s2; sum[3][w] = s3; sum[4][w] = s4;
    }
}

/* The sum over the edges of a target: the total and the angle of p after the
 * turns. */
typedef struct { double p[2], total, turns; } target_sum;

/* Adds an edge for the targets ids(4 W), the pairs row(4 W) of its roots and weights. moments(stride,.) take int t^k/R dt.
 * Returns 0 if a projected root does not converge or is close to a vertex or a node. */
INLINE int batch(const int W, const int64_t *ids, const int64_t *row, const double *tx, const edge_frame *f, const double *const axis[3],
                 const double _Complex *seed, const double *t, const double *w1, target_sum *sums, int64_t stride, double unit, double *moments)
{
    v4 x[3][MOST], a[MOST], b[MOST], wr[MOST], wi[MOST], wi2[MOST];
    EACH {
        const int64_t *id = ids + 4*w;
        const double *y[4] = {tx + 3*id[0], tx + 3*id[1], tx + 3*id[2], tx + 3*id[3]};
        const v4 d0 = (v4){y[0][0], y[1][0], y[2][0], y[3][0]} - f->s0[0], d1 = (v4){y[0][1], y[1][1], y[2][1], y[3][1]} - f->s0[1];
        const v4 d2 = (v4){y[0][2], y[1][2], y[2][2], y[3][2]} - f->s0[2];
#pragma GCC unroll 3
        for (int k = 0; k < 3; ++k) x[k][w] = d0*axis[k][0] + d1*axis[k][1] + d2*axis[k][2];
        const double _Complex *z[4] = {seed + row[4*w], seed + row[4*w + 1], seed + row[4*w + 2], seed + row[4*w + 3]};
        a[w] = (v4){creal(*z[0]), creal(*z[1]), creal(*z[2]), creal(*z[3])};
        b[w] = (v4){cimag(*z[0]), cimag(*z[1]), cimag(*z[2]), cimag(*z[3])};
    }
    if (!projected(W, f, (const v4 (*)[MOST])x, a, b, wr, wi)) return 0;
    /* right above a straight edge both sides give the same angle */
    EACH { wi[w] = _mm256_or_pd(_mm256_max_pd(size(wi[w]), both(1e-15)), sign(wi[w])); wi2[w] = wi[w]*wi[w]; }
    /* The way from the ends of the polynomial, V + g, to the vertices V counts with
     * 1 + Z/R, and the phase below has it with 1. Close to a vertex, or with w close to
     * a node, the plain code. */
    v4 way[MOST], close = both(0), low = close;
    EACH { way[w] = both(0); low = _mm256_or_pd(low, _mm256_cmp_pd(size(wi[w]), both(1e-3), _CMP_LT_OQ)); }
    if (__builtin_expect(_mm256_movemask_pd(low), 0))
        for (int k = 0; k < N; ++k)
            EACH close = _mm256_or_pd(close, _mm256_cmp_pd((t[k] - wr[w])*(t[k] - wr[w]) + wi2[w], both(1e-6), _CMP_LT_OQ));
#pragma GCC unroll 2
    for (int j = 0; j < 2; ++j)
        EACH {
            const v4 X = f->end[j][0] - x[0][w], Y = f->end[j][1] - x[1][w], Z = f->end[j][2] - x[2][w], V2 = X*X + Y*Y;
            const v4 dot = V2 + (X*f->gap[j][0] + Y*f->gap[j][1]), r = _mm256_sqrt_pd(V2 + Z*Z), inv = 1/(dot*r);
            const v4 u = (Y*f->gap[j][0] - X*f->gap[j][1])*(r*inv); /* below 0.01, the tangent of the angle */
            close = _mm256_or_pd(close, _mm256_cmp_pd(V2, both(f->close), _CMP_LT_OQ));
            way[w] = way[w] + ((j ? Z : -Z)*(dot*inv))*(u - (u*u)*(u*(1./3)));
        }
    if (__builtin_expect(_mm256_movemask_pd(close), 0)) return 0;

    v4 sum[5][MOST], v[N][MOST];
    node_sums(W, f, row, (const v4 (*)[MOST])x, a, b, wr, wi2, t, w1, sum, v);
    /* int t^k/R dt from the nodes in pairs -t and t */
    EACH {
        v4 u[4] = {both(0), both(0), both(0), both(0)};
#pragma GCC unroll 4
        for (int k = 0; k < N/2; ++k) {
            const double p = t[N - 1 - k], p2 = p*p;
            const v4 even = v[N - 1 - k][w] + v[k][w], odd = (v[N - 1 - k][w] - v[k][w])*p;
            u[0] = u[0] + even; u[1] = u[1] + odd; u[2] = u[2] + even*p2; u[3] = u[3] + odd*p2;
        }
        transpose(&u[0], &u[1], &u[2], &u[3]);
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) _mm256_storeu_pd(moments + stride*ids[4*w + i], unit*u[i]);
    }
    /* the height at w, from the edge's own polynomial */
    v4 c0[MOST], zr[MOST], zi[MOST];
    EACH c0[w] = f->c[2][0] - x[2][w];
    divide(W, f->c[2], c0, wr, wi, zr, zi, 0, 0);
    /* J = 2 [v S(d v^2)] from t = 1 to t = -1, S(x) = sum x^k/(2k+1), with d = (w-z)(w-conj z), v = 1/(b + (w-a) u) and
     * u = s/(|s-ib| + b), s = t-a, as for the moments at two roots in ssqmoments16. Seven terms for |d| up to 0.04 b^2, and 14
     * up to 0.15 b^2, leave 1e-11 and 1e-13. */
    v4 jr[MOST], ji[MOST], dr[MOST], di[MOST], wide[MOST], any = both(0), more = any;
    EACH {
        const v4 ur = wr[w] - a[w], b2 = b[w]*b[w];
        dr[w] = ur*ur - (wi[w] - b[w])*(wi[w] + b[w]); di[w] = 2*(ur*wi[w]);
        const v4 d2 = dr[w]*dr[w] + di[w]*di[w], b4 = b2*b2;
        wide[w] = _mm256_cmp_pd(d2, 0.0225*b4, _CMP_GT_OQ); any = _mm256_or_pd(any, wide[w]);
        more = _mm256_or_pd(more, _mm256_cmp_pd(d2, 1.6e-3*b4, _CMP_GT_OQ));
        jr[w] = ji[w] = both(0);
    }
    const int terms = _mm256_movemask_pd(more) ? 14 : 7;
#pragma GCC unroll 2
    for (int j = 0; j < 2; ++j) {
        v4 er[MOST], ei[MOST], xr[MOST], xi[MOST], p[MOST], q[MOST];
        /* times r + b: v = (r+b)/(b (r+b) + (w-a) s) */
        EACH {
            const v4 s = (2*j - 1) - a[w], r = _mm256_sqrt_pd(s*s + b[w]*b[w]) + b[w], n1 = b[w]*r + (wr[w] - a[w])*s, n2 = wi[w]*s;
            const v4 den = r/(n1*n1 + n2*n2);
            er[w] = n1*den; ei[w] = -(n2*den);
            const v4 v2r = er[w]*er[w] - ei[w]*ei[w], v2i = 2*(er[w]*ei[w]);
            xr[w] = dr[w]*v2r - di[w]*v2i; xi[w] = dr[w]*v2i + di[w]*v2r;
            p[w] = q[w] = both(0);
        }
        for (int k = terms - 1; k >= 0; --k) {
            const v4 ck = both(1./(2*k + 1));
            EACH { const v4 n = (ck + xr[w]*p[w]) - xi[w]*q[w]; q[w] = xr[w]*q[w] + xi[w]*p[w]; p[w] = n; }
        }
        const double sign = j ? -2 : 2;
        EACH { jr[w] = jr[w] + sign*(er[w]*p[w] - ei[w]*q[w]); ji[w] = ji[w] + sign*(er[w]*q[w] + ei[w]*p[w]); }
    }
    /* Off the surface d is not small. There c J, c^2 = d, is the difference of log((P + c |t-z|)/(t-w)) between the ends, with
     * P = (w-a)(t-a) + b^2 and the c of positive real part, for which nothing cancels. P takes b^2 as d - (w-a)^2, which fits c
     * also where b is rounding. */
    if (_mm256_movemask_pd(any)) EACH {
        const v4 one = both(1), ur = wr[w] - a[w], wi0 = wi[w], b2 = b[w]*b[w], s1 = -one - a[w], s2 = one - a[w];
        const v4 m = _mm256_sqrt_pd(dr[w]*dr[w] + di[w]*di[w]), root = _mm256_sqrt_pd(0.5*(m + size(dr[w])) + 1e-300);
        const v4 other = 0.5*di[w]/root;
        const v4 c1 = pick(dr[w], size(other), root), c2 = pick(dr[w], flip(root, other), other);
        const v4 br = dr[w] - (ur*ur - wi2[w]), bi = di[w] - 2*(ur*wi0);
        const v4 r1 = _mm256_sqrt_pd(s1*s1 + b2), r2 = _mm256_sqrt_pd(s2*s2 + b2);
        const v4 n1r = (ur*s1 + br) + c1*r1, n1i = (wi0*s1 + bi) + c2*r1, n2r = (ur*s2 + br) + c1*r2, n2i = (wi0*s2 + bi) + c2*r2;
        const v4 mr = (wr[w]*wr[w] + wi2[w]) - one, mi = 2*wi0, qr = n1r*n2r + n1i*n2i, qi = n1i*n2r - n1r*n2i;
        const v4 g1 = one + wr[w], g2 = one - wr[w];
        const v4 q = ((n1r*n1r + n1i*n1i)*(g2*g2 + wi2[w]))/((n2r*n2r + n2i*n2i)*(g1*g1 + wi2[w]));
        const v4 lr = 0.5*(v4){log(q[0]), log(q[1]), log(q[2]), log(q[3])}, li = angle(qi*mr + qr*mi, qr*mr - qi*mi);
        jr[w] = _mm256_blendv_pd(jr[w], (lr*c1 + li*c2)/m, wide[w]); ji[w] = _mm256_blendv_pd(ji[w], (li*c1 - lr*c2)/m, wide[w]);
    }
    /* the sums, p, total and turns, of the targets. The last id may be repeated. */
    v4 new[4*MOST];
    EACH {
        for (int i = 0; i < 4; ++i) new[4*w + i] = _mm256_loadu_pd(sums[ids[4*w + i]].p);
        transpose(&new[4*w], &new[4*w + 1], &new[4*w + 2], &new[4*w + 3]);
    }
    EACH {
        const v4 one = both(1), wr0 = wr[w], wi0 = wi[w];
        /* c = Z(w) H(w), with the nodal polynomial nr + i ni at w, less its sign */
        const v4 sr = wr0*wr0 - wi2[w], si = 2*(wr0*wi0);
        v4 nr = -one, ni = both(0);
#pragma GCC unroll 4
        for (int k = 0; k < N/2; ++k) { const v4 fr = sr - t[k]*t[k], q = nr*fr - ni*si; ni = nr*si + ni*fr; nr = q; }
        const v4 hi0 = wi0*sum[4][w], hr = nr*sum[3][w] - ni*hi0, hi = nr*hi0 + ni*sum[3][w];
        const v4 cr = hr*zr[w] - hi*zi[w], ci = hr*zi[w] + hi*zr[w];
        new[4*w + 2] = new[4*w + 2] + (sum[0][w] + (cr*(ji[w] - wi0*sum[2][w]) + ci*(jr[w] - sum[1][w])) + way[w]);
        /* the phase, on the branch of the side of w */
        const v4 g1r = f->end[0][0] - x[0][w], g1i = f->end[0][1] - x[1][w];
        const v4 g2r = f->end[1][0] - x[0][w], g2i = f->end[1][1] - x[1][w];
        const v4 pr1 = g2r*g1r + g2i*g1i, pi1 = g2i*g1r - g2r*g1i;
        const v4 over = _mm256_and_pd(pr1, _mm256_xor_pd(pi1, wi0));
        v4 *const q = new + 4*w;
        q[3] = q[3] + pick(over, flip(one, wi0), both(0));
        turn(&q[0], &q[1], pr1, pi1, &q[3]);
        transpose(&q[0], &q[1], &q[2], &q[3]);
    }
#pragma GCC unroll 16
    for (int i = 0; i < 4*W; ++i) _mm256_storeu_pd(sums[ids[i]].p, new[i]);
    return 1;
}

#define BATCH(name, W) static __attribute__((noinline)) int name(const int64_t *ids, const int64_t *row, const double *tx, const edge_frame *f, \
    const double *const axis[3], const double _Complex *seed, const double *t, const double *w1, target_sum *sums, int64_t stride, double unit, \
    double *moments) { return batch(W, ids, row, tx, f, axis, seed, t, w1, sums, stride, unit, moments); }
BATCH(sixteen, 4)
BATCH(eight, 2)
BATCH(four, 1)

/* ---- Levels of Gauss panels. ---- */

/* Four t > 0 of a level: t, t^2 and w t^k, k = 0:7. */
typedef struct { v4 t, t2, w[POWERS]; } level_eight;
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
                  const double (*at)[BLOCK + 16], double unit, double *moments, int64_t stride, double *angle)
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
        angle[j] += half[0] + half[1];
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
    for (int l = 0; l < 4; uniform += TWO*(nq[l]/4), ++l)
        for (int64_t k = 0; k < nq[l]/4; k += 2, ++rule) {
            const int whole = k + 1 < nq[l]/4;
            const double *a = uniform + TWO*k, *b = whole ? a + TWO : a;
            rule->t = _mm256_setr_pd(a[0], a[1], b[0], b[1]);
            rule->t2 = rule->t*rule->t;
#pragma GCC unroll 8
            for (int i = 0; i < 8; ++i) {
                const v4 w = _mm256_setr_m128d(_mm_loadu_pd(a + 2 + 2*i), _mm_loadu_pd(b + 2 + 2*i));
                rule->w[i] = whole ? w : _mm256_blend_pd(w, both(0), 12);
            }
        }
}

/* The pairs of one edge with rfc 0 to 3, on nq(rfc+1) nodes. */
static void level_edge(const int64_t *count, const int64_t (*ids)[BLOCK + 16], const double (*at)[BLOCK + 16], const edge_frame *f, const int64_t *nq,
                       const level_eight *rule, int64_t nm, double unit, double *moments, int64_t stride, double *angle)
{
    for (int l = 0; l < 4; rule += (nq[l] + 4)/8, ++l) {
        const int64_t eights = (nq[l] + 4)/8;
        if (!count[l]) continue;
        node_four node[eights][2];
        for (int64_t k = 0; k < eights; ++k) {
            const level_eight *q = rule + k;
            node_four *s = node[k];
            const v4 t2 = q->t2;
            v4 slope[2][2];
#pragma GCC unroll 3
            for (int i = 0; i < 3; ++i) {
                const double *c = f->c[i];
                const v4 even = t2*(c[2] + t2*(c[4] + t2*c[6])), odd = q->t*(c[1] + t2*(c[3] + t2*(c[5] + t2*c[7])));
                s[0].x[i] = even - odd; s[1].x[i] = even + odd;
                if (i == 2) break;
                const v4 de = q->w[1]*(2*c[2] + t2*(4*c[4] + t2*(6*c[6]))), od = q->w[0]*(c[1] + t2*(3*c[3] + t2*(5*c[5] + t2*(7*c[7]))));
                slope[0][i] = od - de; slope[1][i] = od + de;
            }
#pragma GCC unroll 2
            for (int m = 0; m < 2; ++m) { s[m].dX = slope[m][0]; s[m].dY = slope[m][1]; }
#pragma GCC unroll 2
            for (int m = 0; m < 2; ++m) {
                const v4 *x = s[m].x;
                s[m].norm = madd(x[0], x[0], madd(x[1], x[1], x[2]*x[2]));
                s[m].own = nmadd(x[0], s[m].dY, x[1]*s[m].dX);
            }
        }
#define LEVEL(depth, more) level(depth, more, eights, n, ids[l] + i, (const node_four (*)[2])node, rule, at, unit, moments, stride, angle)
        for (int64_t i = 0, n; i < count[l]; i += n) {
            n = count[l] - i < 128 ? count[l] - i : 128;
            if (nm == 4) LEVEL(0, 0); else if (nm == 10) LEVEL(1, 6); else if (nm == 16) LEVEL(2, 6); else LEVEL(2, 8);
        }
#undef LEVEL
    }
}

/* The solid angle at m targets, 256 at most, from the edges of a patch: their
 * nodes sx(3,8,edges), the ends ends(3,2,edges), the nodes t and leg(8,8), the
 * map to Legendre coefficients. The frame (a1, a2, qhat) is orthonormal and
 * right-handed. Adds to ias(m), and sets int t^k/R dt, k = 0:3, of every pair
 * in moments(nm,edges,m), with R in units of 1/scale.
 * route 4 takes the swap. The pairs of edge e are first(e) and up, in the order
 * of their targets, in seed, the distance roots with Im > 0, and w1(8,.), the
 * weights of 1/R before the division by R.
 * route l = 0 to 3 takes the nq(l+1) nodes of one Gauss rule on the edge, a
 * multiple of 4. There nm = 10 adds int t^k/R^3 dt, k = 0:5, nm = 16 also
 * int t^k/R^5 dt, and nm = 20 both for k = 0:7. uniform holds the nodes, one
 * level after the other: by fours, -t and t for two t, as t and w t^k, k = 0:7,
 * of the two. The edge is taken about its point at t = 0, so that differences
 * carry rounding of the edge's size.
 * Returns 0, or 1 with ias unchanged for too many targets, without AVX2, where a
 * projected root does not converge or is close to a vertex or a node, and for
 * sizes out of the range of single precision. */
int solidangle16_swap_gl4_r64(int64_t m, int64_t edges, const double *tx, const double *sx, const double *ends,
                              const int64_t *route, const int64_t *first, const double _Complex *seed, const double *a1,
                              const double *a2, const double *qhat, const double *t, const double *leg, const double *w1,
                              const int64_t *nq, const double *uniform, int64_t nm, double scale, double *moments, double *ias)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || m > BLOCK) return 1;
    if (m < 1) return 0;
    const double *const axis[3] = {a1, a2, qhat};
    const double unit = 1/scale;
    int64_t swaps = 0;
    double frame[3][BLOCK + 16], at[PLACES][BLOCK + 16], plain[BLOCK + 16];   /* frame: the targets from the first node of the patch */
    target_sum sums[BLOCK + 16];
    level_eight levels[(nq[0] + nq[1] + nq[2] + nq[3])/8 + 4];
    level_rules(nq, uniform, levels);
    for (int64_t j = 0; j < m; j += 4) {
        const double *y[4];
        for (int i = 0; i < 4; ++i) y[i] = tx + 3*(j + i < m ? j + i : m - 1);
        const v4 d0 = _mm256_setr_pd(y[0][0], y[1][0], y[2][0], y[3][0]) - sx[0], d1 = _mm256_setr_pd(y[0][1], y[1][1], y[2][1], y[3][1]) - sx[1];
        const v4 d2 = _mm256_setr_pd(y[0][2], y[1][2], y[2][2], y[3][2]) - sx[2];
        for (int k = 0; k < 3; ++k) _mm256_storeu_pd(frame[k] + j, d0*axis[k][0] + d1*axis[k][1] + d2*axis[k][2]);
    }
    for (int64_t j = 0; j < m + 3; ++j) { plain[j] = 0; sums[j] = (target_sum){{1, 0}, 0, 0}; }
    edge_frame f;
    for (int k = 0; k < N; ++k) {
        double d = 1;
        for (int j = 0; j < N; ++j) if (j != k) d *= t[k] - t[j];
        f.beta[k] = 1/d;
    }
    for (int64_t e = 0; e < edges; ++e) {
        int64_t ids[5][BLOCK + 16], row[4*MOST], count[5] = {0};
        for (int64_t j = 0; j < m; ++j) { const int64_t l = route[edges*j + e]; ids[l][count[l]++] = j; }
        edge_setup(sx + 3*N*e, ends + 6*e, axis, t, leg, count[4] > 0, &f);
        if (!fits(f.c[0][1]*f.c[0][1] + f.c[1][1]*f.c[1][1] + f.c[2][1]*f.c[2][1])) return 1;
        for (int64_t i = 0; i < count[4]; i += 4*MOST) {
            for (int64_t k = i; k < i + 4*MOST; ++k) {
                row[k - i] = first[e] + (k < count[4] ? k : count[4] - 1);
                if (k >= count[4]) ids[4][k] = ids[4][count[4] - 1];
            }
            if (!(count[4] - i > 8 ? sixteen : count[4] - i > 4 ? eight : four)(ids[4] + i, row, tx, &f, axis, seed, t, w1, sums, nm*edges, unit,
                moments + nm*e)) return 1;
        }
        swaps += count[4];
        if (count[4] == m) continue;
        /* the targets from the point of the edge at t = 0 */
        double shift[3];
        for (int k = 0; k < 3; ++k)
            shift[k] = f.c[k][0] + (f.s0[0] - sx[0])*axis[k][0] + (f.s0[1] - sx[1])*axis[k][1] + (f.s0[2] - sx[2])*axis[k][2];
        v4 far = both(0);
        for (int64_t j = 0; j < m; j += 4) {
            v4 square = both(0);
#pragma GCC unroll 3
            for (int k = 0; k < 3; ++k) {
                const v4 y = _mm256_loadu_pd(frame[k] + j) - shift[k];
                _mm256_storeu_pd(at[k] + j, y); _mm256_storeu_pd(at[TWICE + k] + j, -2*y);
                square = madd(y, y, square);
            }
            _mm256_storeu_pd(at[OWN] + j, square);
            far = _mm256_or_pd(far, _mm256_cmp_pd(square, both(1e30), _CMP_NLT_UQ));
        }
        if (_mm256_movemask_pd(far)) return 1;
        level_edge(count, (const int64_t (*)[BLOCK + 16])ids, (const double (*)[BLOCK + 16])at, &f, nq, levels, nm, unit, moments + nm*e, nm*edges, plain);
    }
    for (int64_t j = 0; j < m; ++j) ias[j] += plain[j];
    if (!swaps) return 0;
    for (int64_t j = 0; j < m; j += 4) {
        v4 pr = _mm256_loadu_pd(sums[j].p), pi = _mm256_loadu_pd(sums[j + 1].p);
        v4 total = _mm256_loadu_pd(sums[j + 2].p), turns = _mm256_loadu_pd(sums[j + 3].p);
        transpose(&pr, &pi, &total, &turns);
        const v4 r = angle(pi, pr) + 6.28318530717958647693*turns + total;
        for (int i = 0; i < 4 && j + i < m; ++i) ias[j + i] -= r[i];
    }
    return 0;
}
