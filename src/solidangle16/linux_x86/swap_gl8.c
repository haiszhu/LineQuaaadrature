/* The solid angle on order-8 edges, AVX2: the singularity swap, and at the end
 * of the file the levels of Gauss panels. The method, with its formulas, is that
 * of apple_arm64/swap_gl8.c. Sixteen targets go together, eight at a time in the
 * polynomials and at the nodes. */
#pragma GCC target("avx2,fma")
#include <complex.h>
#include <float.h>
#include <immintrin.h>
#include <stdint.h>

typedef __m256d v4;
enum { H = 2, W = 2*H, N = 8 };
#define INLINE static inline __attribute__((always_inline))
#define HALF _Pragma("GCC unroll 2") for (int w = 0; w < H; ++w)
#define EACH _Pragma("GCC unroll 4") for (int w = 0; w < W; ++w)
#define HALVES _Pragma("GCC unroll 2") for (int h = 0; h < W; h += H)
INLINE v4 both(double a) { return _mm256_set1_pd(a); }
INLINE v4 size(v4 a) { return _mm256_andnot_pd(both(-0.0), a); }
INLINE v4 sign(v4 a) { return _mm256_and_pd(both(-0.0), a); }
/* a or b by the sign bit of m, and a with its sign changed by that bit */
INLINE v4 pick(v4 m, v4 a, v4 b) { return _mm256_blendv_pd(b, a, m); }
INLINE v4 flip(v4 a, v4 m) { return _mm256_xor_pd(a, sign(m)); }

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
 * c, slopes dy of X and Y at the nodes, the ends, and a curvature bound. */
typedef struct { double s0[3], c[3][N], y[3][N], dy[2][N], end[2][2], bow2; } edge_frame;

static void edge_setup(const double *sx, const double *ends, const double *const axis[3], const double *t,
                       const double *leg, edge_frame *f)
{
    for (int i = 0; i < 3; ++i) f->s0[i] = sx[i];
    for (int k = 0; k < 3; ++k) {
        double l[N] = {0}, *c = f->c[k];
        for (int j = 0; j < N; ++j) {
            double y = 0;
            for (int i = 0; i < 3; ++i) y += axis[k][i]*(sx[3*j + i] - sx[i]);
            for (int i = 0; i < N; ++i) l[i] += leg[N*j + i]*y;
            f->y[k][j] = y;
        }
        c[0] = l[0] - 0.5*l[2] + 0.375*l[4] - 0.3125*l[6];
        c[1] = l[1] - 1.5*l[3] + 1.875*l[5] - 2.1875*l[7];
        c[2] = 1.5*l[2] - 3.75*l[4] + 6.5625*l[6];
        c[3] = 2.5*l[3] - 8.75*l[5] + 19.6875*l[7];
        c[4] = 4.375*l[4] - 19.6875*l[6];
        c[5] = 7.875*l[5] - 43.3125*l[7];
        c[6] = 14.4375*l[6];
        c[7] = 26.8125*l[7];
        if (k == 2) break;
        for (int j = 0; j < N; ++j) {
            double d = 7*c[7];
            for (int i = 6; i > 0; --i) d = d*t[j] + i*c[i];
            f->dy[k][j] = d;
        }
        for (int j = 0; j < 2; ++j) {
            f->end[j][k] = 0;
            for (int i = 0; i < 3; ++i) f->end[j][k] += axis[k][i]*(ends[3*j + i] - sx[i]);
        }
    }
    double bow = 0;
    for (int k = 2; k < N; ++k) bow += 0.25*k*k*(k - 1)*(k - 1)*(f->c[0][k]*f->c[0][k] + f->c[1][k]*f->c[1][k]);
    f->bow2 = 6*bow/(f->c[0][1]*f->c[0][1] + f->c[1][1]*f->c[1][1]);
}

/* A polynomial of degree 7 at wr + i wi by division with t^2 - 2 wr t + |w|^2,
 * f0 + i f1 = q1 w + (c0 - |w|^2 q2), for half of the targets. With d0 + i d1 also
 * its derivative. */
INLINE void divide(const double *c, const v4 *c0, const v4 *wr, const v4 *wi, v4 *f0, v4 *f1, v4 *d0, v4 *d1)
{
    v4 a2[H], p[H], q1[H], q2[H], e1[H], e2[H];
    HALF {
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
        HALF {
            const v4 q = (ci - p[w]*q2[w]) + a2[w]*q1[w], e = (q1[w] - p[w]*e2[w]) + a2[w]*e1[w];
            q2[w] = q1[w]; q1[w] = q;
            if (d0) { e2[w] = e1[w]; e1[w] = e; }
        }
    }
    HALF { f0[w] = (c0[w] - p[w]*q2[w]) + wr[w]*q1[w]; f1[w] = wi[w]*q1[w]; }
    if (!d0) return;
    HALF { d0[w] = q1[w] - 2*((wi[w]*wi[w])*e2[w]); d1[w] = 2*(wi[w]*(e1[w] - wr[w]*e2[w])); }
}

/* One Newton step sr + i si on gamma; tr - i ti is then -1/gamma'. */
INLINE void newton(const edge_frame *f, const v4 (*c0)[W], v4 *wr, v4 *wi, v4 *tr, v4 *ti, v4 *sr, v4 *si)
{
    v4 u[2][W], v[2][W], du[2][W], dv[2][W];
    HALVES divide(f->c[0], c0[0] + h, wr + h, wi + h, u[0] + h, u[1] + h, du[0] + h, du[1] + h);
    HALVES divide(f->c[1], c0[1] + h, wr + h, wi + h, v[0] + h, v[1] + h, dv[0] + h, dv[1] + h);
    EACH {
        const v4 t0 = du[0][w] - dv[1][w], t1 = du[1][w] + dv[0][w], id = -1/(t0*t0 + t1*t1);
        const v4 g0 = u[0][w] - v[1][w], g1 = u[1][w] + v[0][w];
        tr[w] = t0*id; ti[w] = t1*id;
        sr[w] = g0*tr[w] + g1*ti[w]; si[w] = g1*tr[w] - g0*ti[w];
        wr[w] = wr[w] + sr[w]; wi[w] = wi[w] + si[w];
    }
}

/* The projected roots wr + i wi of the edge for targets x in the frame and
 * distance roots a + i b, as in the ARM kernel. tr - i ti is -1/gamma' and
 * gr + i gi the X - iY at the root, both close to it. Returns 0 if a target does
 * not converge. */
INLINE int projected(const edge_frame *f, const v4 (*x)[W], const v4 *a, const v4 *b, v4 *wr, v4 *wi, v4 *tr,
                     v4 *ti, v4 *gr, v4 *gi)
{
    const double h0 = f->end[1][0] - f->end[0][0], h1 = f->end[1][1] - f->end[0][1];
    v4 c0[2][W], sr[W], si[W], d2[W], u[2][W], v[2][W];
    const v4 (*z)[W] = (const v4 (*)[W])c0;
    EACH {
        c0[0][w] = f->c[0][0] - x[0][w]; c0[1][w] = f->c[1][0] - x[1][w];
        wr[w] = a[w]; wi[w] = flip(b[w], h0*(x[1][w] - f->end[0][1]) - h1*(x[0][w] - f->end[0][0]));
    }
    for (int it = 0; it < 12; ++it) {
        newton(f, z, wr, wi, tr, ti, sr, si);
        EACH d2[w] = sr[w]*sr[w] + si[w]*si[w];
        for (int more = 0; more < 3; ++more) {
            HALVES divide(f->c[0], z[0] + h, wr + h, wi + h, u[0] + h, u[1] + h, 0, 0);
            HALVES divide(f->c[1], z[1] + h, wr + h, wi + h, v[0] + h, v[1] + h, 0, 0);
            v4 open = both(0);
            EACH {
                const v4 g0 = u[0][w] - v[1][w], g1 = u[1][w] + v[0][w];
                gr[w] = u[0][w] + v[1][w]; gi[w] = u[1][w] - v[0][w];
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

/* The sums over the nodes for half of the targets: lambda F, and those of
 * lambda/(t-w). e1(k,ids) and lambda have the leading dimension ld. */
INLINE void node_sums(const edge_frame *f, const int64_t *ids, const v4 (*x)[W], int h, const v4 *wr, const v4 *wi2, const double *t,
                      const double *e1, const double *lambda, int64_t ld, v4 *sum, v4 *lr, v4 *li)
{
    v4 s[3][H], weight[N][H], l[N][H];
    HALF {
        const int64_t *id = ids + 4*w;
        s[0][w] = s[1][w] = s[2][w] = both(0);
#pragma GCC unroll 2
        for (int k = 0; k < N; k += 4) {
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) {
                weight[k + i][w] = _mm256_loadu_pd(e1 + ld*id[i] + k); l[k + i][w] = _mm256_loadu_pd(lambda + ld*id[i] + k);
            }
            transpose(&weight[k][w], &weight[k + 1][w], &weight[k + 2][w], &weight[k + 3][w]);
            transpose(&l[k][w], &l[k + 1][w], &l[k + 2][w], &l[k + 3][w]);
        }
    }
    for (int k = 0; k < N; ++k)
        HALF {
            const v4 X = f->y[0][k] - x[0][h + w], Y = f->y[1][k] - x[1][h + w], z = f->y[2][k] - x[2][h + w];
            const v4 rho = X*X + Y*Y, cr = X*f->dy[1][k] - Y*f->dy[0][k], dw = t[k] - wr[w], ie = dw*dw + wi2[w];
            const v4 inv = 1/(rho*ie), slope = cr*(ie*inv), le = l[k][w]*(rho*inv);
            s[0][w] = s[0][w] + (weight[k][w]*z)*slope; s[1][w] = s[1][w] + le*dw; s[2][w] = s[2][w] + le;
        }
    HALF { sum[w] = s[0][w]; lr[w] = s[1][w]; li[w] = s[2][w]; }
}

/* The sum over the edges of a target: the total and the angle of p after the
 * turns. */
typedef struct { double p[2], total, turns; } target_sum;

/* Adds edge e for the targets ids(4 W). Returns 0 if a projected root does not
 * converge. */
static __attribute__((noinline)) int batch(int64_t edges, int64_t e, const int64_t *ids, const double *tx, const edge_frame *f,
                                           const double *const axis[3], const double _Complex *seed, const double *t,
                                           const double *e1, const double *lambda, target_sum *sums)
{
    v4 x[3][W], a[W], b[W], wr[W], wi[W], wi2[W], c0[W], tr[W], ti[W], gr[W], gi[W], zw[2][W];
    EACH {
        const int64_t *id = ids + 4*w;
        const double *y[4] = {tx + 3*id[0], tx + 3*id[1], tx + 3*id[2], tx + 3*id[3]};
        const v4 d0 = (v4){y[0][0], y[1][0], y[2][0], y[3][0]} - f->s0[0], d1 = (v4){y[0][1], y[1][1], y[2][1], y[3][1]} - f->s0[1];
        const v4 d2 = (v4){y[0][2], y[1][2], y[2][2], y[3][2]} - f->s0[2];
#pragma GCC unroll 3
        for (int k = 0; k < 3; ++k) x[k][w] = d0*axis[k][0] + d1*axis[k][1] + d2*axis[k][2];
        const double _Complex *z[4] = {seed + edges*id[0] + e, seed + edges*id[1] + e, seed + edges*id[2] + e, seed + edges*id[3] + e};
        a[w] = (v4){creal(*z[0]), creal(*z[1]), creal(*z[2]), creal(*z[3])};
        b[w] = (v4){cimag(*z[0]), cimag(*z[1]), cimag(*z[2]), cimag(*z[3])};
        c0[w] = f->c[2][0] - x[2][w];
    }
    if (!projected(f, (const v4 (*)[W])x, a, b, wr, wi, tr, ti, gr, gi)) return 0;
    /* right above a straight edge both sides give the same angle */
    EACH { wi[w] = _mm256_or_pd(_mm256_max_pd(size(wi[w]), both(1e-15)), sign(wi[w])); wi2[w] = wi[w]*wi[w]; }
    HALVES divide(f->c[2], c0 + h, wr + h, wi + h, zw[0] + h, zw[1] + h, 0, 0);

    v4 sum[W], lr[W], li[W], cr[W], ci[W], m[W], near[W], any = both(0);
    HALVES node_sums(f, ids + 4*h, (const v4 (*)[W])x, h, wr + h, wi2 + h, t, e1 + N*e, lambda + N*e, N*edges, sum + h, lr + h, li + h);
    /* c^2 = (w-z)(w-conj z) */
    EACH {
        const v4 ar = wr[w] - a[w];
        cr[w] = ar*ar - (wi[w] - b[w])*(wi[w] + b[w]); ci[w] = 2*(ar*wi[w]);
        near[w] = _mm256_cmp_pd(cr[w]*cr[w] + ci[w]*ci[w], 1e-14*b[w]*b[w], _CMP_LE_OQ);
        any = _mm256_or_pd(any, near[w]);
    }
    if (__builtin_expect(_mm256_movemask_pd(any), 0)) {
        /* The error of the roots is too large in that difference: Z(w)^2 g(w)^2
         * with (R^2)' = gamma' (X - iY) + 2 Z Z'. */
        v4 dz[2][W];
        HALVES divide(f->c[2], c0 + h, wr + h, wi + h, zw[0] + h, zw[1] + h, dz[0] + h, dz[1] + h);
        EACH {
            const v4 zr = zw[0][w], zi = zw[1][w], t0 = -2*tr[w], t1 = 2*ti[w], ar = wr[w] - a[w];
            const v4 br = zr*dz[0][w] - zi*dz[1][w], bi = zr*dz[1][w] + zi*dz[0][w];
            const v4 dr = gr[w] + (t0*br - t1*bi), di = gi[w] + (t0*bi + t1*br);
            const v4 qr = zr*zr - zi*zi, qi = 2*(zr*zi);
            const v4 hr = t0*ar - t1*wi[w], hi = t0*wi[w] + t1*ar;
            const v4 nr = hr*qr - hi*qi, ni = hr*qi + hi*qr;
            const v4 k = 1/(dr*dr + di*di);
            cr[w] = pick(near[w], k*(nr*dr + ni*di), cr[w]); ci[w] = pick(near[w], k*(ni*dr - nr*di), ci[w]);
        }
    }
    /* the sums, p, total and turns, of the targets. The last id may be repeated. */
    v4 new[4*W];
    EACH {
        for (int i = 0; i < 4; ++i) new[4*w + i] = _mm256_loadu_pd(sums[ids[4*w + i]].p);
        transpose(&new[4*w], &new[4*w + 1], &new[4*w + 2], &new[4*w + 3]);
    }
    EACH m[w] = _mm256_sqrt_pd(cr[w]*cr[w] + ci[w]*ci[w]);
    EACH m[w] = _mm256_sqrt_pd(0.5*(m[w] + size(cr[w])) + 1e-300);
    EACH {
        const v4 one = both(1), wr0 = wr[w], wi0 = wi[w], b2 = b[w]*b[w], ls = li[w]*wi0;
        /* the root with a positive real part, for which P + c |t-z| does not
         * cancel, and the sign that takes it to c */
        const v4 other = 0.5*ci[w]/m[w];
        const v4 c1 = pick(cr[w], size(other), m[w]), c2 = pick(cr[w], flip(m[w], other), other);
        const v4 side = c1*zw[0][w] + c2*zw[1][w];
        new[4*w + 2] = new[4*w + 2] + (sum[w] - flip(c1*ls + c2*lr[w], side));
        const v4 u1 = -one - a[w], u2 = one - a[w], ur = wr0 - a[w];
        const v4 r1 = _mm256_sqrt_pd(u1*u1 + b2), r2 = _mm256_sqrt_pd(u2*u2 + b2);
        const v4 n1r = (ur*u1 + b2) + c1*r1, n1i = wi0*u1 + c2*r1, n2r = (ur*u2 + b2) + c1*r2, n2i = wi0*u2 + c2*r2;
        const v4 mr = (wr0*wr0 + wi2[w]) - one, mi = 2*wi0;
        const v4 qr = n1r*n2r + n1i*n2i, qi = n1i*n2r - n1r*n2i;
        /* the phase, on the branch of the side of w */
        const v4 g1r = f->end[0][0] - x[0][w], g1i = f->end[0][1] - x[1][w];
        const v4 g2r = f->end[1][0] - x[0][w], g2i = f->end[1][1] - x[1][w];
        const v4 pr1 = g2r*g1r + g2i*g1i, pi1 = g2i*g1r - g2r*g1i;
        const v4 over = _mm256_and_pd(pr1, _mm256_xor_pd(pi1, wi0));
        v4 *const q = new + 4*w;
        q[3] = q[3] + pick(over, flip(one, wi0), both(0));
        turn(&q[0], &q[1], pr1, pi1, &q[3]);
        turn(&q[0], &q[1], qr*mr - qi*mi, flip(qi*mr + qr*mi, side), &q[3]);
        transpose(&q[0], &q[1], &q[2], &q[3]);
    }
#pragma GCC unroll 16
    for (int i = 0; i < 4*W; ++i) _mm256_storeu_pd(sums[ids[i]].p, new[i]);
    return 1;
}

/* Adds to ias(m) the pairs with route 4 of all edges of a GL8 boundary. The
 * arguments are those of the ARM kernel. Returns 0, or 1 with ias unchanged
 * where a projected root does not converge or without AVX2. */
int solidangle16_swap_gl8_r64(int64_t m, int64_t edges, const double *tx, const double *sx, int64_t stride_sx,
                              const double *ends, const int64_t *route, const double _Complex *seed, const double *a1,
                              const double *a2, const double *qhat, const double *t, const double *leg, const double *e1,
                              const double *lambda, double *ias)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return 1;
    if (m < 1) return 0;
    int64_t ids[m + 4*W];
    target_sum sums[m + 3];
    const double *const axis[3] = {a1, a2, qhat};
    for (int64_t j = 0; j < m + 3; ++j) sums[j] = (target_sum){{1, 0}, 0, 0};
    for (int64_t e = 0; e < edges; ++e) {
        int64_t count = 0;
        for (int64_t j = 0; j < m; ++j) { ids[count] = j; count += route[edges*j + e] == 4; }
        if (!count) continue;
        for (int i = 0; i < 4*W; ++i) ids[count + i] = ids[count - 1];
        edge_frame f;
        edge_setup(sx + 3*stride_sx*e, ends + 6*e, axis, t, leg, &f);
        for (int64_t i0 = 0; i0 < count; i0 += 4*W)
            if (!batch(edges, e, ids + i0, tx, &f, axis, seed, t, e1, lambda, sums)) return 1;
    }
    for (int64_t j = 0; j < m; j += 4) {
        v4 pr = _mm256_loadu_pd(sums[j].p), pi = _mm256_loadu_pd(sums[j + 1].p);
        v4 total = _mm256_loadu_pd(sums[j + 2].p), turns = _mm256_loadu_pd(sums[j + 3].p);
        transpose(&pr, &pi, &total, &turns);
        const v4 r = angle(pi, pr) + 6.28318530717958647693*turns + total;
        for (int i = 0; i < 4 && j + i < m; ++i) ias[j + i] -= r[i];
    }
    return 0;
}

/* ---- Levels of Gauss panels. ---- */

/* n/4 fours of nodes in the frame, with the derivatives times -w. */
INLINE void panels(const int n, int64_t m, const int64_t *ids, const double *tx, const double *s0, const double *const axis[3],
                   const v4 (*s)[5], double *ias)
{
    for (int64_t i = 0; i < m; ++i) {
        const double *x = tx + 3*ids[i], d0 = x[0] - s0[0], d1 = x[1] - s0[1], d2 = x[2] - s0[2];
        v4 y[3], sum = both(0);
        for (int k = 0; k < 3; ++k) y[k] = both(d0*axis[k][0] + d1*axis[k][1] + d2*axis[k][2]);
#pragma GCC unroll 8
        for (int k = 0; k < n/4; ++k) {
            const v4 X = s[k][0] - y[0], Y = s[k][1] - y[1], Z = s[k][2] - y[2], r = _mm256_sqrt_pd(X*X + Y*Y + Z*Z);
            sum = sum + (X*s[k][4] - Y*s[k][3])/(r*(r - Z));
        }
        ias[ids[i]] += (sum[0] + sum[1]) + (sum[2] + sum[3]);
    }
}

/* Adds to ias(m) the pairs with routes 0 to 3, -int (X Y' - Y X')/(R (R - Z)) dt
 * on the nq(4) nodes sx(3,sum(nq),edges) of the levels with the derivatives dx
 * and the weights wparam. m is 256 at most, and nq are multiples of 4. Returns 0,
 * or 1 without AVX2. */
int solidangle16_uniform_gl8_r64(int64_t m, int64_t edges, const double *tx, const int64_t *nq, const double *sx, const double *dx,
                                 const double *wparam, const int64_t *route, const double *a1, const double *a2,
                                 const double *qhat, double *ias)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return 1;
    const int64_t nodes = nq[0] + nq[1] + nq[2] + nq[3];
    const double *const axis[3] = {a1, a2, qhat};
    int64_t ids[5][256];
    for (int64_t e = 0; e < edges; ++e) {
        int64_t count[5] = {0}, first = nodes*e;
        for (int64_t j = 0; j < m; ++j) { const int64_t l = route[edges*j + e]; ids[l][count[l]++] = j; }
        for (int l = 0; l < 4; first += nq[l++]) {
            const int64_t n = nq[l];
            if (!count[l]) continue;
            const double *s0 = sx + 3*first, *d = dx + 3*first, *w = wparam + first - nodes*e;
            v4 s[n/4][5];
            for (int64_t k = 0; k < n; ++k)
                for (int i = 0; i < 3; ++i) {
                    s[k/4][i][k & 3] = (s0[3*k] - s0[0])*axis[i][0] + (s0[3*k + 1] - s0[1])*axis[i][1] + (s0[3*k + 2] - s0[2])*axis[i][2];
                    if (i < 2) s[k/4][3 + i][k & 3] = -w[k]*(d[3*k]*axis[i][0] + d[3*k + 1]*axis[i][1] + d[3*k + 2]*axis[i][2]);
                }
            switch (n) {
            case 8: panels(8, count[l], ids[l], tx, s0, axis, (const v4 (*)[5])s, ias); break;
            case 16: panels(16, count[l], ids[l], tx, s0, axis, (const v4 (*)[5])s, ias); break;
            case 24: panels(24, count[l], ids[l], tx, s0, axis, (const v4 (*)[5])s, ias); break;
            case 32: panels(32, count[l], ids[l], tx, s0, axis, (const v4 (*)[5])s, ias); break;
            default: panels((int)n, count[l], ids[l], tx, s0, axis, (const v4 (*)[5])s, ias);
            }
        }
    }
    return 0;
}
