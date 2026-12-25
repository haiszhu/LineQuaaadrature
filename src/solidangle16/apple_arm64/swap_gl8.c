/* The solid angle on order-8 edges, Apple ARM64 NEON: the singularity swap, and
 * at the end of the file the levels of Gauss panels.
 *
 * Seen along qhat from the target, the edge is gamma(t) = X + iY at height
 * Z(t). With rho = |gamma| and R the distance, the edge adds
 *   -int Im(gamma'/gamma) (1 + Z/R) dt.
 * The first part is the change of arg gamma, exact from the ends. The second
 * has the poles w and conj(w) of the projected root gamma(w) = 0 beside
 * the singularity of 1/R at z. With 1/R = g/|t-z|, g smooth,
 *   F = Im(gamma'/gamma) Z g = Im(c/(t-w)) + a smooth part,  c = Z(w) g(w),
 * so that the weights lambda of 1/|t-z| at the nodes give
 *   int F/|t-z| dt = sum lambda F + Im(c (J - sum lambda/(t-w))),
 *   J = int dt/((t-w) |t-z|).
 * R^2(w) = Z(w)^2 and thus c^2 = (w-z)(w-conj(z)), of which c is the root with
 * Re(c/Z(w)) > 0. Where w nears z that difference cancels, but there the slope
 * of (t-z)(t-conj z) = g^2 R^2 gives g(w)^2 = 2(w-a)/(R^2)'(w) up to
 * O(c^2) from the slope of g. The square also makes c J the
 * difference between the ends t = -1 and 1 of
 *   log((P + c |t-z|)/(t-w)),  P = (w-a)(t-a) + b^2,  z = a+ib,
 * whose imaginary part is one angle. This is the remainder form of the
 * Laplace edge weights for the 1/(|t-z| |t-w|^2) of the general path.
 *
 * The angles of a target multiply up as complex numbers over the edges, with
 * a count of the turns, and take one arctangent at the end. Eight targets go
 * together in the polynomials and at the nodes, sixteen in the chains of
 * divisions and square roots between them, which hides the latency. */
#include <arm_neon.h>
#include <complex.h>
#include <float.h>
#include <stdint.h>

typedef float64x2_t v2;
typedef int64x2_t i2;
enum { H = 4, W = 2*H, N = 8 };
#define INLINE static inline __attribute__((always_inline))
#define HALF _Pragma("clang loop unroll(full)") for (int w = 0; w < H; ++w)
#define EACH _Pragma("clang loop unroll(full)") for (int w = 0; w < W; ++w)
#define HALVES _Pragma("clang loop unroll(full)") for (int h = 0; h < W; h += H)
/* Keeps the values of x together: clang would order the code one vector after
 * the other, and the core does not look ahead far enough to overlap them. */
#define TOGETHER(x) __asm__ volatile("" : "+w"((x)[0]), "+w"((x)[1]), "+w"((x)[2]), "+w"((x)[3]))
#define ALL(x) do { TOGETHER(x); TOGETHER((x) + H); } while (0)
INLINE v2 both(double a) { return vdupq_n_f64(a); }
INLINE i2 negative(v2 a) { return vshrq_n_s64((i2)a, 63); }
INLINE v2 flip(v2 a, i2 sign) { return (v2)((i2)a ^ (sign & (i2)both(-0.0))); }
INLINE v2 pick(i2 m, v2 a, v2 b) { return vbslq_f64((uint64x2_t)m, a, b); }

/* atan2(y, x): atan(u) = u + u^3 A(u^2) for |u| <= tan(pi/8). */
INLINE v2 angle(v2 y, v2 x)
{
    static const double c[10] = {-0.33333333333333248, 0.19999999999898402, -0.14285714266095675, 0.11111109636473215,
                                 -0.090908525552000588, 0.076910551227061225, -0.066496133183949327, 0.05736329855276525,
                                 -0.044833270102766103, 0.022750422838032622};
    const v2 ax = vabsq_f64(x), ay = vabsq_f64(y), lo = vminq_f64(ax, ay), hi = vmaxq_f64(vmaxq_f64(ax, ay), both(DBL_MIN));
    const uint64x2_t mid = vcgtq_f64(lo, hi*0.41421356237309504880);
    const v2 u = vbslq_f64(mid, lo - hi, lo)/vbslq_f64(mid, lo + hi, hi), z = u*u, z2 = z*z;
    v2 p = both(c[9])*z + c[8], q = both(c[7])*z + c[6];
    p = ((p*z2 + q)*z2 + (c[5]*z + c[4]))*z2 + (c[3]*z + c[2]);
    p = p*z2 + (c[1]*z + c[0]);
    v2 r = (u + u*(z*p)) + vbslq_f64(mid, both(0.78539816339744830962), both(0));
    r = vbslq_f64(vcgtq_f64(ay, ax), 1.57079632679489661923 - r, r);
    r = vbslq_f64(vcltzq_f64(x), 3.14159265358979323846 - r, r);
    return vbslq_f64(vdupq_n_u64(0x8000000000000000ull), y, r);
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
INLINE void divide(const double *c, const v2 *c0, const v2 *wr, const v2 *wi, v2 *f0, v2 *f1, v2 *d0, v2 *d1)
{
    v2 a2[H], p[H], q1[H], q2[H], e1[H], e2[H];
    HALF {
        a2[w] = wr[w] + wr[w];
        p[w] = wr[w]*wr[w] + wi[w]*wi[w];
        const v2 q = c[6] + a2[w]*c[7];
        q1[w] = (c[5] - p[w]*c[7]) + a2[w]*q;
        q2[w] = q;
        e2[w] = both(c[7]);
        e1[w] = q + a2[w]*c[7];
    }
    TOGETHER(q1);
#pragma clang loop unroll(full)
    for (int i = 4; i > 0; --i) {
        const v2 ci = both(c[i]);
        HALF {
            const v2 q = (ci - p[w]*q2[w]) + a2[w]*q1[w], e = (q1[w] - p[w]*e2[w]) + a2[w]*e1[w];
            q2[w] = q1[w]; q1[w] = q;
            if (d0) { e2[w] = e1[w]; e1[w] = e; }
        }
        TOGETHER(q1);
        if (d0) TOGETHER(e1);
    }
    HALF { f0[w] = (c0[w] - p[w]*q2[w]) + wr[w]*q1[w]; f1[w] = wi[w]*q1[w]; }
    TOGETHER(f0); TOGETHER(f1);
    if (!d0) return;
    HALF { d0[w] = q1[w] - 2*((wi[w]*wi[w])*e2[w]); d1[w] = 2*(wi[w]*(e1[w] - wr[w]*e2[w])); }
    TOGETHER(d0); TOGETHER(d1);
}

/* One Newton step sr + i si on gamma; tr - i ti is then -1/gamma'. */
INLINE void newton(const edge_frame *f, const v2 (*c0)[W], v2 *wr, v2 *wi, v2 *tr, v2 *ti, v2 *sr, v2 *si)
{
    v2 u[2][W], v[2][W], du[2][W], dv[2][W], id[W];
    HALVES divide(f->c[0], c0[0] + h, wr + h, wi + h, u[0] + h, u[1] + h, du[0] + h, du[1] + h);
    HALVES divide(f->c[1], c0[1] + h, wr + h, wi + h, v[0] + h, v[1] + h, dv[0] + h, dv[1] + h);
    EACH {
        tr[w] = du[0][w] - dv[1][w]; ti[w] = du[1][w] + dv[0][w];
        id[w] = -1/(tr[w]*tr[w] + ti[w]*ti[w]);
    }
    ALL(id);
    EACH {
        const v2 g0 = u[0][w] - v[1][w], g1 = u[1][w] + v[0][w];
        tr[w] *= id[w]; ti[w] *= id[w];
        sr[w] = g0*tr[w] + g1*ti[w]; si[w] = g1*tr[w] - g0*ti[w];
        wr[w] += sr[w]; wi[w] += si[w];
    }
    ALL(wr); ALL(wi);
}

/* The projected roots wr + i wi of the edge for targets x in the frame and
 * distance roots a + i b. The two are close on a surface that the edge bounds,
 * up to the side of the edge: Newton's method starts at a + i b or a - i b, by
 * the side of the chord, takes a full step s and up to three more values. With
 * the slope at the start the first gives a step d, and d/s the change of the
 * slope: d s/(s - 2d) then leaves an error of order four in s. tr - i ti is
 * -1/gamma' and gr + i gi the X - iY at the root, both close to it. Returns 0
 * if a target does not converge. */
INLINE int projected(const edge_frame *f, const v2 (*x)[W], const v2 *a, const v2 *b, v2 *wr, v2 *wi, v2 *tr,
                     v2 *ti, v2 *gr, v2 *gi)
{
    const double h0 = f->end[1][0] - f->end[0][0], h1 = f->end[1][1] - f->end[0][1];
    v2 c0[2][W], sr[W], si[W], d2[W], dr[W], di[W], now[W], inv[W], u[2][W], v[2][W];
    const v2 (*z)[W] = (const v2 (*)[W])c0;
    EACH {
        c0[0][w] = f->c[0][0] - x[0][w]; c0[1][w] = f->c[1][0] - x[1][w];
        const v2 side = h0*(x[1][w] - f->end[0][1]) - h1*(x[0][w] - f->end[0][0]);
        wr[w] = a[w]; wi[w] = flip(b[w], negative(side));
    }
    for (int it = 0; it < 12; ++it) {
        newton(f, z, wr, wi, tr, ti, sr, si);
        EACH d2[w] = sr[w]*sr[w] + si[w]*si[w];
        for (int more = 0; more < 3; ++more) {
            HALVES divide(f->c[0], z[0] + h, wr + h, wi + h, u[0] + h, u[1] + h, 0, 0);
            HALVES divide(f->c[1], z[1] + h, wr + h, wi + h, v[0] + h, v[1] + h, 0, 0);
            EACH {
                const v2 g0 = u[0][w] - v[1][w], g1 = u[1][w] + v[0][w];
                gr[w] = u[0][w] + v[1][w]; gi[w] = u[1][w] - v[0][w];
                dr[w] = g0*tr[w] + g1*ti[w]; di[w] = g1*tr[w] - g0*ti[w];
                now[w] = dr[w]*dr[w] + di[w]*di[w];
            }
            /* the error left, 2 bow |d| times |s|^2 for the first d, where d is
             * below s/4, and else |s|, against 1e-12 |Im w| */
            i2 open = vdupq_n_s64(0);
            v2 order[W];
            EACH order[w] = d2[w];
            if (!more) {
                v2 pr[W], pi[W];
                EACH { pr[w] = sr[w] - 2*dr[w]; pi[w] = si[w] - 2*di[w]; inv[w] = 1/(pr[w]*pr[w] + pi[w]*pi[w]); }
                ALL(inv);
                EACH {
                    const i2 ok = (i2)(16*now[w] < d2[w]);
                    const v2 qr = (sr[w]*pr[w] + si[w]*pi[w])*inv[w], qi = (si[w]*pr[w] - sr[w]*pi[w])*inv[w];
                    const v2 er = dr[w]*qr - di[w]*qi, ei = dr[w]*qi + di[w]*qr;
                    dr[w] = pick(ok, er, dr[w]); di[w] = pick(ok, ei, di[w]);
                    order[w] = pick(ok, d2[w]*d2[w], d2[w]);
                }
            }
            EACH {
                wr[w] += dr[w]; wi[w] += di[w];
                open |= ~(i2)(4*f->bow2*(order[w]*now[w]) <= 1e-24*(wi[w]*wi[w]) + 1e-60);
            }
            if (!vmaxvq_u32((uint32x4_t)open)) return 1;
        }
    }
    return 0;
}

/* (pr + i pi) times (fr + i fi), and in n the turns by which the sum of the
 * two angles leaves (-pi, pi]. */
INLINE void turn(v2 *pr, v2 *pi, v2 fr, v2 fi, i2 *n)
{
    const i2 s = negative(*pi), q = negative(fi);
    const v2 r = *pr*fr - *pi*fi, i = *pr*fi + *pi*fr;
    const i2 now = negative(i);
    *n += (s & q & ~now) - (~s & ~q & now);
    *pr = r; *pi = i;
}

/* The sums over the nodes for half of the targets: lambda F, and those of
 * lambda/(t-w). e1(k,ids) and lambda have the leading dimension ld. */
INLINE void node_sums(const edge_frame *f, const int64_t *ids, const v2 *const x[3], const v2 *wr, const v2 *wi2, const double *t,
                      const double *e1, const double *lambda, int64_t ld, v2 *sum, v2 *lr, v2 *li)
{
    v2 s[3][H];
    const double *weights[2*H], *lambdas[2*H];
    HALF for (int i = 0; i < 3; ++i) s[i][w] = both(0);
    for (int i = 0; i < 2*H; ++i) { weights[i] = e1 + ld*ids[i]; lambdas[i] = lambda + ld*ids[i]; }
#pragma clang loop unroll(disable)
    for (int k = 0; k < N; ++k) {
        v2 rho[H], dw[H], ie[H], inv[H], cr[H], z[H];
        HALF {
            const v2 X = f->y[0][k] - x[0][w], Y = f->y[1][k] - x[1][w];
            z[w] = f->y[2][k] - x[2][w];
            rho[w] = X*X + Y*Y;
            cr[w] = X*f->dy[1][k] - Y*f->dy[0][k];
            dw[w] = t[k] - wr[w]; ie[w] = dw[w]*dw[w] + wi2[w];
        }
        TOGETHER(rho); TOGETHER(ie);
        HALF inv[w] = 1/(rho[w]*ie[w]);
        TOGETHER(inv);
        HALF {
            const v2 weight = {weights[2*w][k], weights[2*w + 1][k]}, l = {lambdas[2*w][k], lambdas[2*w + 1][k]};
            const v2 slope = cr[w]*(ie[w]*inv[w]), le = l*(rho[w]*inv[w]);
            s[0][w] += (weight*z[w])*slope; s[1][w] += le*dw[w]; s[2][w] += le;
        }
    }
    HALF { sum[w] = s[0][w]; lr[w] = s[1][w]; li[w] = s[2][w]; }
}

/* The sum over the edges of a target: the total and the angle of pr + i pi after
 * the turns. */
typedef struct { v2 p, rest; } target_sum;

/* Adds edge e for the targets ids(2 W). Returns 0 if a projected root does not
 * converge. A function of its own keeps its many vectors within reach of the
 * stack pointer. */
static __attribute__((noinline)) int batch(int64_t edges, int64_t e, const int64_t *ids, const double *tx, const edge_frame *f,
                                           const double *const axis[3], const double _Complex *seed, const double *t,
                                           const double *e1, const double *lambda, target_sum *sums)
{
    const v2 one = both(1);
    v2 total[W], pr[W], pi[W];
    i2 turns[W];
    EACH {
        const target_sum *a = sums + ids[2*w], *b = sums + ids[2*w + 1];
        pr[w] = vzip1q_f64(a->p, b->p); pi[w] = vzip2q_f64(a->p, b->p);
        total[w] = vzip1q_f64(a->rest, b->rest); turns[w] = vcvtq_s64_f64(vzip2q_f64(a->rest, b->rest));
    }
    {
        v2 x[3][W], a[W], b[W], wr[W], wi[W], wi2[W], c0[W], tr[W], ti[W], gr[W], gi[W], zw[2][W];
        EACH {
            const int64_t j0 = ids[2*w], j1 = ids[2*w + 1];
            const v2 d0 = (v2){tx[3*j0], tx[3*j1]} - f->s0[0], d1 = (v2){tx[3*j0 + 1], tx[3*j1 + 1]} - f->s0[1];
            const v2 d2 = (v2){tx[3*j0 + 2], tx[3*j1 + 2]} - f->s0[2];
            for (int k = 0; k < 3; ++k) x[k][w] = d0*axis[k][0] + d1*axis[k][1] + d2*axis[k][2];
            const v2 z0 = vld1q_f64((const double *)(seed + edges*j0 + e)), z1 = vld1q_f64((const double *)(seed + edges*j1 + e));
            a[w] = vzip1q_f64(z0, z1); b[w] = vzip2q_f64(z0, z1);
            c0[w] = f->c[2][0] - x[2][w];
        }
        if (!projected(f, (const v2 (*)[W])x, a, b, wr, wi, tr, ti, gr, gi)) return 0;
        /* right above a straight edge both sides give the same angle */
        EACH wi[w] = vbslq_f64(vdupq_n_u64(0x8000000000000000ull), wi[w], vmaxq_f64(vabsq_f64(wi[w]), both(1e-15)));
        HALVES divide(f->c[2], c0 + h, wr + h, wi + h, zw[0] + h, zw[1] + h, 0, 0);

        v2 sum[W], lr[W], li[W];
        EACH wi2[w] = wi[w]*wi[w];
        HALVES {
            const v2 *const xh[3] = {x[0] + h, x[1] + h, x[2] + h};
            node_sums(f, ids + 2*h, xh, wr + h, wi2 + h, t, e1 + N*e, lambda + N*e, N*edges, sum + h, lr + h, li + h);
        }
        /* c^2 = (w-z)(w-conj z) */
        v2 cr[W], ci[W], m[W];
        i2 near[W], any = vdupq_n_s64(0);
        EACH {
            const v2 ar = wr[w] - a[w];
            cr[w] = ar*ar - (wi[w] - b[w])*(wi[w] + b[w]); ci[w] = 2*(ar*wi[w]);
            near[w] = (i2)(cr[w]*cr[w] + ci[w]*ci[w] <= 1e-14*b[w]*b[w]);
            any |= near[w];
        }
        if (__builtin_expect(vmaxvq_u32((uint32x4_t)any) != 0, 0)) {
            /* The error of the roots is too large in that difference: Z(w)^2 g(w)^2
             * with (R^2)' = gamma' (X - iY) + 2 Z Z'. */
            v2 dz[2][W];
            HALVES divide(f->c[2], c0 + h, wr + h, wi + h, zw[0] + h, zw[1] + h, dz[0] + h, dz[1] + h);
            EACH {
                const v2 zr = zw[0][w], zi = zw[1][w], t0 = -2*tr[w], t1 = 2*ti[w], ar = wr[w] - a[w];
                const v2 br = zr*dz[0][w] - zi*dz[1][w], bi = zr*dz[1][w] + zi*dz[0][w];
                const v2 dr = gr[w] + (t0*br - t1*bi), di = gi[w] + (t0*bi + t1*br);
                const v2 qr = zr*zr - zi*zi, qi = 2*(zr*zi);
                const v2 hr = t0*ar - t1*wi[w], hi = t0*wi[w] + t1*ar;
                const v2 nr = hr*qr - hi*qi, ni = hr*qi + hi*qr;
                const v2 k = 1/(dr*dr + di*di);
                cr[w] = pick(near[w], k*(nr*dr + ni*di), cr[w]); ci[w] = pick(near[w], k*(ni*dr - nr*di), ci[w]);
            }
        }
        EACH m[w] = vsqrtq_f64(cr[w]*cr[w] + ci[w]*ci[w]);
        ALL(m);
        EACH m[w] = vsqrtq_f64(0.5*(m[w] + vabsq_f64(cr[w])) + 1e-300);
        ALL(m);
        EACH {
            const v2 wr0 = wr[w], wi0 = wi[w], b2 = b[w]*b[w], ls = li[w]*wi0;
            /* the root with a positive real part, for which P + c |t-z| does not
             * cancel, and the sign that takes it to c */
            const v2 other = 0.5*ci[w]/m[w];
            const i2 left = negative(cr[w]), down = negative(other);
            const v2 c1 = pick(left, vabsq_f64(other), m[w]), c2 = pick(left, flip(m[w], down), other);
            const i2 sign = negative(c1*zw[0][w] + c2*zw[1][w]);
            const v2 rest = sum[w] - flip(c1*ls + c2*lr[w], sign);
            const v2 u1 = -one - a[w], u2 = one - a[w], ur = wr0 - a[w];
            const v2 r1 = vsqrtq_f64(u1*u1 + b2), r2 = vsqrtq_f64(u2*u2 + b2);
            const v2 n1r = (ur*u1 + b2) + c1*r1, n1i = wi0*u1 + c2*r1, n2r = (ur*u2 + b2) + c1*r2, n2i = wi0*u2 + c2*r2;
            const v2 mr = (wr0*wr0 + wi2[w]) - one, mi = 2*wi0;
            const v2 qr = n1r*n2r + n1i*n2i, qi = n1i*n2r - n1r*n2i;
            const v2 tr = qr*mr - qi*mi, ti = flip(qi*mr + qr*mi, sign);
            /* the phase, on the branch of the side of w */
            const v2 g1r = f->end[0][0] - x[0][w], g1i = f->end[0][1] - x[1][w];
            const v2 g2r = f->end[1][0] - x[0][w], g2i = f->end[1][1] - x[1][w];
            const v2 gr_ = g2r*g1r + g2i*g1i, gi_ = g2i*g1r - g2r*g1i;
            const i2 below = negative(wi0), over = negative(gr_) & (negative(gi_) ^ below);
            turns[w] += (over & below) - (over & ~below);
            turn(&pr[w], &pi[w], gr_, gi_, &turns[w]);
            turn(&pr[w], &pi[w], tr, ti, &turns[w]);
            total[w] += rest;
        }
    }
    EACH {
        const v2 n = vcvtq_f64_s64(turns[w]);
        sums[ids[2*w]] = (target_sum){vzip1q_f64(pr[w], pi[w]), vzip1q_f64(total[w], n)};
        sums[ids[2*w + 1]] = (target_sum){vzip2q_f64(pr[w], pi[w]), vzip2q_f64(total[w], n)};
    }
    return 1;
}

/* Adds to ias(m) the pairs with route 4 of all edges of a GL8 boundary.
 * sx(3,stride_sx,edges) begin with the 8 nodes, ends(3,2,edges) are the ends,
 * seed(edges,m) the distance roots with Im > 0, e1(8,edges,m) the weights
 * of 1/R, |t-z| lambda/R with lambda(8,edges,m), leg(8,8) the map
 * to Legendre coefficients and t the nodes. The frame (a1, a2, qhat) is
 * orthonormal and right-handed.
 * Returns 0, or 1 with ias unchanged where a projected root does not converge. */
int solidangle16_swap_gl8_r64(int64_t m, int64_t edges, const double *tx, const double *sx, int64_t stride_sx,
                              const double *ends, const int64_t *route, const double _Complex *seed, const double *a1,
                              const double *a2, const double *qhat, const double *t, const double *leg, const double *e1,
                              const double *lambda, double *ias)
{
    if (m < 1) return 0;
    int64_t ids[m + 2*W];
    target_sum sums[m + 1];
    const double *const axis[3] = {a1, a2, qhat};
    for (int64_t j = 0; j <= m; ++j) sums[j] = (target_sum){{1, 0}, {0, 0}};
    for (int64_t e = 0; e < edges; ++e) {
        int64_t count = 0;
        for (int64_t j = 0; j < m; ++j) { ids[count] = j; count += route[edges*j + e] == 4; }
        if (!count) continue;
        for (int i = 0; i < 2*W; ++i) ids[count + i] = ids[count - 1];
        edge_frame f;
        edge_setup(sx + 3*stride_sx*e, ends + 6*e, axis, t, leg, &f);
        for (int64_t i0 = 0; i0 < count; i0 += 2*W)
            if (!batch(edges, e, ids + i0, tx, &f, axis, seed, t, e1, lambda, sums)) return 1;
    }
    for (int64_t j = 0; j < m; j += 2) {
        const target_sum *a = sums + j, *b = a + 1;
        const v2 r = -(angle(vzip2q_f64(a->p, b->p), vzip1q_f64(a->p, b->p)) + 6.28318530717958647693*vzip2q_f64(a->rest, b->rest))
                     - vzip1q_f64(a->rest, b->rest);
        ias[j] += r[0];
        if (j + 1 < m) ias[j + 1] += r[1];
    }
    return 0;
}

/* ---- Levels of Gauss panels. ---- */

/* n/2 pairs of nodes in the frame, with the derivatives times -w. */
INLINE void panels(const int n, int64_t m, const int64_t *ids, const double *tx, const double *s0, const double *const axis[3],
                   const v2 (*s)[5], double *ias)
{
    for (int64_t i = 0; i < m; ++i) {
        const double *x = tx + 3*ids[i], d0 = x[0] - s0[0], d1 = x[1] - s0[1], d2 = x[2] - s0[2];
        double y[3];
        for (int k = 0; k < 3; ++k) y[k] = d0*axis[k][0] + d1*axis[k][1] + d2*axis[k][2];
        v2 sum = both(0);
        for (int k = 0; k < n/2; ++k) {
            const v2 X = s[k][0] - y[0], Y = s[k][1] - y[1], Z = s[k][2] - y[2], r = vsqrtq_f64(X*X + Y*Y + Z*Z);
            sum += (X*s[k][4] - Y*s[k][3])/(r*(r - Z));
        }
        ias[ids[i]] += vaddvq_f64(sum);
    }
}

/* Adds to ias(m) the pairs with routes 0 to 3, -int (X Y' - Y X')/(R (R - Z)) dt
 * on the nq(4) nodes sx(3,sum(nq),edges) of the levels with the derivatives dx
 * and the weights wparam. m is 256 at most. Returns 0. */
int solidangle16_uniform_gl8_r64(int64_t m, int64_t edges, const double *tx, const int64_t *nq, const double *sx, const double *dx,
                                   const double *wparam, const int64_t *route, const double *a1, const double *a2,
                                   const double *qhat, double *ias)
{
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
            v2 s[n/2][5];
            for (int64_t k = 0; k < n; ++k)
                for (int i = 0; i < 3; ++i) {
                    s[k/2][i][k & 1] = (s0[3*k] - s0[0])*axis[i][0] + (s0[3*k + 1] - s0[1])*axis[i][1] + (s0[3*k + 2] - s0[2])*axis[i][2];
                    if (i < 2) s[k/2][3 + i][k & 1] = -w[k]*(d[3*k]*axis[i][0] + d[3*k + 1]*axis[i][1] + d[3*k + 2]*axis[i][2]);
                }
            switch (n) {
            case 8: panels(8, count[l], ids[l], tx, s0, axis, (const v2 (*)[5])s, ias); break;
            case 16: panels(16, count[l], ids[l], tx, s0, axis, (const v2 (*)[5])s, ias); break;
            case 24: panels(24, count[l], ids[l], tx, s0, axis, (const v2 (*)[5])s, ias); break;
            case 32: panels(32, count[l], ids[l], tx, s0, axis, (const v2 (*)[5])s, ias); break;
            default: panels((int)n, count[l], ids[l], tx, s0, axis, (const v2 (*)[5])s, ias);
            }
        }
    }
    return 0;
}
