/* The solid angle on order-4 edges, on 8 Gauss nodes, Apple ARM64 NEON: the
 * singularity swap, and at the end of the file the levels of Gauss panels.
 *
 * Seen along qhat from the target, the edge is gamma(t) = X + iY at height
 * Z(t). With rho = |gamma| and R the distance, the edge adds
 *   -int Im(gamma'/gamma) (1 + Z/R) dt.
 * The first part is the change of arg gamma, exact from the ends. The second
 * has the poles w and conj(w) of the projected root gamma(w) = 0 beside
 * the singularity of 1/R at z = a+ib. With G = Z H, H = |t-z|/R smooth,
 *   F = Im(gamma'/gamma) G = Im(c/(t-w)) + a smooth part,  c = Z(w) H(w),
 * so that the weights lambda of 1/|t-z| at the nodes give
 *   int F/|t-z| dt = sum lambda F + Im(c (J - sum lambda/(t-w))),
 *   J = int dt/((t-w) |t-z|).
 * J grows like the inverse of the distance, so Z(w) is exact, from the edge's
 * own polynomial, and only H(w) comes from the polynomial through the nodes.
 * This is the formula of order 16 in asvestas_solid_angle.f90: its weights of
 * 1/(|t-z| |t-w|^2) from the moments at the two roots, applied to G, are
 * sum lambda G/|t-w|^2 with the same correction for the pole. Order 8 has the same
 * in swap_gl8.c. Here the roots and weights of the pairs with route 4 come one
 * after the other, edge by edge, and both parts also give int t^k/R dt.
 *
 * The angles of a target multiply up as complex numbers over the edges, with
 * a count of the turns, and take one arctangent at the end. Eight targets go
 * together, and four or fewer that remain on an edge as four. Order 8 takes
 * sixteen through the divisions and square roots, but an order-4 patch has about
 * 13 of these pairs on an edge. */
#include <arm_neon.h>
#include <complex.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

typedef float64x2_t v2;
typedef int64x2_t i2;
enum { MOST = 4, N = 8 };   /* vectors of a batch, W = 4 or 2 of them; nodes */
#define INLINE static inline __attribute__((always_inline))
#define EACH _Pragma("clang loop unroll(full)") for (int w = 0; w < W; ++w)
/* Keeps the values of x together: clang would order the code one vector after
 * the other, and the core does not look ahead far enough to overlap them. */
#define TOGETHER(x) do { if (W == 4) __asm__ volatile("" : "+w"((x)[0]), "+w"((x)[1]), "+w"((x)[2]), "+w"((x)[3])); \
                         else __asm__ volatile("" : "+w"((x)[0]), "+w"((x)[1])); } while (0)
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
 * c, slopes dy of X and Y at the nodes, the ends, how far the polynomial misses
 * them, the square of the distance that is close to one, and a curvature bound. */
typedef struct { double s0[3], c[3][N], y[3][N], dy[2][N], end[2][3], gap[2][2], close, bow2, beta[N]; } edge_frame;

/* The levels need s0 and c alone. */
static void edge_setup(const double *sx, const double *ends, const double *const axis[3], const double *t,
                       const double *leg, int swap, edge_frame *f)
{
    for (int i = 0; i < 3; ++i) f->s0[i] = sx[i];
    for (int k = 0; k < 3; ++k) {
        double l[N] = {0};
        for (int j = 0; j < N; ++j) {
            double y = 0;
            for (int i = 0; i < 3; ++i) y += axis[k][i]*(sx[3*j + i] - sx[i]);
            for (int i = 0; i < N; ++i) l[i] += leg[N*j + i]*y;
            f->y[k][j] = y;
        }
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
 * f0 + i f1 = q1 w + (c0 - |w|^2 q2), for half of the targets. With d0 + i d1 also
 * its derivative. */
INLINE void divide(const int W, const double *c, const v2 *c0, const v2 *wr, const v2 *wi, v2 *f0, v2 *f1, v2 *d0, v2 *d1)
{
    v2 a2[MOST], p[MOST], q1[MOST], q2[MOST], e1[MOST], e2[MOST];
    EACH {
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
        EACH {
            const v2 q = (ci - p[w]*q2[w]) + a2[w]*q1[w], e = (q1[w] - p[w]*e2[w]) + a2[w]*e1[w];
            q2[w] = q1[w]; q1[w] = q;
            if (d0) { e2[w] = e1[w]; e1[w] = e; }
        }
        TOGETHER(q1);
        if (d0) TOGETHER(e1);
    }
    EACH { f0[w] = (c0[w] - p[w]*q2[w]) + wr[w]*q1[w]; f1[w] = wi[w]*q1[w]; }
    TOGETHER(f0); TOGETHER(f1);
    if (!d0) return;
    EACH { d0[w] = q1[w] - 2*((wi[w]*wi[w])*e2[w]); d1[w] = 2*(wi[w]*(e1[w] - wr[w]*e2[w])); }
    TOGETHER(d0); TOGETHER(d1);
}

/* One Newton step sr + i si on gamma; tr - i ti is then -1/gamma'. */
INLINE void newton(const int W, const edge_frame *f, const v2 (*c0)[MOST], v2 *wr, v2 *wi, v2 *tr, v2 *ti, v2 *sr, v2 *si)
{
    v2 u[2][MOST], v[2][MOST], du[2][MOST], dv[2][MOST], id[MOST];
    divide(W, f->c[0], c0[0], wr, wi, u[0], u[1], du[0], du[1]);
    divide(W, f->c[1], c0[1], wr, wi, v[0], v[1], dv[0], dv[1]);
    EACH {
        tr[w] = du[0][w] - dv[1][w]; ti[w] = du[1][w] + dv[0][w];
        id[w] = -1/(tr[w]*tr[w] + ti[w]*ti[w]);
    }
    TOGETHER(id);
    EACH {
        const v2 g0 = u[0][w] - v[1][w], g1 = u[1][w] + v[0][w];
        tr[w] *= id[w]; ti[w] *= id[w];
        sr[w] = g0*tr[w] + g1*ti[w]; si[w] = g1*tr[w] - g0*ti[w];
        wr[w] += sr[w]; wi[w] += si[w];
    }
    TOGETHER(wr); TOGETHER(wi);
}

/* The projected roots wr + i wi of the edge for targets x in the frame and
 * distance roots a + i b. The two are close on a surface that the edge bounds,
 * up to the side of the edge: Newton's method starts at a + i b or a - i b, by
 * the side of the chord, takes a full step s and up to three more values. With
 * the slope at the start the first gives a step d, and d/s the change of the
 * slope: d s/(s - 2d) then leaves an error of order four in s. tr - i ti is
 * -1/gamma' at the start of the steps. Returns 0 if a target does not converge. */
INLINE int projected(const int W, const edge_frame *f, const v2 (*x)[MOST], const v2 *a, const v2 *b, v2 *wr, v2 *wi)
{
    const double h0 = f->end[1][0] - f->end[0][0], h1 = f->end[1][1] - f->end[0][1];
    v2 c0[2][MOST], tr[MOST], ti[MOST], sr[MOST], si[MOST], d2[MOST], dr[MOST], di[MOST], now[MOST], inv[MOST], u[2][MOST], v[2][MOST];
    const v2 (*z)[MOST] = (const v2 (*)[MOST])c0;
    EACH {
        c0[0][w] = f->c[0][0] - x[0][w]; c0[1][w] = f->c[1][0] - x[1][w];
        const v2 side = h0*(x[1][w] - f->end[0][1]) - h1*(x[0][w] - f->end[0][0]);
        wr[w] = a[w]; wi[w] = flip(b[w], negative(side));
    }
    for (int it = 0; it < 12; ++it) {
        newton(W, f, z, wr, wi, tr, ti, sr, si);
        EACH d2[w] = sr[w]*sr[w] + si[w]*si[w];
        for (int more = 0; more < 3; ++more) {
            divide(W, f->c[0], z[0], wr, wi, u[0], u[1], 0, 0);
            divide(W, f->c[1], z[1], wr, wi, v[0], v[1], 0, 0);
            EACH {
                const v2 g0 = u[0][w] - v[1][w], g1 = u[1][w] + v[0][w];
                dr[w] = g0*tr[w] + g1*ti[w]; di[w] = g1*tr[w] - g0*ti[w];
                now[w] = dr[w]*dr[w] + di[w]*di[w];
            }
            /* the error left, 2 bow |d| times |s|^2 for the first d, where d is
             * below s/4, and else |s|, against 1e-12 |Im w| */
            i2 open = vdupq_n_s64(0);
            v2 order[MOST];
            EACH order[w] = d2[w];
            if (!more) {
                v2 pr[MOST], pi[MOST];
                EACH { pr[w] = sr[w] - 2*dr[w]; pi[w] = si[w] - 2*di[w]; inv[w] = 1/(pr[w]*pr[w] + pi[w]*pi[w]); }
                TOGETHER(inv);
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
                open |= ~(i2)(wr[w]*wr[w] + wi[w]*wi[w] <= both(1e4));    /* run away */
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

/* The sums over the nodes for the vectors h and up, with D = |t-z|, rho = |gamma|^2, G = Z H, H = D/R and w1 = D lambda: lambda G Im(gamma'/gamma),
 * lambda/(t-w), and beta H/(t-w), which is H at w up to the nodal polynomial. v are the weights w1/R of 1/R. */
INLINE void node_sums(const int W, const int h, const edge_frame *f, const int64_t *row, const v2 (*x)[MOST], const v2 *a, const v2 *b, const v2 *wr,
                      const v2 *wi2, const double *t, const double *w1, v2 (*sum)[MOST], v2 (*v)[MOST])
{
    row += 2*h; a += h; b += h; wr += h; wi2 += h;
    v2 s[5][MOST], b2[MOST];
    const double *weights[2*MOST];
    EACH { for (int i = 0; i < 5; ++i) s[i][w] = both(0); b2[w] = b[w]*b[w]; }
    for (int i = 0; i < 2*W; ++i) weights[i] = w1 + N*row[i];
#pragma clang loop unroll(disable)
    for (int k = 0; k < N; ++k) {
        v2 rho[MOST], dw[MOST], ie[MOST], inv[MOST], cr[MOST], z[MOST], d2[MOST], d[MOST], r[MOST];
        EACH {
            const v2 X = f->y[0][k] - x[0][h + w], Y = f->y[1][k] - x[1][h + w], da = t[k] - a[w];
            z[w] = f->y[2][k] - x[2][h + w];
            rho[w] = X*X + Y*Y; d2[w] = da*da + b2[w];
            cr[w] = X*f->dy[1][k] - Y*f->dy[0][k];
            dw[w] = t[k] - wr[w]; ie[w] = dw[w]*dw[w] + wi2[w];
            d[w] = vsqrtq_f64(d2[w]); r[w] = vsqrtq_f64(rho[w] + z[w]*z[w]);
        }
        TOGETHER(d); TOGETHER(r);
        EACH { ie[w] = d[w]*ie[w]; r[w] = r[w]*rho[w]; inv[w] = 1/(ie[w]*r[w]); }    /* D |t-w|^2, R rho */
        TOGETHER(inv);
        EACH {
            const v2 weight = {weights[2*w][k], weights[2*w + 1][k]}, part = weight*inv[w];
            const v2 le = part*r[w], over = part*ie[w], he = (f->beta[k]*inv[w])*(d2[w]*rho[w]);   /* over = w1/(R rho) */
            s[0][w] += over*(z[w]*cr[w]); s[1][w] += le*dw[w]; s[2][w] += le; s[3][w] += he*dw[w]; s[4][w] += he;
            v[k][h + w] = over*rho[w];
        }
    }
    EACH for (int i = 0; i < 5; ++i) sum[i][h + w] = s[i][w];
}

/* The sum over the edges of a target: the total and the angle of pr + i pi after
 * the turns. */
typedef struct { v2 p, rest; } target_sum;

/* Adds an edge for the targets ids(2 W), the pairs row(2 W) of its roots and weights. moments(stride,.) take int t^k/R dt. Returns 0 if a projected root does not
 * converge or is close to a vertex or a node. A function of its own keeps its many vectors within reach of the
 * stack pointer. */
INLINE int batch(const int W, const int64_t *ids, const int64_t *row, const double *tx, const edge_frame *f,
                                           const double *const axis[3], const double _Complex *seed, const double *t,
                                           const double *w1, target_sum *sums, int64_t stride, double unit, double *moments)
{
    const v2 one = both(1);
    v2 total[MOST], pr[MOST], pi[MOST];
    i2 turns[MOST];
    EACH {
        const target_sum *a = sums + ids[2*w], *b = sums + ids[2*w + 1];
        pr[w] = vzip1q_f64(a->p, b->p); pi[w] = vzip2q_f64(a->p, b->p);
        total[w] = vzip1q_f64(a->rest, b->rest); turns[w] = vcvtq_s64_f64(vzip2q_f64(a->rest, b->rest));
    }
    {
        v2 x[3][MOST], a[MOST], b[MOST], wr[MOST], wi[MOST], wi2[MOST];
        EACH {
            const int64_t j0 = ids[2*w], j1 = ids[2*w + 1];
            const v2 d0 = (v2){tx[3*j0], tx[3*j1]} - f->s0[0], d1 = (v2){tx[3*j0 + 1], tx[3*j1 + 1]} - f->s0[1];
            const v2 d2 = (v2){tx[3*j0 + 2], tx[3*j1 + 2]} - f->s0[2];
            for (int k = 0; k < 3; ++k) x[k][w] = d0*axis[k][0] + d1*axis[k][1] + d2*axis[k][2];
            const v2 z0 = vld1q_f64((const double *)(seed + row[2*w])), z1 = vld1q_f64((const double *)(seed + row[2*w + 1]));
            a[w] = vzip1q_f64(z0, z1); b[w] = vzip2q_f64(z0, z1);
        }
        if (!projected(W, f, (const v2 (*)[MOST])x, a, b, wr, wi)) return 0;
        /* right above a straight edge both sides give the same angle */
        EACH wi[w] = vbslq_f64(vdupq_n_u64(0x8000000000000000ull), wi[w], vmaxq_f64(vabsq_f64(wi[w]), both(1e-15)));
        /* The way from the ends of the polynomial, V + g, to the vertices V counts with
         * 1 + Z/R, and the phase below has it with 1. Close to a vertex, or with w close to
         * a node, the plain code. */
        v2 way[MOST];
        i2 close = vdupq_n_s64(0), low = close;
        EACH { way[w] = both(0); low |= (i2)(vabsq_f64(wi[w]) < 1e-3); }
        if (__builtin_expect(vmaxvq_u32((uint32x4_t)low) != 0, 0))
            for (int k = 0; k < N; ++k) EACH close |= (i2)((t[k] - wr[w])*(t[k] - wr[w]) + wi[w]*wi[w] < 1e-6);
#pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
            v2 r2[MOST], dot[MOST], cross[MOST], height[MOST], inv[MOST];
            EACH {
                const v2 X = f->end[j][0] - x[0][w], Y = f->end[j][1] - x[1][w], Z = f->end[j][2] - x[2][w], V2 = X*X + Y*Y;
                close |= (i2)(V2 < f->close);
                r2[w] = V2 + Z*Z; dot[w] = V2 + (X*f->gap[j][0] + Y*f->gap[j][1]);
                cross[w] = Y*f->gap[j][0] - X*f->gap[j][1]; height[w] = j ? Z : -Z;
            }
            EACH r2[w] = vsqrtq_f64(r2[w]);
            TOGETHER(r2);
            EACH inv[w] = 1/(dot[w]*r2[w]);
            TOGETHER(inv);
            EACH {
                const v2 u = cross[w]*(r2[w]*inv[w]); /* below 0.01, the tangent of the angle */
                way[w] += (height[w]*(dot[w]*inv[w]))*(u - (u*u)*(u*(1./3)));
            }
        }
        if (__builtin_expect(vmaxvq_u32((uint32x4_t)close) != 0, 0)) return 0;

        v2 sum[5][MOST], v[N][MOST];
        EACH wi2[w] = wi[w]*wi[w];
#pragma clang loop unroll(full)
        for (int h = 0; h < W; h += 2) node_sums(2, h, f, row, (const v2 (*)[MOST])x, a, b, wr, wi2, t, w1, sum, v);
        /* the height at w, from the edge's own polynomial */
        v2 c0[MOST], zr[MOST], zi[MOST];
        EACH c0[w] = f->c[2][0] - x[2][w];
        divide(W, f->c[2], c0, wr, wi, zr, zi, 0, 0);
        /* int t^k/R dt from the nodes in pairs -t and t */
        EACH {
            v2 u[4] = {both(0), both(0), both(0), both(0)};
#pragma clang loop unroll(full)
            for (int k = 0; k < N/2; ++k) {
                const double p = t[N - 1 - k], p2 = p*p;
                const v2 even = v[N - 1 - k][w] + v[k][w], odd = (v[N - 1 - k][w] - v[k][w])*p;
                u[0] += even; u[1] += odd; u[2] += even*p2; u[3] += odd*p2;
            }
            double *m0 = moments + stride*ids[2*w], *m1 = moments + stride*ids[2*w + 1];
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; k += 2) {
                vst1q_f64(m0 + k, unit*vzip1q_f64(u[k], u[k + 1])); vst1q_f64(m1 + k, unit*vzip2q_f64(u[k], u[k + 1]));
            }
        }
        /* J = 2 [v S(d v^2)] from t = 1 to t = -1, S(x) = sum x^k/(2k+1), with d = (w-z)(w-conj z), v = 1/(b + (w-a) u) and
         * u = s/(|s-ib| + b), s = t-a, as for the moments at two roots in ssqmoments16. Seven terms for |d| up to 0.04 b^2, and 14
         * up to 0.15 b^2, leave 1e-11 and 1e-13. */
        v2 jr[MOST], ji[MOST], dr[MOST], di[MOST];
        i2 wide[MOST], any = vdupq_n_s64(0), more = any;
        EACH {
            const v2 ur = wr[w] - a[w], b2 = b[w]*b[w];
            dr[w] = ur*ur - (wi[w] - b[w])*(wi[w] + b[w]); di[w] = 2*(ur*wi[w]);
            wide[w] = (i2)(dr[w]*dr[w] + di[w]*di[w] > 0.0225*(b2*b2)); any |= wide[w];
            more |= (i2)(dr[w]*dr[w] + di[w]*di[w] > 1.6e-3*(b2*b2));
            jr[w] = ji[w] = both(0);
        }
        const int few = !vmaxvq_u32((uint32x4_t)more);
#pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
            v2 s[MOST], r[MOST], den[MOST], er[MOST], ei[MOST], xr[MOST], xi[MOST], p[MOST], q[MOST];
            EACH { s[w] = (2*j - 1) - a[w]; r[w] = vsqrtq_f64(s[w]*s[w] + b[w]*b[w]); }
            TOGETHER(r);
            /* times r + b: v = (r+b)/(b (r+b) + (w-a) s) */
            EACH {
                r[w] += b[w]; er[w] = b[w]*r[w] + (wr[w] - a[w])*s[w]; ei[w] = wi[w]*s[w];
                den[w] = r[w]/(er[w]*er[w] + ei[w]*ei[w]);
            }
            TOGETHER(den);
            EACH {
                er[w] *= den[w]; ei[w] *= -den[w];
                const v2 v2r = er[w]*er[w] - ei[w]*ei[w], v2i = 2*(er[w]*ei[w]);
                xr[w] = dr[w]*v2r - di[w]*v2i; xi[w] = dr[w]*v2i + di[w]*v2r;
                p[w] = q[w] = both(0);
            }
            for (int k = few ? 6 : 13; k >= 0; --k) {
                const v2 ck = both(1./(2*k + 1));
                EACH { const v2 n = (ck + xr[w]*p[w]) - xi[w]*q[w]; q[w] = xr[w]*q[w] + xi[w]*p[w]; p[w] = n; }
                TOGETHER(p); TOGETHER(q);
            }
            const double sign = j ? -2 : 2;
            EACH { jr[w] += sign*(er[w]*p[w] - ei[w]*q[w]); ji[w] += sign*(er[w]*q[w] + ei[w]*p[w]); }
        }
        /* Off the surface d is not small. There c J, c^2 = d, is the difference of log((P + c |t-z|)/(t-w)) between the ends, with
         * P = (w-a)(t-a) + b^2 and the c of positive real part, for which nothing cancels. P takes b^2 as d - (w-a)^2, which fits c
         * also where b is rounding. */
        if (vmaxvq_u32((uint32x4_t)any)) EACH {
            const v2 ur = wr[w] - a[w], wi0 = wi[w], b2 = b[w]*b[w], s1 = -one - a[w], s2 = one - a[w];
            const v2 m = vsqrtq_f64(dr[w]*dr[w] + di[w]*di[w]), root = vsqrtq_f64(0.5*(m + vabsq_f64(dr[w])) + 1e-300);
            const v2 other = 0.5*di[w]/root;
            const i2 left = negative(dr[w]);
            const v2 c1 = pick(left, vabsq_f64(other), root), c2 = pick(left, flip(root, negative(other)), other);
            const v2 br = dr[w] - (ur*ur - wi0*wi0), bi = di[w] - 2*(ur*wi0);
            const v2 r1 = vsqrtq_f64(s1*s1 + b2), r2 = vsqrtq_f64(s2*s2 + b2);
            const v2 n1r = (ur*s1 + br) + c1*r1, n1i = (wi0*s1 + bi) + c2*r1, n2r = (ur*s2 + br) + c1*r2, n2i = (wi0*s2 + bi) + c2*r2;
            const v2 mr = (wr[w]*wr[w] + wi2[w]) - one, mi = 2*wi0, qr = n1r*n2r + n1i*n2i, qi = n1i*n2r - n1r*n2i;
            const v2 e1 = one + wr[w], e2 = one - wr[w];
            const v2 q = ((n1r*n1r + n1i*n1i)*(e2*e2 + wi2[w]))/((n2r*n2r + n2i*n2i)*(e1*e1 + wi2[w]));
            const v2 lr = 0.5*(v2){log(q[0]), log(q[1])}, li = angle(qi*mr + qr*mi, qr*mr - qi*mi);
            jr[w] = pick(wide[w], (lr*c1 + li*c2)/m, jr[w]); ji[w] = pick(wide[w], (li*c1 - lr*c2)/m, ji[w]);
        }
        EACH {
            const v2 wr0 = wr[w], wi0 = wi[w];
            /* c = Z(w) H(w), with the nodal polynomial nr + i ni at w, less its sign */
            const v2 sr = wr0*wr0 - wi2[w], si = 2*(wr0*wi0);
            v2 nr = -one, ni = both(0);
#pragma clang loop unroll(full)
            for (int k = 0; k < N/2; ++k) { const v2 fr = sr - t[k]*t[k], q = nr*fr - ni*si; ni = nr*si + ni*fr; nr = q; }
            const v2 hi0 = wi0*sum[4][w], hr = nr*sum[3][w] - ni*hi0, hi = nr*hi0 + ni*sum[3][w];
            const v2 cr = hr*zr[w] - hi*zi[w], ci = hr*zi[w] + hi*zr[w];
            const v2 rest = sum[0][w] + (cr*(ji[w] - wi0*sum[2][w]) + ci*(jr[w] - sum[1][w])) + way[w];
            /* the phase, on the branch of the side of w */
            const v2 g1r = f->end[0][0] - x[0][w], g1i = f->end[0][1] - x[1][w];
            const v2 g2r = f->end[1][0] - x[0][w], g2i = f->end[1][1] - x[1][w];
            const v2 gr_ = g2r*g1r + g2i*g1i, gi_ = g2i*g1r - g2r*g1i;
            const i2 below = negative(wi0), over = negative(gr_) & (negative(gi_) ^ below);
            turns[w] += (over & below) - (over & ~below);
            turn(&pr[w], &pi[w], gr_, gi_, &turns[w]);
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

#define BATCH(name, W) static __attribute__((noinline)) int name(const int64_t *ids, const int64_t *row, const double *tx, const edge_frame *f, \
    const double *const axis[3], const double _Complex *seed, const double *t, const double *w1, target_sum *sums, int64_t stride, double unit, \
    double *moments) { return batch(W, ids, row, tx, f, axis, seed, t, w1, sums, stride, unit, moments); }
BATCH(eight, 4)
BATCH(four, 2)

enum { POWERS = 8, TWO = 2+2*POWERS, BLOCK = 256 };
/* Two nodes on one side of the middle: x(t) = (p, q, a) in the frame, |x|^2,
 * and w dx/dt as cp = -w dq, cq = w dp and own = p cp + q cq. */
typedef struct { v2 p, q, a, norm, cp, cq, own; } node_two;

/* The targets of one level, one at a time:
 *   the solid angle's edge integral, of (x-y) x dx . (-qhat)/(R (R - qhat.(x-y))),
 * and int t^k/R dt, k = 0:3, from the same R, with depth 1 also int t^k/R^3 dt
 * and with depth 2 int t^k/R^5 dt, k = 0:more-1. R^2 is |x|^2+|y|^2-2 x.y: the
 * level keeps the target y away from the nodes. The nodes come by fours, -t and t for
 * two t; half = nodes/4. */
static inline __attribute__((always_inline))
void uniform_targets(const int half, const int depth, const int more, int64_t n, const int64_t *ids, const node_two (*node)[2], const double *uniform,
                     const double (*frame)[BLOCK], const double *shift, int64_t stride, double unit, double *ias, double *moments)
{
    for (int64_t i = 0; i < n; ++i) {
        const int64_t j = ids[i];
        const double yp = frame[0][j]-shift[0], yq = frame[1][j]-shift[1], ya = frame[2][j]-shift[2];
        const v2 square = vdupq_n_f64(yp*yp+yq*yq+ya*ya), a = vdupq_n_f64(ya), minus2 = {-2*yp, -2*yq}, pq = {yp, yq};
        v2 angle = vdupq_n_f64(0), m0 = angle, m1 = angle, m2 = angle, m3 = angle, inverses[half][2];
        #pragma GCC unroll 8
        for (int k = 0; k < half; ++k) {
            const double *w = uniform+TWO*k+2;
            v2 *over = inverses[k];
            #pragma GCC unroll 2
            for (int side = 0; side < 2; ++side) {
                const node_two *x = node[k]+side;
                const v2 along = vfmaq_n_f64(vaddq_f64(square, x->norm), x->a, -2*ya);
                const v2 r = vsqrtq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(along, x->p, minus2, 0), x->q, minus2, 1));
                const v2 gap = vaddq_f64(vsubq_f64(r, x->a), a), inverse = vdivq_f64(vdupq_n_f64(1), vmulq_f64(r, gap));
                over[side] = vmulq_f64(inverse, gap);
                angle = vfmaq_f64(angle, vfmsq_laneq_f64(vfmsq_laneq_f64(x->own, x->cp, pq, 0), x->cq, pq, 1), inverse);
            }
            const v2 even = vaddq_f64(over[1], over[0]), odd = vsubq_f64(over[1], over[0]);
            m0 = vfmaq_f64(m0, even, vld1q_f64(w)); m1 = vfmaq_f64(m1, odd, vld1q_f64(w+2));
            m2 = vfmaq_f64(m2, even, vld1q_f64(w+4)); m3 = vfmaq_f64(m3, odd, vld1q_f64(w+6));
        }
        double *u = moments+stride*j;
        ias[j] += vaddvq_f64(angle);
        vst1q_f64(u, vmulq_n_f64(vpaddq_f64(m0, m1), unit)); vst1q_f64(u+2, vmulq_n_f64(vpaddq_f64(m2, m3), unit));
        if (!depth) continue;
        v2 high[2][POWERS];
        #pragma GCC unroll 2
        for (int d = 0; d < depth; ++d)
            #pragma GCC unroll 8
            for (int l = 0; l < more; ++l) high[d][l] = vdupq_n_f64(0);
        #pragma GCC unroll 8
        for (int k = 0; k < half; ++k) {
            const double *w = uniform+TWO*k+2;
            const v2 a0 = inverses[k][0], a1 = inverses[k][1], b0 = vmulq_f64(a0, a0), b1 = vmulq_f64(a1, a1);
            v2 c0 = vmulq_f64(a0, b0), c1 = vmulq_f64(a1, b1);
            #pragma GCC unroll 2
            for (int d = 0; d < depth; ++d) {
                const v2 even = vaddq_f64(c1, c0), odd = vsubq_f64(c1, c0);
                #pragma GCC unroll 4
                for (int l = 0; l < more; l += 2) {
                    high[d][l] = vfmaq_f64(high[d][l], even, vld1q_f64(w+2*l));
                    high[d][l+1] = vfmaq_f64(high[d][l+1], odd, vld1q_f64(w+2*l+2));
                }
                c0 = vmulq_f64(c0, b0); c1 = vmulq_f64(c1, b1);
            }
        }
        double power = unit;
        #pragma GCC unroll 2
        for (int d = 0; d < depth; ++d) {
            power *= unit*unit;
            #pragma GCC unroll 4
            for (int l = 0; l < more; l += 2) vst1q_f64(u+4+more*d+l, vmulq_n_f64(vpaddq_f64(high[d][l], high[d][l+1]), power));
        }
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
 * Returns 0, or 1 with ias unchanged for too many targets, and where a projected
 * root does not converge or is close to a vertex or a node. */
int solidangle16_swap_gl4_r64(int64_t m, int64_t edges, const double *tx, const double *sx, const double *ends,
                              const int64_t *route, const int64_t *first, const double _Complex *seed, const double *a1,
                              const double *a2, const double *qhat, const double *t, const double *leg, const double *w1,
                              const int64_t *nq, const double *uniform, int64_t nm, double scale, double *moments, double *ias)
{
    if (m > BLOCK) return 1;
    const double *const axis[3] = {a1, a2, qhat};
    const double unit = 1/scale;
    int64_t row[8], swaps = 0;
    double frame[3][BLOCK], plain[BLOCK];   /* the targets from the first node of the patch */
    target_sum sums[BLOCK + 1];
    for (int64_t j = 0; j < m; ++j) {
        for (int k = 0; k < 3; ++k)
            frame[k][j] = (tx[3*j] - sx[0])*axis[k][0] + (tx[3*j + 1] - sx[1])*axis[k][1] + (tx[3*j + 2] - sx[2])*axis[k][2];
        plain[j] = 0; sums[j] = (target_sum){{1, 0}, {0, 0}};
    }
    edge_frame f;
    for (int k = 0; k < N; ++k) {
        double d = 1;
        for (int j = 0; j < N; ++j) if (j != k) d *= t[k] - t[j];
        f.beta[k] = 1/d;
    }
    int64_t lists[edges][5][BLOCK + 8], counts[edges][5];
    for (int64_t e = 0; e < edges; ++e) for (int l = 0; l < 5; ++l) counts[e][l] = 0;
    for (int64_t j = 0; j < m; ++j)
        for (int64_t e = 0; e < edges; ++e) { const int64_t l = route[edges*j + e]; lists[e][l][counts[e][l]++] = j; }
    for (int64_t e = 0; e < edges; ++e) {
        int64_t (*const ids)[BLOCK + 8] = lists[e], *const count = counts[e];
        edge_setup(sx + 3*N*e, ends + 6*e, axis, t, leg, count[4] > 0, &f);
        for (int64_t i = 0; i < count[4]; i += 8) {
            for (int64_t k = i; k < i + 8; ++k) {
                row[k - i] = first[e] + (k < count[4] ? k : count[4] - 1);
                if (k >= count[4]) ids[4][k] = ids[4][count[4] - 1];
            }
            if (!(count[4] - i > 4 ? eight : four)(ids[4] + i, row, tx, &f, axis, seed, t, w1, sums, nm*edges, unit, moments + nm*e)) return 1;
        }
        swaps += count[4];
        if (count[4] == m) continue;
        double shift[3];
        for (int k = 0; k < 3; ++k)
            shift[k] = f.c[k][0] + (f.s0[0] - sx[0])*axis[k][0] + (f.s0[1] - sx[1])*axis[k][1] + (f.s0[2] - sx[2])*axis[k][2];
        const double *rule = uniform;
        for (int l = 0; l < 4; rule += TWO*(nq[l++]/4)) {
            const int64_t half = nq[l]/4;
            if (!count[l]) continue;
            node_two node[half][2];
            for (int64_t k = 0; k < half; ++k) {
                const double *w = rule + TWO*k;
                const v2 t1 = vld1q_f64(w), w0 = vld1q_f64(w + 2), t2 = t1*t1, wt = w0*t1;
                v2 slope[2][2];
                for (int c = 0; c < 3; ++c) {
                    const double *g = f.c[c];
                    const v2 even = t2*(g[2] + t2*(g[4] + t2*g[6])), odd = t1*(g[1] + t2*(g[3] + t2*(g[5] + t2*g[7])));
                    (&node[k][0].p)[c] = even - odd; (&node[k][1].p)[c] = even + odd;
                    if (c == 2) break;
                    const v2 de = wt*(2*g[2] + t2*(4*g[4] + t2*(6*g[6]))), od = w0*(g[1] + t2*(3*g[3] + t2*(5*g[5] + t2*(7*g[7]))));
                    slope[0][c] = od - de; slope[1][c] = od + de;
                }
                for (int side = 0; side < 2; ++side) {
                    node_two *x = node[k] + side;
                    x->cp = -slope[side][1]; x->cq = slope[side][0];
                    x->norm = x->p*x->p + x->q*x->q + x->a*x->a;
                    x->own = x->p*x->cp + x->q*x->cq;
                }
            }
#define LEVEL(n, depth, more) uniform_targets(n, depth, more, count[l], ids[l], (const node_two (*)[2])node, rule, (const double (*)[BLOCK])frame, shift, nm*edges, unit, plain, moments + nm*e)
#define TARGETS(n) do { if (nm == 4) LEVEL(n, 0, 0); else if (nm == 10) LEVEL(n, 1, 6); else if (nm == 16) LEVEL(n, 2, 6); else LEVEL(n, 2, 8); } while (0)
            switch (half) {
            case 2: TARGETS(2); break;
            case 4: TARGETS(4); break;
            case 6: TARGETS(6); break;
            case 8: TARGETS(8); break;
            default: TARGETS((int)half);
            }
#undef TARGETS
#undef LEVEL
        }
    }
    for (int64_t j = 0; j < m; ++j) ias[j] += plain[j];
    if (!swaps) return 0;
    sums[m] = sums[m - 1];
    for (int64_t j = 0; j < m; j += 2) {
        const target_sum *a = sums + j, *b = a + 1;
        const v2 r = -(angle(vzip2q_f64(a->p, b->p), vzip1q_f64(a->p, b->p)) + 6.28318530717958647693*vzip2q_f64(a->rest, b->rest))
                     - vzip1q_f64(a->rest, b->rest);
        ias[j] += r[0];
        if (j + 1 < m) ias[j + 1] += r[1];
    }
    return 0;
}
