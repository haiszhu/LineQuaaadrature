/* Weights at the nodes of order-8 edges for the integrals over 1/R^3 and 1/R^5
 * in the derivatives of the Laplace and Stokes layers, FP64: the order-8
 * counterpart of lap3d_edge_weights.f90. They take the levels, roots, weights
 * and remainders of linepot8_build_ssq_weights_r64: rfc(3,m), root(3,m),
 * correction((power-1)/2,3,m) and weff1, weff3 and weff5(8,3,m), and the nodes
 * t(8) of an edge with their barycentric weights lambda(8). */
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef double v2 __attribute__((vector_size(16)));
#define INLINE static inline __attribute__((always_inline))
#define ZIP(a, b, i) __builtin_shufflevector((a), (b), (i), (i) + 2)
enum { G = 8, GMAX = G };
enum { DLPN = 4, DLPNN = 5, STO_DLP = 10, STO_SLP = 11, STO_SLPN = 12, STO_DLPN = 13 };

INLINE v2 both(double a) { return (v2){a, a}; }
INLINE v2 load(const double *p) { v2 v; memcpy(&v, p, sizeof v); return v; }
INLINE void store(double *p, v2 v) { memcpy(p, &v, sizeof v); }

/* ---- The weights of the edge tensors. ----
 * With r = y-x and R = |r|, V = r/R^3, Q = r r/R^3 and T = r r r/R^5, a the
 * target normal: Q for the Stokes DLP, Q a for the traction of the SLP, V, Q a
 * and T a for that of the DLP. The Laplace DLPn takes V, by node, and the DLPnn V
 * and the traceless 3 r r/R^5 - I/R^3. */
INLINE int tensors(int ikernel)
{
    return ikernel == STO_SLP ? 0 : ikernel == STO_DLP ? 6 : ikernel == STO_SLPN || ikernel == DLPN ? 3 : ikernel == DLPNN ? 9 : 12;
}
/* The kernels with 1/R^5. */
INLINE int quintic(int ikernel) { return ikernel == STO_DLPN || ikernel == DLPNN; }

/* sum_i (re_i + i im_i) f_i as a pair */
INLINE v2 csum(int n, const v2 *re, const v2 *im, const v2 *f)
{
    v2 p = re[0]*f[0], q = im[0]*f[0];
    for (int i = 1; i < n; ++i) { p += re[i]*f[i]; q += im[i]*f[i]; }
    return ZIP(p, q, 0) + ZIP(p, q, 1);
}

INLINE v2 vsqrt(v2 a)
{
#if defined(__aarch64__)
    v2 r;
    __asm__("fsqrt %0.2d, %1.2d" : "=w"(r) : "w"(a));
    return r;
#else
    return (v2){sqrt(a[0]), sqrt(a[1])};
#endif
}

/* Two complex numbers. */
typedef struct { v2 re, im; } c2;
INLINE c2 cmul(c2 a, c2 b) { return (c2){a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re}; }
INLINE c2 cadd(c2 a, c2 b) { return (c2){a.re + b.re, a.im + b.im}; }
INLINE c2 cscale(v2 s, c2 a) { return (c2){s*a.re, s*a.im}; }
INLINE c2 ctwo(const v2 *a, const v2 *b) { return (c2){ZIP(*a, *b, 0), ZIP(*a, *b, 1)}; }
/* a^{3/2} on the principal branch. a is near the positive axis, so both
 * branches of the root meet the rounding error there. */
INLINE c2 cpow3(c2 a)
{
    typedef int64_t i2 __attribute__((vector_size(16)));
    const i2 left = (i2)(a.re < 0), sign = (i2){INT64_MIN, INT64_MIN};
    const v2 r = vsqrt(a.re*a.re + a.im*a.im), t = vsqrt(0.5*(r + (v2)((i2)a.re & ~sign))), q = 0.5*a.im/t;
    const c2 b = {(v2)(((i2)t & ~left) | ((i2)q & ~sign & left)), (v2)(((i2)q & ~left) | (((i2)t | ((i2)a.im & sign)) & left))};
    return cmul(a, b);
}

/* The edge nodes: y by edge and component, the parameters t in ascending
 * order, the midpoints between them and the barycentric weights lambda. */
typedef struct { v2 y[3][3][GMAX/2], t[GMAX/2], half[GMAX/2], lambda[GMAX/2]; } edge_nodes;

/* One edge and target: r and r.a, R^2, l_i(z) and l_i'(z), and at z the
 * values of r, r.a and H = R^2/|t-z|^2, then their derivatives. */
typedef struct {
    v2 r[4][GMAX/2], r2[GMAX/2], lr[GMAX/2], li[GMAX/2], dr[GMAX/2], di[GMAX/2], z[5], dz[5];
    v2 ir[GMAX/2], ii[GMAX/2], hn[GMAX/2];   /* 1/(z-t) and H at the nodes */
} edge_pair;

INLINE void pair_nodes(int nv, const edge_nodes *q, int e, const double *x, const double *a, edge_pair *s)
{
    for (int i = 0; i < nv; ++i) {
        for (int c = 0; c < 3; ++c) s->r[c][i] = q->y[e][c][i] - x[c];
        s->r2[i] = s->r[0][i]*s->r[0][i] + s->r[1][i]*s->r[1][i] + s->r[2][i]*s->r[2][i];
        s->r[3][i] = a[0]*s->r[0][i] + a[1]*s->r[1][i] + a[2]*s->r[2][i];
    }
}

/* The values at the root z = zr + i zi. */
INLINE void pair_root(int nv, const edge_nodes *q, const double *a, double zr, double zi, edge_pair *s)
{
    enum { V = GMAX/2 };
    v2 ir[V], ii[V], hn[V], lr[V], li[V], pr = both(0), pi = pr;
    for (int i = 0; i < nv; ++i) {
        const v2 u = zr - q->t[i], d = 1/(u*u + zi*zi);
        s->ir[i] = ir[i] = u*d; s->ii[i] = ii[i] = -zi*d;
        s->hn[i] = hn[i] = s->r2[i]*d;
        lr[i] = q->lambda[i]*ir[i]; li[i] = q->lambda[i]*ii[i];
        pr += lr[i]; pi += li[i];
    }
    const v2 o = ZIP(pr, pi, 0) + ZIP(pr, pi, 1);
    const double oo = 1/(o[0]*o[0] + o[1]*o[1]), o0 = o[0]*oo, o1 = -o[1]*oo;
    for (int i = 0; i < nv; ++i) {
        const v2 p = lr[i]*o0 - li[i]*o1;
        s->li[i] = li[i] = lr[i]*o1 + li[i]*o0;
        s->lr[i] = lr[i] = p;
    }
    for (int c = 0; c < 3; ++c) s->z[c] = csum(nv, lr, li, s->r[c]);
    /* Restore r(z).r(z) = 0: the real part at right angles to the imaginary one, and as long. */
    double ab = 0, bb = 0, aa = 0;
    for (int c = 0; c < 3; ++c) { ab += s->z[c][0]*s->z[c][1]; bb += s->z[c][1]*s->z[c][1]; }
    for (int c = 0; c < 3; ++c) { s->z[c][0] -= ab/bb*s->z[c][1]; aa += s->z[c][0]*s->z[c][0]; }
    for (int c = 0; c < 3; ++c) s->z[c][0] *= sqrt(bb/fmax(aa, 1e-32*bb));
    s->z[3] = a[0]*s->z[0] + a[1]*s->z[1] + a[2]*s->z[2];
    s->z[4] = csum(nv, lr, li, hn);
}

/* The derivatives there. Those of the l_i sum to zero: that of the node next
 * to z comes from the others, so no digits are lost. */
INLINE void pair_slope(int nv, const edge_nodes *q, int e, const double *x, const double *a, double zr, edge_pair *s)
{
    enum { V = GMAX/2 };
    typedef int64_t i2 __attribute__((vector_size(16)));
    const v2 *lr = s->lr, *li = s->li, *ir = s->ir, *ii = s->ii;
    v2 dr[V], di[V], pr = both(0), pi = pr;
    i2 other[V], at = {0, 0};
    for (int i = 0; i < nv; ++i) {
        pr += lr[i]*ir[i] - li[i]*ii[i];
        pi += lr[i]*ii[i] + li[i]*ir[i];
        at -= (i2)(zr > q->half[i]);
    }
    const v2 w = ZIP(pr, pi, 0) + ZIP(pr, pi, 1);
    const int64_t next = at[0] + at[1];
    pr = pi = both(0);
    for (int i = 0; i < nv; ++i) {
        const v2 p = w[0] - ir[i], t = w[1] - ii[i];
        other[i] = (i2){2*i, 2*i + 1} != (i2){next, next};
        dr[i] = (v2)((i2)(lr[i]*p - li[i]*t) & other[i]);
        di[i] = (v2)((i2)(lr[i]*t + li[i]*p) & other[i]);
        pr += dr[i]; pi += di[i];
    }
    const v2 rest = ZIP(pr, pi, 0) + ZIP(pr, pi, 1);
    for (int c = 0; c < 3; ++c) {
        const double rn = ((const double *)q->y[e][c])[next] - x[c];
        v2 f[V];
        for (int i = 0; i < nv; ++i) f[i] = s->r[c][i] - rn;
        s->dz[c] = csum(nv, dr, di, f);
    }
    s->dz[3] = a[0]*s->dz[0] + a[1]*s->dz[1] + a[2]*s->dz[2];
    for (int i = 0; i < nv; ++i) {
        s->dr[i] = dr[i] = (v2)((i2)dr[i] | ((i2)both(-rest[0]) & ~other[i]));
        s->di[i] = di[i] = (v2)((i2)di[i] | ((i2)both(-rest[1]) & ~other[i]));
    }
    s->dz[4] = csum(nv, dr, di, s->hn);
}

/* The remainder of an integrand M |t-z|^-5 is
 *   Im((K5 - Im eta/Im z) M(z) + eta M'(z))/Im z,  eta = K3/(2i Im z),
 * and that of M |t-z|^-3 is Im(K3 M(z))/Im z. M is l_i(t) times a product of
 * components of r and a power of H, each interpolated to z from the nodes. For
 * two pairs these are the factors left once l_i and the r's are taken out: c3
 * for |t-z|^-3, and k of the value and c5 of the derivative for |t-z|^-5. */
INLINE void pair_powers(int all, const edge_pair *s0, const edge_pair *s1, v2 zi, c2 K3, c2 K5, c2 *c3, c2 *k, c2 *c5)
{
    const c2 h = ctwo(&s0->z[4], &s1->z[4]);
    const v2 iz = 1/zi, hh = 1/(h.re*h.re + h.im*h.im);
    const c2 h1 = {h.re*hh, -h.im*hh}, h3 = cpow3(h1);
    *c3 = cscale(iz, cmul(K3, h3));
    if (!all) return;
    const v2 half = 0.5*iz;
    const c2 h5 = cscale(iz, cmul(h3, h1)), eta = {half*K3.im, -half*K3.re};
    *c5 = cmul(h5, eta);
    *k = cadd(cmul(h5, (c2){K5.re - eta.im*iz, K5.im}), cscale(both(-2.5), cmul(*c5, cmul(ctwo(&s0->dz[4], &s1->dz[4]), h1))));
}

/* The factors u of l_i(z) and du of l_i'(z) for each component of the tensors. */
INLINE void pair_factors(int ikernel, const edge_pair *s0, const edge_pair *s1, c2 c3, c2 k, c2 c5, c2 *u, c2 *du)
{
    c2 z[4], dz[4];
    for (int c = 0; c < 4; ++c) z[c] = ctwo(&s0->z[c], &s1->z[c]);
    if (ikernel == STO_DLP) {
        for (int c = 0, at = 0; c < 3; ++c) {
            const c2 v = cmul(c3, z[c]);
            for (int b = c; b < 3; ++b) u[at++] = cmul(v, z[b]);
        }
        return;
    }
    if (ikernel == DLPN) {
        for (int c = 0; c < 3; ++c) u[c] = cmul(c3, z[c]);
        return;
    }
    if (ikernel == DLPNN) {
        for (int c = 0; c < 3; ++c) { dz[c] = ctwo(&s0->dz[c], &s1->dz[c]); u[c] = cmul(c3, z[c]); }
        const c2 k3 = cscale(both(3), k), c53 = cscale(both(3), c5);
        for (int c = 0, at = 0; c < 3; ++c) {
            /* 3 (k r_c + c5 r_c') and 3 c5 r_c at z */
            const c2 k1 = cadd(cmul(k3, z[c]), cmul(c53, dz[c])), c1 = cmul(c53, z[c]);
            for (int b = c; b < 3; ++b, ++at) {
                u[3 + at] = cadd(cmul(k1, z[b]), cmul(c1, dz[b]));
                if (b == c) u[3 + at] = cadd(u[3 + at], cscale(both(-1), c3));
                du[at] = cmul(c1, z[b]);
            }
        }
        return;
    }
    const int all = quintic(ikernel);
    const c2 za = cmul(c3, z[3]);
    for (int c = 0; c < 3; ++c) u[all ? 3 + c : c] = cmul(za, z[c]);
    if (!all) return;
    for (int c = 0; c < 4; ++c) dz[c] = ctwo(&s0->dz[c], &s1->dz[c]);
    const c2 ka = cadd(cmul(k, z[3]), cmul(c5, dz[3])), ca = cmul(c5, z[3]);
    for (int c = 0, at = 0; c < 3; ++c) {
        /* k r.a r_c + c5 (r.a r_c)' and c5 r.a r_c at z */
        const c2 k1 = cadd(cmul(ka, z[c]), cmul(ca, dz[c])), c1 = cmul(ca, z[c]);
        u[c] = cmul(c3, z[c]);
        for (int b = c; b < 3; ++b, ++at) {
            u[6 + at] = cadd(cmul(k1, z[b]), cmul(c1, dz[b]));
            du[at] = cmul(c1, z[b]);
        }
    }
}

/* The weights of the tensors at the nodes, out(3g,nw), or out(3,g) for the Laplace DLPn: w3
 * and w5 are the weights of 1/R^3 and 1/R^5. A root adds the remainder with the factors of
 * lane k of u and du. */
INLINE void pair_put(int ikernel, int nv, int root, const edge_pair *s, const v2 *w3, const v2 *w5, const c2 *u, const c2 *du, int k,
                     double *out)
{
    enum { V = GMAX/2 };
    const int all = quintic(ikernel), g3 = 6*nv;
    v2 f[V];
#define PUT(at, value) do { \
        double *o = out + (at)*g3; \
        const v2 re = both(root ? u[at].re[k] : 0), im = both(root ? u[at].im[k] : 0); \
        for (int i = 0; i < nv; ++i) store(o + 2*i, root ? (value) + s->lr[i]*im + s->li[i]*re : (value)); \
    } while (0)
    if (ikernel == STO_DLP) {
        for (int c = 0, at = 0; c < 3; ++c) {
            for (int i = 0; i < nv; ++i) f[i] = w3[i]*s->r[c][i];
            for (int b = c; b < 3; ++b, ++at) PUT(at, f[i]*s->r[b][i]);
        }
        return;
    }
    if (ikernel == DLPN) {
        for (int i = 0; i < nv; ++i) {
            v2 x[3];
            for (int c = 0; c < 3; ++c) {
                x[c] = w3[i]*s->r[c][i];
                if (root) x[c] += s->lr[i]*both(u[c].im[k]) + s->li[i]*both(u[c].re[k]);
            }
            store(out + 6*i, ZIP(x[0], x[1], 0));
            store(out + 6*i + 2, __builtin_shufflevector(x[2], x[0], 0, 3));
            store(out + 6*i + 4, ZIP(x[1], x[2], 1));
        }
        return;
    }
    const int first = ikernel == DLPNN ? 3 : 6;
    if (ikernel != DLPNN) {
        for (int i = 0; i < nv; ++i) f[i] = w3[i]*s->r[3][i];
        for (int c = 0; c < 3; ++c) PUT(all ? 3 + c : c, f[i]*s->r[c][i]);
    }
    if (!all) return;
    for (int c = 0, at = 0; c < 3; ++c) {
        PUT(c, w3[i]*s->r[c][i]);
        for (int i = 0; i < nv; ++i) f[i] = w5[i]*(first == 3 ? both(3) : s->r[3][i])*s->r[c][i];
        for (int b = c; b < 3; ++b, ++at) {
            double *o = out + (first + at)*g3;
            const int trace = first == 3 && b == c;
            if (!root) {
                for (int i = 0; i < nv; ++i) store(o + 2*i, trace ? f[i]*s->r[b][i] - w3[i] : f[i]*s->r[b][i]);
                continue;
            }
            const v2 re = both(u[first + at].re[k]), im = both(u[first + at].im[k]), vr = both(du[at].re[k]), vi = both(du[at].im[k]);
            for (int i = 0; i < nv; ++i)
                store(o + 2*i, (trace ? f[i]*s->r[b][i] - w3[i] : f[i]*s->r[b][i]) + s->lr[i]*im + s->li[i]*re + s->dr[i]*vi + s->di[i]*vr);
        }
    }
#undef PUT
}

/* The remainder of the DLPnn at a root z = a+ib on the continuation of the edge,
 * b << d = |a|-1, where the two terms of pair_powers cancel. As the
 * dlpnn_exterior_remainder of lap3d_edge_weights.f90 it takes b = 0 and the Taylor series in y = (t-a)/d
 * of the factors: of the nodes' cardinals l, r and H = R^2/(t-a)^2. Degree j
 * meets int y^j/|t-a|^p dt less its sum with the weights w(g) of 1/R, j < p-1. */
static __attribute__((noinline)) void exterior_put(int g, const double *t, double a, const v2 *const rv[3], const double *w, double *out)
{
    const double d = fabs(a) - 1, sgn = a > 0 ? -1 : 1;
    double r[3][GMAX], l[GMAX][4], h[4] = {0}, x[3][4] = {{0}}, m3[2], m5[4], h3[4], h5[4];
    int near = 0;
    for (int c = 0; c < 3; ++c) memcpy(r[c], rv[c], g*sizeof(double));
    for (int i = 1; i < g; ++i) if (fabs(t[i] - a) < fabs(t[near] - a)) near = i;
    /* H at the nodes and the moments of |t-a|^-3 and |t-a|^-5 */
    double hk[GMAX];
    const double e = d/(2 + d), e2 = e*e;
    m3[0] = (1 - e2)/2; m3[1] = 1 - e;
    m5[0] = (1 - e2*e2)/4; m5[1] = (1 - e2*e)/3;
    for (int i = 0; i < g; ++i) {
        const double u = t[i] - a, y = fabs(u)/d, r2 = r[0][i]*r[0][i] + r[1][i]*r[1][i] + r[2][i]*r[2][i], v = w[i]*sqrt(r2)/d;
        hk[i] = r2/(u*u);
        m3[0] -= v/(y*y*y); m3[1] -= v/(y*y);
        m5[0] -= v/(y*y*y*y*y); m5[1] -= v/(y*y*y*y);
    }
    const double d2 = 1/(d*d);
    m3[0] *= d2; m3[1] *= sgn*d2;
    m5[0] *= d2*d2; m5[1] *= sgn*d2*d2;
    m5[2] = m3[0]*d2; m5[3] = m3[1]*d2;
    /* that of the node next to a comes from the others */
    for (int n = 0; n < 4; ++n) l[near][n] = n == 0;
    for (int k = 0; k < g; ++k) {
        if (k == near) continue;
        for (int n = 0; n < 4; ++n) l[k][n] = n == 0;
        for (int j = 0; j < g; ++j) {
            if (j == k) continue;
            const double c = 1/(t[k] - t[j]), c0 = (a - t[j])*c, c1 = d*c;
            for (int n = 3; n > 0; --n) l[k][n] = c0*l[k][n] + c1*l[k][n - 1];
            l[k][0] *= c0;
        }
        for (int n = 0; n < 4; ++n) l[near][n] -= l[k][n];
    }
    h[0] = hk[near];
    for (int k = 0; k < g; ++k)
        for (int n = 0; n < 4; ++n) {
            h[n] += (hk[k] - hk[near])*l[k][n];
            for (int c = 0; c < 3; ++c) x[c][n] += r[c][k]*l[k][n];
        }
    /* H^(-3/2) and H^(-5/2) from H (H^e)' = e H' H^e */
    h3[0] = 1/(h[0]*sqrt(h[0]));
    h5[0] = h3[0]/h[0];
    for (int n = 1; n < 4; ++n) {
        h3[n] = h5[n] = 0;
        for (int j = 1; j <= n; ++j) {
            h3[n] += (-0.5*j - n)*h[j]*h3[n - j];
            h5[n] += (-1.5*j - n)*h[j]*h5[n - j];
        }
        h3[n] /= n*h[0];
        h5[n] /= n*h[0];
    }
    /* the functionals of the numerators, their powers of H included */
    double f3[2] = {m3[0]*h3[0] + m3[1]*h3[1], m3[1]*h3[0]}, f5[4] = {0};
    for (int k = 0; k < 4; ++k) for (int j = k; j < 4; ++j) f5[k] += m5[j]*h5[j - k];
    for (int c = 0, at = 0; c < 3; ++c) {
        for (int i = 0; i < g; ++i) out[3*g*c + i] += f3[0]*l[i][0]*x[c][0] + f3[1]*(l[i][0]*x[c][1] + l[i][1]*x[c][0]);
        for (int b = c; b < 3; ++b, ++at) {
            double xx[4] = {0}, q[4] = {0};
            for (int n = 0; n < 4; ++n) for (int j = 0; j <= n; ++j) xx[n] += x[c][j]*x[b][n - j];
            for (int n = 0; n < 4; ++n) for (int j = n; j < 4; ++j) q[n] += 3*f5[j]*xx[j - n];
            for (int i = 0; i < g; ++i) {
                double v = q[0]*l[i][0] + q[1]*l[i][1] + q[2]*l[i][2] + q[3]*l[i][3];
                if (b == c) v -= f3[0]*l[i][0] + f3[1]*l[i][1];
                out[3*g*(3 + at) + i] += v;
            }
        }
    }
}

/* weff(3g,nw,m), for the Laplace DLPn weff(3,3g,m), the weights at the edge nodes of the
 * tensors of tensors() at the targets tx(3,m), with the normals tnx(3,m) of t[S] and t[D],
 * else tx: from the weights weff3 of 1/R^3 and weff5 of 1/R^5, or, at a singularity swap (rfc
 * = 4), from the weights weff1 of 1/R and, off a real root, the remainder. The
 * work on a swap is one long chain, so SWAPS of them go through each step
 * together. */
INLINE void edge_weights(int ikernel, int nv, int m, const double *tx, const double *tnx, const double *edge, const int64_t *rfc,
                         const double *troot, const double *correction, const double *t, const double *lambda,
                         const double *weff1, const double *weff3, const double *weff5, double *weff)
{
    enum { V = GMAX/2, SWAPS = 8 };
    const int nw = tensors(ikernel), g = 2*nv, all = quintic(ikernel);
    edge_nodes q;
    for (int i = 0; i < nv; ++i) {
        q.t[i] = load(t + 2*i);
        q.half[i] = (v2){0.5*(t[2*i] + t[2*i + 1]), i < nv - 1 ? 0.5*(t[2*i + 1] + t[2*i + 2]) : INFINITY};
        q.lambda[i] = load(lambda + 2*i);
        for (int e = 0; e < 3; ++e)
            for (int c = 0; c < 3; ++c) q.y[e][c][i] = (v2){edge[3*(g*e + 2*i) + c], edge[3*(g*e + 2*i) + 3 + c]};
    }
    int64_t list[SWAPS];
    edge_pair s[SWAPS];
    for (int64_t l = 0, n = 0; l < 3*(int64_t)m; ++l) {
        const int64_t j = l/3;
        const int e = (int)(l - 3*j);
        const double d = fabs(troot[2*l]) - 1;
        const int exterior = ikernel == DLPNN && rfc[l] == 4 && d > 0 && troot[2*l + 1] < 1e-5*d;
        if (rfc[l] == 4 && troot[2*l + 1] != 0 && !exterior) {
            list[n++] = l;
        } else {
            edge_pair one;
            v2 w3[V], w5[V];
            pair_nodes(nv, &q, e, tx + 3*j, tnx + 3*j, &one);
            for (int i = 0; i < nv; ++i) {
                w3[i] = rfc[l] == 4 ? load(weff1 + g*l + 2*i)/one.r2[i] : load(weff3 + g*l + 2*i);
                if (all) w5[i] = rfc[l] == 4 ? w3[i]/one.r2[i] : load(weff5 + g*l + 2*i);
            }
            pair_put(ikernel, nv, 0, &one, w3, w5, 0, 0, 0, weff + (int64_t)3*g*nw*j + (ikernel == DLPN ? 3 : 1)*g*e);
            if (exterior) {
                const v2 *const r[3] = {one.r[0], one.r[1], one.r[2]};
                exterior_put(g, t, troot[2*l], r, weff1 + g*l, weff + (int64_t)3*g*nw*j + g*e);
            }
        }
        if (n < SWAPS && l < 3*(int64_t)m - 1) continue;
        c2 u[SWAPS/2][12], du[SWAPS/2][6], c3[SWAPS/2], k[SWAPS/2], c5[SWAPS/2];
        for (int i = 0; i < n; ++i) {
            const int64_t h = list[i], jh = h/3;
            pair_nodes(nv, &q, (int)(h - 3*jh), tx + 3*jh, tnx + 3*jh, &s[i]);
            pair_root(nv, &q, tnx + 3*jh, troot[2*h], troot[2*h + 1], &s[i]);
        }
        for (int i = 0; all && i < n; ++i) {
            const int64_t h = list[i], jh = h/3;
            pair_slope(nv, &q, (int)(h - 3*jh), tx + 3*jh, tnx + 3*jh, troot[2*h], &s[i]);
        }
        for (int i = 0; i < n; i += 2) {
            const int i1 = i + 1 < n ? i + 1 : i;
            const int64_t h0 = 2*list[i], h1 = 2*list[i1];
            const double *k0 = correction + (1 + all)*h0, *k1 = correction + (1 + all)*h1;
            const v2 a0 = load(k0), a1 = load(k1), b0 = all ? load(k0 + 2) : a0, b1 = all ? load(k1 + 2) : a1;
            pair_powers(all, &s[i], &s[i1], (v2){troot[h0 + 1], troot[h1 + 1]}, ctwo(&a0, &a1), ctwo(&b0, &b1), &c3[i/2], &k[i/2], &c5[i/2]);
        }
        for (int i = 0; i < n; i += 2)
            pair_factors(ikernel, &s[i], &s[i + 1 < n ? i + 1 : i], c3[i/2], k[i/2], c5[i/2], u[i/2], du[i/2]);
        for (int i = 0; i < n; ++i) {
            const int64_t h = list[i], jh = h/3;
            v2 w3[V], w5[V];
            for (int a = 0; a < nv; ++a) {
                const v2 d = 1/s[i].r2[a];
                w3[a] = load(weff1 + g*h + 2*a)*d;
                w5[a] = w3[a]*d;
            }
            pair_put(ikernel, nv, 1, &s[i], w3, w5, u[i/2], du[i/2], i & 1, weff + (int64_t)3*g*nw*jh + (ikernel == DLPN ? 3 : 1)*g*(h - 3*jh));
        }
        n = 0;
    }
}

/* line(3,8,3,m), the weights of r/R^3 for the gradient of the double layer */
void linepot8_lap3ddlpn_edge_weights_r64(int64_t m, const double *tx, const double *edge, const double *t, const double *lambda,
                                         const int64_t *rfc, const double *root, const double *correction, const double *weff1,
                                         const double *weff3, double *line)
{
    edge_weights(DLPN, G/2, (int)m, tx, tx, edge, rfc, root, correction, t, lambda, weff1, weff3, 0, line);
}

/* line(24,9,m), those of r/R^3 and of 3 r r/R^5 - I/R^3, xx, xy, xz, yy, yz, zz,
 * for the Hessian of the double layer */
void linepot8_lap3ddlpnn_edge_weights_r64(int64_t m, const double *tx, const double *edge, const double *t, const double *lambda,
                                          const int64_t *rfc, const double *root, const double *correction, const double *weff1,
                                          const double *weff3, const double *weff5, double *line)
{
    edge_weights(DLPNN, G/2, (int)m, tx, tx, edge, rfc, root, correction, t, lambda, weff1, weff3, weff5, line);
}

/* line(24,6,m), those of r r/R^3, for the Stokes double layer */
void linepot8_sto3ddlp_edge_weights_r64(int64_t m, const double *tx, const double *edge, const double *t, const double *lambda,
                                        const int64_t *rfc, const double *root, const double *correction, const double *weff1,
                                        const double *weff3, double *line)
{
    edge_weights(STO_DLP, G/2, (int)m, tx, tx, edge, rfc, root, correction, t, lambda, weff1, weff3, 0, line);
}

/* line(24,3,m), those of r (r.a)/R^3 with the target normals a = tnx(3,m), for
 * the traction of the Stokes single layer */
void linepot8_sto3dslpn_edge_weights_r64(int64_t m, const double *tx, const double *tnx, const double *edge, const double *t,
                                         const double *lambda, const int64_t *rfc, const double *root, const double *correction,
                                         const double *weff1, const double *weff3, double *line)
{
    edge_weights(STO_SLPN, G/2, (int)m, tx, tnx, edge, rfc, root, correction, t, lambda, weff1, weff3, 0, line);
}

/* line(24,12,m), those of r/R^3, r (r.a)/R^3 and r r (r.a)/R^5, for the traction
 * of the Stokes double layer */
void linepot8_sto3ddlpn_edge_weights_r64(int64_t m, const double *tx, const double *tnx, const double *edge, const double *t,
                                         const double *lambda, const int64_t *rfc, const double *root, const double *correction,
                                         const double *weff1, const double *weff3, const double *weff5, double *line)
{
    edge_weights(STO_DLPN, G/2, (int)m, tx, tnx, edge, rfc, root, correction, t, lambda, weff1, weff3, weff5, line);
}
