/* Distance roots on order-8 edges for all pairs, Apple ARM64 NEON.
 *
 * An edge is a polynomial r(t) of degree 7 from the target. A step solves
 * its linear part exactly,
 *   (r + r' dt)^2 = 0,  dt = -F/(G + S),  S^2 = G^2 - AF,
 * F = r.r, G = r.r', A = r'.r', S in the upper half plane. Its error is the
 * curvature times dt^2 however close the two roots are, so no seed is needed:
 * the first step starts at the real parameter of the edge's linear part, with
 * its cubic part, the Legendre series up to P3. What it leaves of that in r.r,
 * over the slope of r.r, corrects it to second order. The next step takes all
 * terms. There the slope of r.r is 2 S up to the curvature, so that every
 * further value of r.r gains as much again as the step did.
 *
 * A polynomial p at z = a+ib comes from division by t^2 - 2a t + |z|^2,
 *   p(z) = p0 + i b p1,  p'(z) = d0 + i b d1,
 * in real arithmetic. There eight targets go together, one coordinate at a
 * time: that fills the latency of the recurrence and its registers. The chains
 * of square roots and divisions between them take sixteen. */
#include <arm_neon.h>
#include <complex.h>
#include <stdint.h>

typedef float64x2_t v2;
enum { H = 4, W = 2*H };
#define INLINE static inline __attribute__((always_inline))
#define HALF _Pragma("clang loop unroll(full)") for (int w = 0; w < H; ++w)
#define EACH _Pragma("clang loop unroll(full)") for (int w = 0; w < W; ++w)
/* Keeps the values of x together: clang would order the code one vector after
 * the other, and the core does not look ahead far enough to overlap them. */
#define TOGETHER(x) __asm__ volatile("" : "+w"((x)[0]), "+w"((x)[1]), "+w"((x)[2]), "+w"((x)[3]))
#define ALL(x) do { TOGETHER(x); TOGETHER((x) + H); } while (0)
INLINE v2 both(double a) { return vdupq_n_f64(a); }

/* r.r, r.r' and r'.r' at a+ib for half of the targets, the imaginary parts
 * without a factor b and the first and last also without 2 */
INLINE void products(const double (*c)[8], const v2 *const x0[3], const v2 *a, const v2 *b,
                     v2 *fr, v2 *fi, v2 *gr, v2 *gi, v2 *ar, v2 *ai)
{
    v2 a2[H], b2[H], p[H];
    HALF { a2[w] = a[w] + a[w]; b2[w] = b[w]*b[w]; p[w] = a[w]*a[w] + b2[w]; }
#pragma clang loop unroll(full)
    for (int k = 0; k < 3; ++k) {
        v2 q1[H], q2[H], e1[H], e2[H];
        HALF {
            q2[w] = both(c[k][7]);
            q1[w] = c[k][6] + a2[w]*c[k][7];
            const v2 q = (c[k][5] - p[w]*c[k][7]) + a2[w]*q1[w];
            e2[w] = q2[w];
            e1[w] = q1[w] + a2[w]*c[k][7];
            q2[w] = q1[w];
            q1[w] = q;
        }
        TOGETHER(q1); TOGETHER(e1);
#pragma clang loop unroll(full)
        for (int i = 4; i > 0; --i) {
            const v2 ci = both(c[k][i]);
            HALF {
                const v2 q = (ci - p[w]*q2[w]) + a2[w]*q1[w], e = (q1[w] - p[w]*e2[w]) + a2[w]*e1[w];
                q2[w] = q1[w]; q1[w] = q;
                e2[w] = e1[w]; e1[w] = e;
            }
            TOGETHER(q1); TOGETHER(e1);
        }
        /* p(z) = q1 z + (c0 - p q2), and the quotient at z is e1 - e2 conj(z) */
        v2 p0[H], d0[H], d1[H], h1[H], h2[H];
        HALF {
            p0[w] = (x0[k][w] - p[w]*q2[w]) + a[w]*q1[w];
            d0[w] = q1[w] - 2*(b2[w]*e2[w]);
            d1[w] = 2*(e1[w] - a[w]*e2[w]);
            h1[w] = b2[w]*q1[w]; h2[w] = b2[w]*d1[w];
        }
        TOGETHER(p0); TOGETHER(d0); TOGETHER(d1);
        HALF {
            const v2 p1 = q1[w];
            fr[w] = (k ? fr[w] : both(0)) + p0[w]*p0[w] - h1[w]*p1;
            gr[w] = (k ? gr[w] : both(0)) + p0[w]*d0[w] - h1[w]*d1[w];
            ar[w] = (k ? ar[w] : both(0)) + d0[w]*d0[w] - h2[w]*d1[w];
        }
        TOGETHER(fr); TOGETHER(gr); TOGETHER(ar);
        HALF {
            const v2 p1 = q1[w];
            fi[w] = (k ? fi[w] : both(0)) + p0[w]*p1;
            gi[w] = (k ? gi[w] : both(0)) + p0[w]*d1[w] + p1*d0[w];
            ai[w] = (k ? ai[w] : both(0)) + d0[w]*d1[w];
        }
        TOGETHER(fi); TOGETHER(gi); TOGETHER(ai);
    }
}

/* One step from a+ib, returned in (da, db), and -1/(2 S) there in (sr, si). */
INLINE void step(const double (*c)[8], const v2 (*x0)[W], const v2 *a, const v2 *b, v2 *da, v2 *db, v2 *sr, v2 *si)
{
    v2 fr[W], fi[W], gr[W], gi[W], ar[W], ai[W];
#pragma clang loop unroll(full)
    for (int h = 0; h < W; h += H) {
        const v2 *const x[3] = {x0[0] + h, x0[1] + h, x0[2] + h};
        products(c, x, a + h, b + h, fr + h, fi + h, gr + h, gi + h, ar + h, ai + h);
    }
    v2 tr[W], ti[W], s1[W], s0[W], hr[W], hi[W];
    EACH {
        fi[w] = 2*b[w]*fi[w]; gi[w] = b[w]*gi[w]; ai[w] = 2*b[w]*ai[w];
        tr[w] = (gr[w]*gr[w] - gi[w]*gi[w]) - (ar[w]*fr[w] - ai[w]*fi[w]);
        ti[w] = gr[w]*gi[w] - 0.5*(ar[w]*fi[w] + ai[w]*fr[w]);
    }
    ALL(tr); ALL(ti);
    /* S = ti/s1 + i s1, and dt = -F s1/(G s1 + S s1) */
    EACH s1[w] = vsqrtq_f64(tr[w]*tr[w] + 4*(ti[w]*ti[w]));
    ALL(s1);
    EACH s1[w] = vsqrtq_f64(vmaxq_f64(0.5*(s1[w] - tr[w]), both(1e-60)));
    ALL(s1);
    EACH {
        s0[w] = s1[w]*s1[w]; hr[w] = gr[w]*s1[w] + ti[w]; hi[w] = gi[w]*s1[w] + s0[w];
        tr[w] = -s1[w]/(hr[w]*hr[w] + hi[w]*hi[w]);
    }
    ALL(tr);
    EACH {
        da[w] = (fr[w]*hr[w] + fi[w]*hi[w])*tr[w];
        db[w] = (fi[w]*hr[w] - fr[w]*hi[w])*tr[w];
    }
    EACH tr[w] = -0.5*s1[w]/(ti[w]*ti[w] + s0[w]*s0[w]);   /* -1/(2 S) = tr (ti - i s0) */
    ALL(tr);
    EACH { sr[w] = tr[w]*ti[w]; si[w] = -tr[w]*s0[w]; }
}

/* The correction (r.r)(-1/(2 S)) at a+ib, with -1/(2 S) = sr + i si, for half
 * of the targets. */
INLINE void correct(const double (*c)[8], const v2 *const x0[3], const v2 *a, const v2 *b, const v2 *sr, const v2 *si,
                    v2 *da, v2 *db)
{
    v2 a2[H], b2[H], p[H], fr[H], fi[H];
    HALF { a2[w] = a[w] + a[w]; b2[w] = b[w]*b[w]; p[w] = a[w]*a[w] + b2[w]; fr[w] = fi[w] = both(0); }
#pragma clang loop unroll(full)
    for (int k = 0; k < 3; ++k) {
        v2 q1[H], q2[H];
        HALF { q2[w] = both(c[k][7]); q1[w] = c[k][6] + a2[w]*c[k][7]; }
#pragma clang loop unroll(full)
        for (int i = 5; i > 0; --i) {
            const v2 ci = both(c[k][i]);
            HALF { const v2 q = (ci - p[w]*q2[w]) + a2[w]*q1[w]; q2[w] = q1[w]; q1[w] = q; }
            TOGETHER(q1);
        }
        HALF q2[w] = (x0[k][w] - p[w]*q2[w]) + a[w]*q1[w];
        TOGETHER(q2);
        HALF { fr[w] = (fr[w] + q2[w]*q2[w]) - (b2[w]*q1[w])*q1[w]; fi[w] += q2[w]*q1[w]; }
        TOGETHER(fr); TOGETHER(fi);
    }
    HALF {
        const v2 f1 = 2*b[w]*fi[w];
        da[w] = fr[w]*sr[w] - f1*si[w];
        db[w] = fr[w]*si[w] + f1*sr[w];
    }
}

/* The products of the cubic part of the edge at the real a, for half of the
 * targets: with d = t-a its r.r/2 is f/2 + g d + h/2 d^2 + u d^2 + v d^3 + q d^4. */
INLINE void cubic_products(const double (*c)[8], const double (*cubic)[4], const v2 *const x0[3], const v2 *a,
                           v2 *f, v2 *g, v2 *h, v2 *u, v2 *v, v2 *q)
{
#pragma clang loop unroll(full)
    for (int k = 0; k < 3; ++k) {
        /* r, r', r''/2 and r'''/6 = c3 at a */
        const v2 c0 = both(cubic[k][0] - c[k][0]), c3 = both(cubic[k][3]);
        v2 q1[H], q2[H], q3[H];
        HALF { q2[w] = cubic[k][2] + a[w]*c3; q1[w] = cubic[k][1] + a[w]*q2[w]; q2[w] = q2[w] + a[w]*c3; }
        TOGETHER(q1); TOGETHER(q2);
        HALF { q3[w] = q2[w] + a[w]*c3; q2[w] = q1[w] + a[w]*q2[w]; q1[w] = (x0[k][w] + c0) + a[w]*q1[w]; }
        TOGETHER(q1); TOGETHER(q2); TOGETHER(q3);
        HALF {
            f[w] = (k ? f[w] : both(0)) + q1[w]*q1[w];
            g[w] = (k ? g[w] : both(0)) + q1[w]*q2[w];
            h[w] = (k ? h[w] : both(0)) + q2[w]*q2[w];
        }
        TOGETHER(f); TOGETHER(g); TOGETHER(h);
        HALF {
            u[w] = (k ? u[w] : both(0)) + q1[w]*q3[w];
            v[w] = (k ? v[w] : both(0)) + q2[w]*q3[w] + q1[w]*c3;
            q[w] = (k ? q[w] : both(0)) + 0.5*(q3[w]*q3[w]) + q2[w]*c3;
        }
        TOGETHER(u); TOGETHER(v); TOGETHER(q);
    }
}

/* coef(8,3,edges) are the Legendre coefficients of the edges, troot(edges,m)
 * the roots in the upper half plane, flags 1 where they converged. Returns 0. */
int32_t rootfinder16_refine_gl8_r64(int64_t m, const double *tx, int64_t edges, const double *coef,
                                    double _Complex *troot, int64_t *flags)
{
    for (int64_t e = 0; e < edges; ++e) {
        double c[3][8], cubic[3][4];
        for (int k = 0; k < 3; ++k) {
            const double *l = coef + 8*(3*e + k);
            cubic[k][0] = l[0] - 0.5*l[2]; cubic[k][1] = l[1] - 1.5*l[3]; cubic[k][2] = 1.5*l[2]; cubic[k][3] = 2.5*l[3];
            c[k][0] = l[0] - 0.5*l[2] + 0.375*l[4] - 0.3125*l[6];
            c[k][1] = l[1] - 1.5*l[3] + 1.875*l[5] - 2.1875*l[7];
            c[k][2] = 1.5*l[2] - 3.75*l[4] + 6.5625*l[6];
            c[k][3] = 2.5*l[3] - 8.75*l[5] + 19.6875*l[7];
            c[k][4] = 4.375*l[4] - 19.6875*l[6];
            c[k][5] = 7.875*l[5] - 43.3125*l[7];
            c[k][6] = 14.4375*l[6];
            c[k][7] = 26.8125*l[7];
        }
        /* the seed's line, and a bound for the curvature on |t| < 1 */
        const double *l = coef + 24*e, s2 = l[1]*l[1] + l[9]*l[9] + l[17]*l[17], is2 = 1/s2;
        double bow = 0;
        for (int k = 2; k < 8; ++k) {
            double n2 = 0;
            for (int i = 0; i < 3; ++i) n2 += c[i][k]*c[i][k];
            bow += 0.25*k*k*(k - 1)*(k - 1)*n2;
        }
        const v2 bow2 = both(6*bow*is2), low = both(1e-15);
        for (int64_t j = 0; j < m; j += 2*W) {
            int64_t id[2*W];
            v2 x0[3][W], a[W], b[W], da[W], db[W];
            for (int i = 0; i < 2*W; ++i) id[i] = j + i < m ? j + i : m - 1;
            v2 f[W], g[W], h[W], u[W], v[W], q[W];
            EACH {
                const double *y0 = tx + 3*id[2*w], *y1 = tx + 3*id[2*w + 1];
                const v2 x = {y0[0], y1[0]}, y = {y0[1], y1[1]}, z = {y0[2], y1[2]};
                a[w] = ((x - l[0])*l[1] + (y - l[8])*l[9] + (z - l[16])*l[17])*is2;
                x0[0][w] = c[0][0] - x; x0[1][w] = c[1][0] - y; x0[2][w] = c[2][0] - z;
            }
            ALL(a);
#pragma clang loop unroll(full)
            for (int i = 0; i < W; i += H) {
                const v2 *const xh[3] = {x0[0] + i, x0[1] + i, x0[2] + i};
                cubic_products((const double (*)[8])c, (const double (*)[4])cubic, xh, a + i, f + i, g + i, h + i, u + i, v + i, q + i);
            }
            EACH { b[w] = vsqrtq_f64(vmaxq_f64(f[w]*h[w] - g[w]*g[w], both(0))); f[w] = 1/h[w]; }
            ALL(b); ALL(f);
            EACH { b[w] = vmaxq_f64(b[w]*f[w], low); g[w] = -g[w]*f[w]; }
            ALL(b); ALL(g);
            /* dt = g + i b leaves E = dt^2 (u + v dt + q dt^2) of r.r/2, with the
             * slope P = i b h + dt (2u + 3v dt + 4q dt^2) and the curvature
             * H = h + 2u: add d - H d^2/(2P), d = -E/P. Not where b is too small
             * for that slope. */
            v2 er[W], ei[W], pr[W], pi[W], ip[W];
            EACH {
                const v2 d2 = g[w]*g[w] - b[w]*b[w], e2 = 2*(g[w]*b[w]), vb = v[w]*b[w], ud = u[w] + v[w]*g[w];
                const v2 qr = q[w]*d2, qi = q[w]*e2, cr = ud + qr, ci = vb + qi;
                const v2 sr = 2*(ud + 2*qr) + v[w]*g[w], si = 3*vb + 4*qi;
                er[w] = d2*cr - e2*ci; ei[w] = d2*ci + e2*cr;
                pr[w] = g[w]*sr - b[w]*si; pi[w] = b[w]*(h[w] + sr) + g[w]*si;
                h[w] = 0.5*h[w] + u[w];
            }
            ALL(er); ALL(ei); ALL(pr); ALL(pi);
            EACH ip[w] = -1/(pr[w]*pr[w] + pi[w]*pi[w]);
            ALL(ip);
            EACH {
                pr[w] *= ip[w]; pi[w] = -pi[w]*ip[w];                       /* -1/P */
                const v2 dr = er[w]*pr[w] - ei[w]*pi[w], di = er[w]*pi[w] + ei[w]*pr[w];
                const v2 cr = h[w]*(dr*dr - di*di), ci = h[w]*(2*(dr*di));
                const v2 sr = dr + (cr*pr[w] - ci*pi[w]), si = di + (cr*pi[w] + ci*pr[w]);
                const uint64x2_t good = vcltq_f64(dr*dr + di*di, 0.0625*(b[w]*b[w]));
                a[w] += g[w] + vbslq_f64(good, sr, both(0));
                b[w] += vbslq_f64(good, si, both(0));
            }
            ALL(a); ALL(b);
            const double (*cc)[8] = (const double (*)[8])c;
            const v2 (*xx)[W] = (const v2 (*)[W])x0;
            uint64x2_t open[W], any = vdupq_n_u64(1);
            for (int it = 0; it < 12 && vmaxvq_u32(vreinterpretq_u32_u64(any)); ++it) {
                v2 sr[W], si[W], d2[W];
                step(cc, xx, a, b, da, db, sr, si);
                EACH {
                    a[w] += da[w];
                    b[w] = vabsq_f64(b[w] + db[w]);
                    d2[w] = da[w]*da[w] + db[w]*db[w];
                }
                for (int more = 0; more < 3 && vmaxvq_u32(vreinterpretq_u32_u64(any)); ++more) {
#pragma clang loop unroll(full)
                    for (int i = 0; i < W; i += H) {
                        const v2 *const xh[3] = {x0[0] + i, x0[1] + i, x0[2] + i};
                        correct(cc, xh, a + i, b + i, sr + i, si + i, da + i, db + i);
                    }
                    any = vdupq_n_u64(0);
                    /* The step solved for the curvature too, which leaves an error
                     * of 3 bow |dt|^2/(2b) in its slope. With twice that, the error
                     * left against 1e-12 b. At b = 0 the slope is only rounding:
                     * nothing above the step is added. */
                    EACH {
                        const v2 now = da[w]*da[w] + db[w]*db[w];
                        const uint64x2_t less = vcleq_f64(now, d2[w]);
                        a[w] += vbslq_f64(less, da[w], both(0));
                        b[w] = vabsq_f64(b[w] + vbslq_f64(less, db[w], both(0)));
                        open[w] = ~vcleq_f64(9*bow2*((d2[w]*d2[w])*now), 1e-24*((b[w]*b[w])*(b[w]*b[w])) + 1e-90);
                        any = vorrq_u64(any, open[w]);
                    }
                }
            }
            for (int i = 0; i < 2*W && j + i < m; ++i) {
                const double re = ((double *)a)[i], im = ((double *)b)[i];
                troot[e + edges*(j + i)] = CMPLX(re, im > 1e-15 ? im : 1e-15);
                flags[e + edges*(j + i)] = !((uint64_t *)open)[i];
            }
        }
    }
    return 0;
}
