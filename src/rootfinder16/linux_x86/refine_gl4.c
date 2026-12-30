/* Distance roots on order-4 edges, on 8 Gauss nodes, for all pairs, AVX2: order
 * 8's refine_gl8.c with a tolerance. To be tuned for x86, only the Apple version
 * was. Not run on Linux yet. The method and its bounds are those of
 * apple_arm64/refine_gl4.c. Sixteen targets go together,
 * eight at a time in the polynomials. */
#pragma GCC target("avx2,fma")
#include <complex.h>
#include <immintrin.h>
#include <stdint.h>

typedef __m256d v4;
enum { H = 2, W = 2*H };
#define INLINE static inline __attribute__((always_inline))
#define HALF _Pragma("GCC unroll 2") for (int w = 0; w < H; ++w)
#define EACH _Pragma("GCC unroll 4") for (int w = 0; w < W; ++w)
INLINE v4 both(double a) { return _mm256_set1_pd(a); }
INLINE v4 size(v4 a) { return _mm256_andnot_pd(both(-0.0), a); }

/* r.r, r.r' and r'.r' at a+ib for half of the targets, the imaginary parts
 * without a factor b and the first and last also without 2 */
INLINE void products(const double (*c)[8], const v4 (*x0)[W], int h, const v4 *a, const v4 *b,
                     v4 *fr, v4 *fi, v4 *gr, v4 *gi, v4 *ar, v4 *ai)
{
    v4 a2[H], b2[H], p[H];
    HALF {
        a2[w] = a[w] + a[w]; b2[w] = b[w]*b[w]; p[w] = a[w]*a[w] + b2[w];
        fr[w] = fi[w] = gr[w] = gi[w] = ar[w] = ai[w] = both(0);
    }
#pragma GCC unroll 3
    for (int k = 0; k < 3; ++k) {
        v4 q1[H], q2[H], e1[H], e2[H];
        HALF {
            const v4 c7 = both(c[k][7]), q = c[k][6] + a2[w]*c7;
            e2[w] = c7; e1[w] = q + a2[w]*c7;
            q2[w] = q; q1[w] = (c[k][5] - p[w]*c7) + a2[w]*q;
        }
#pragma GCC unroll 4
        for (int i = 4; i > 0; --i) {
            const v4 ci = both(c[k][i]);
            HALF {
                const v4 q = (ci - p[w]*q2[w]) + a2[w]*q1[w], e = (q1[w] - p[w]*e2[w]) + a2[w]*e1[w];
                q2[w] = q1[w]; q1[w] = q;
                e2[w] = e1[w]; e1[w] = e;
            }
        }
        /* p(z) = q1 z + (c0 - p q2), and the quotient at z is e1 - e2 conj(z) */
        HALF {
            const v4 p1 = q1[w], p0 = (x0[k][h + w] - p[w]*q2[w]) + a[w]*p1;
            const v4 d0 = p1 - 2*(b2[w]*e2[w]), d1 = 2*(e1[w] - a[w]*e2[w]), h1 = b2[w]*p1, h2 = b2[w]*d1;
            fr[w] = fr[w] + p0*p0 - h1*p1; gr[w] = gr[w] + p0*d0 - h1*d1; ar[w] = ar[w] + d0*d0 - h2*d1;
            fi[w] = fi[w] + p0*p1; gi[w] = gi[w] + p0*d1 + p1*d0; ai[w] = ai[w] + d0*d1;
        }
    }
}

/* One step from a+ib, returned in (da, db), and -1/(2 S) there in (sr, si). */
INLINE void step(const double (*c)[8], const v4 (*x0)[W], const v4 *a, const v4 *b, v4 *da, v4 *db, v4 *sr, v4 *si)
{
    v4 fr[W], fi[W], gr[W], gi[W], ar[W], ai[W], tr[W], ti[W], s1[W];
#pragma GCC unroll 2
    for (int h = 0; h < W; h += H) products(c, x0, h, a + h, b + h, fr + h, fi + h, gr + h, gi + h, ar + h, ai + h);
    EACH {
        fi[w] = 2*b[w]*fi[w]; gi[w] = b[w]*gi[w]; ai[w] = 2*b[w]*ai[w];
        tr[w] = (gr[w]*gr[w] - gi[w]*gi[w]) - (ar[w]*fr[w] - ai[w]*fi[w]);
        ti[w] = gr[w]*gi[w] - 0.5*(ar[w]*fi[w] + ai[w]*fr[w]);
    }
    /* S = ti/s1 + i s1, and dt = -F s1/(G s1 + S s1) */
    EACH s1[w] = _mm256_sqrt_pd(tr[w]*tr[w] + 4*(ti[w]*ti[w]));
    EACH s1[w] = _mm256_sqrt_pd(_mm256_max_pd(0.5*(s1[w] - tr[w]), both(1e-60)));
    EACH {
        const v4 s0 = s1[w]*s1[w], hr = gr[w]*s1[w] + ti[w], hi = gi[w]*s1[w] + s0;
        const v4 n1 = hr*hr + hi*hi, n2 = ti[w]*ti[w] + s0*s0;
        const v4 t1 = -s1[w]/n1, t2 = -0.5*s1[w]/n2;
        da[w] = (fr[w]*hr + fi[w]*hi)*t1;
        db[w] = (fi[w]*hr - fr[w]*hi)*t1;
        sr[w] = t2*ti[w]; si[w] = -t2*s0;                       /* -1/(2 S) = t2 (ti - i s0) */
    }
}

/* The correction (r.r)(-1/(2 S)) at a+ib, with -1/(2 S) = sr + i si, for half
 * of the targets. */
INLINE void correct(const double (*c)[8], const v4 (*x0)[W], int h, const v4 *a, const v4 *b, const v4 *sr, const v4 *si,
                    v4 *da, v4 *db)
{
    v4 a2[H], b2[H], p[H], fr[H], fi[H];
    HALF { a2[w] = a[w] + a[w]; b2[w] = b[w]*b[w]; p[w] = a[w]*a[w] + b2[w]; fr[w] = fi[w] = both(0); }
#pragma GCC unroll 3
    for (int k = 0; k < 3; ++k) {
        v4 q1[H], q2[H];
        HALF { q2[w] = both(c[k][7]); q1[w] = c[k][6] + a2[w]*c[k][7]; }
#pragma GCC unroll 5
        for (int i = 5; i > 0; --i) {
            const v4 ci = both(c[k][i]);
            HALF { const v4 q = (ci - p[w]*q2[w]) + a2[w]*q1[w]; q2[w] = q1[w]; q1[w] = q; }
        }
        HALF {
            const v4 p0 = (x0[k][h + w] - p[w]*q2[w]) + a[w]*q1[w];
            fr[w] = (fr[w] + p0*p0) - (b2[w]*q1[w])*q1[w]; fi[w] = fi[w] + p0*q1[w];
        }
    }
    HALF {
        const v4 f1 = 2*b[w]*fi[w];
        da[w] = fr[w]*sr[w] - f1*si[w];
        db[w] = fr[w]*si[w] + f1*sr[w];
    }
}

/* coef(8,3,edges) are the Legendre coefficients of the edges, troot(edges,m)
 * the roots in the upper half plane, flags 1 where they converged. Returns 0,
 * or 1 without AVX2. */
int32_t rootfinder16_refine_gl4_r64(int64_t m, const double *tx, int64_t edges, const double *coef,
                                    double tol, double _Complex *troot, int64_t *flags)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return 1;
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
        const v4 bow2 = both(6*bow*is2);
        const double (*cc)[8] = (const double (*)[8])c;
        for (int64_t j = 0; j < m; j += 4*W) {
            v4 x0[3][W], a[W], b[W], da[W], db[W];
            const v4 (*xx)[W] = (const v4 (*)[W])x0;
            EACH {
                const double *y[4];
                for (int i = 0; i < 4; ++i) { const int64_t id = j + 4*w + i; y[i] = tx + 3*(id < m ? id : m - 1); }
                const v4 x = {y[0][0], y[1][0], y[2][0], y[3][0]}, z = {y[0][2], y[1][2], y[2][2], y[3][2]};
                const v4 v = {y[0][1], y[1][1], y[2][1], y[3][1]};
                a[w] = ((x - l[0])*l[1] + (v - l[8])*l[9] + (z - l[16])*l[17])*is2;
                x0[0][w] = c[0][0] - x; x0[1][w] = c[1][0] - v; x0[2][w] = c[2][0] - z;
            }
            /* The products of the cubic part of the edge at the real a: with
             * d = t-a its r.r/2 is f/2 + g d + h/2 d^2 + u d^2 + v d^3 + q d^4. */
            EACH {
                v4 f = both(0), g = f, h = f, u = f, v = f, q = f;
#pragma GCC unroll 3
                for (int k = 0; k < 3; ++k) {
                    /* r, r', r''/2 and r'''/6 = c3 at a */
                    const v4 c3 = both(cubic[k][3]);
                    const v4 b2 = cubic[k][2] + a[w]*c3, b1 = cubic[k][1] + a[w]*b2, d2 = b2 + a[w]*c3;
                    const v4 q3 = d2 + a[w]*c3, q2 = b1 + a[w]*d2, q1 = (x0[k][w] + (cubic[k][0] - c[k][0])) + a[w]*b1;
                    f = f + q1*q1; g = g + q1*q2; h = h + q2*q2;
                    u = u + q1*q3; v = v + q2*q3 + q1*c3; q = q + 0.5*(q3*q3) + q2*c3;
                }
                const v4 ih = 1/h;
                b[w] = _mm256_max_pd(_mm256_sqrt_pd(_mm256_max_pd(f*h - g*g, both(0)))*ih, both(1e-15));
                g = -g*ih;
                /* dt = g + i b leaves E = dt^2 (u + v dt + q dt^2) of r.r/2, with the
                 * slope P = i b h + dt (2u + 3v dt + 4q dt^2) and the curvature
                 * H = h + 2u: add d - H d^2/(2P), d = -E/P. Not where b is too small
                 * for that slope. */
                const v4 d2 = g*g - b[w]*b[w], e2 = 2*(g*b[w]), vb = v*b[w], ud = u + v*g;
                const v4 qr = q*d2, qi = q*e2, cr = ud + qr, ci = vb + qi;
                const v4 sr = 2*(ud + 2*qr) + v*g, si = 3*vb + 4*qi;
                const v4 er = d2*cr - e2*ci, ei = d2*ci + e2*cr;
                const v4 p0 = g*sr - b[w]*si, p1 = b[w]*(h + sr) + g*si, ip = -1/(p0*p0 + p1*p1);
                const v4 pr = p0*ip, pi = -p1*ip, h2 = 0.5*h + u;                       /* -1/P */
                const v4 dr = er*pr - ei*pi, di = er*pi + ei*pr, kr = h2*(dr*dr - di*di), ki = h2*(2*(dr*di));
                const v4 good = _mm256_cmp_pd(dr*dr + di*di, 0.0625*(b[w]*b[w]), _CMP_LT_OQ);
                a[w] = a[w] + g + _mm256_and_pd(good, dr + (kr*pr - ki*pi));
                b[w] = b[w] + _mm256_and_pd(good, di + (kr*pi + ki*pr));
            }
            v4 open[W];
            int any = 1;
            for (int it = 0; it < 12 && any; ++it) {
                v4 sr[W], si[W], d2[W];
                step(cc, xx, a, b, da, db, sr, si);
                EACH {
                    a[w] = a[w] + da[w];
                    b[w] = size(b[w] + db[w]);
                    d2[w] = da[w]*da[w] + db[w]*db[w];
                }
                for (int more = 0; more < 3 && any; ++more) {
#pragma GCC unroll 2
                    for (int h = 0; h < W; h += H) correct(cc, xx, h, a + h, b + h, sr + h, si + h, da + h, db + h);
                    v4 all = both(0);
                    /* The step solved for the curvature too, which leaves an error
                     * of 3 bow |dt|^2/(2b) in its slope. With twice that, the error
                     * left against tol b. At b = 0 the slope is only rounding:
                     * nothing above the step is added. */
                    EACH {
                        const v4 now = da[w]*da[w] + db[w]*db[w], less = _mm256_cmp_pd(now, d2[w], _CMP_LE_OQ);
                        a[w] = a[w] + _mm256_and_pd(less, da[w]);
                        b[w] = size(b[w] + _mm256_and_pd(less, db[w]));
                        open[w] = _mm256_cmp_pd(9*bow2*((d2[w]*d2[w])*now), tol*tol*((b[w]*b[w])*(b[w]*b[w])) + 1e-90, _CMP_NLE_UQ);
                        all = _mm256_or_pd(all, open[w]);
                    }
                    any = _mm256_movemask_pd(all);
                }
            }
            for (int w = 0; w < W; ++w) {
                const int left = _mm256_movemask_pd(open[w]);
                double re[4], im[4];
                _mm256_storeu_pd(re, a[w]); _mm256_storeu_pd(im, _mm256_max_pd(b[w], both(1e-15)));
                for (int i = 0; i < 4 && j + 4*w + i < m; ++i) {
                    troot[e + edges*(j + 4*w + i)] = CMPLX(re[i], im[i]);
                    flags[e + edges*(j + 4*w + i)] = !(left >> i & 1);
                }
            }
        }
    }
    return 0;
}
