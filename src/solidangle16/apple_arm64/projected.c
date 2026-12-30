/* The projected roots, two targets of one edge at a time, compiled without
 * contraction to match the Fortran sums. */
#include <arm_neon.h>
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include "gather.h"

typedef float64x2_t vec;
typedef struct { vec re, im; } pair_complex;

static inline pair_complex mul(pair_complex a, pair_complex b)
{
    return (pair_complex){a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re};
}

static inline pair_complex add(pair_complex a, pair_complex b)
{
    return (pair_complex){a.re + b.re, a.im + b.im};
}

static inline pair_complex scale(double s, pair_complex a)
{
    return (pair_complex){s*a.re, s*a.im};
}

static inline vec dot(const vec d[3], const double *u)
{
    return d[0]*u[0] + d[1]*u[1] + d[2]*u[2];
}

/* rfc 4. Specialize the recurrence length at the three supported GL orders. */
static inline __attribute__((always_inline))
int project(int64_t m, int n, const double *tx, const double *sx, int64_t stride,
            const int64_t *route, const double complex *seed, const double *e1,
            const double *e2, const double *leg, const double *first,
            const double *second, double complex *roots)
{
    for (int64_t j = 0; j < m; ) {
        int64_t ids[2];
        int count = gather(m, route, stride, 4, &j, 2, ids);
        if (!count) break;
        vec targets[3];
        pair_complex z;
        for (int l = 0; l < 2; ++l) {
            int64_t id = ids[l];
            for (int c = 0; c < 3; ++c) targets[c][l] = tx[3*id+c];
            z.re[l] = creal(seed[id*stride]);
            z.im[l] = cimag(seed[id*stride]);
        }

        /* Subtract the target before the transform. Moving it to the
         * constant coefficient loses accuracy for nearly real roots. */
        vec d[24][3];
        pair_complex a[24], b[24];
        for (int k = 0; k < n; ++k)
            for (int c = 0; c < 3; ++c) d[k][c] = sx[3*k+c] - targets[c];
        for (int i = 0; i < n; i += 4) {
            vec ch[4][3] = {0};
            #pragma clang loop unroll(disable)
            for (int k = 0; k < n; ++k) {
                #pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 3; ++c) ch[r][c] += leg[k*n+i+r]*d[k][c];
            }
            for (int r = 0; r < 4; ++r)
                a[i+r] = (pair_complex){dot(ch[r],e1), dot(ch[r],e2)};
        }
        /* Legendre coefficients of the derivative, as in the scalar path. */
        b[n-1] = (pair_complex){0};
        b[n-2] = a[n-1];
        for (int k = n-3; k >= 0; --k) b[k] = add(a[k+1], b[k+2]);
        for (int k = 0; k < n; ++k) b[k] = scale(2*k+1, b[k]);

        int live = (1 << count) - 1;
        for (int iter = 0; iter < 20 && live; ++iter) {
            pair_complex prev = {{1,1},{0,0}}, cur = z;
            pair_complex f = add(a[0], mul(a[1],z)), df = add(b[0], mul(b[1],z));
            #pragma clang loop unroll(full)
            for (int k = 2; k < n; ++k) {
                pair_complex p = add(mul(scale(first[k-1],z),cur), scale(-second[k-1],prev));
                f = add(f, mul(a[k],p));
                df = add(df, mul(b[k],p));
                prev = cur;
                cur = p;
            }
            /* Match gfortran's scaled complex division and freeze each
             * lane at its own first converged iterate. */
            for (int l = 0; l < count; ++l) {
                if (!(live & (1 << l))) continue;
                double x = f.re[l], y = f.im[l], u = df.re[l], v = df.im[l], dx, dy;
                if (fabs(v) > fabs(u)) {
                    double ratio = u/v, den = v + ratio*u;
                    dx = (x*ratio + y)/den;
                    dy = (y*ratio - x)/den;
                } else {
                    if (u == 0) return 0;
                    double ratio = v/u, den = u + ratio*v;
                    dx = (x + y*ratio)/den;
                    dy = (y - x*ratio)/den;
                }
                z.re[l] -= dx;
                z.im[l] -= dy;
                if (cabs(__builtin_complex(dx,dy)) <= fmax(1e-8*fabs(z.im[l]),1e-15)) {
                    roots[ids[l]] = __builtin_complex(z.re[l],z.im[l]);
                    live &= ~(1 << l);
                }
            }
        }
        if (live) return 0;  /* Fortran retries the whole edge. */
    }
    return 1;
}

int solidangle16_project_r64(int64_t m, int64_t n, const double *tx, const double *sx,
        int64_t stride, const int64_t *route, const double complex *seed, const double *e1,
        const double *e2, const double *leg, const double *first, const double *second,
        double complex *roots)
{
    if (n == 8) return !project(m,8,tx,sx,stride,route,seed,e1,e2,leg,first,second,roots);
    if (n == 16) return !project(m,16,tx,sx,stride,route,seed,e1,e2,leg,first,second,roots);
    if (n == 24) return !project(m,24,tx,sx,stride,route,seed,e1,e2,leg,first,second,roots);
    return 1;
}

/* No NEON kernel yet: the plain code of asvestas_solid_angle.f90 runs. To be optimized for this platform. */
int solidangle16_root_sums_r64(int64_t n, const double *tx, const double *sx, const double *e1, const double *e2,
                               const double *qhat, const double *dgamma, const double *beta, const double *t,
                               const double *w, const double *w1, const double *w12, const double *z, const double *root, double *sums)
{
    (void)n; (void)tx; (void)sx; (void)e1; (void)e2; (void)qhat; (void)dgamma; (void)beta; (void)t; (void)w; (void)w1; (void)w12;
    (void)z; (void)root; (void)sums;
    return 1;
}
