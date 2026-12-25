#include <arm_neon.h>
#include <complex.h>
#include <math.h>
#include <stdint.h>

typedef float64x2_t vec;
typedef struct { vec re, im; } complex_pair;
typedef struct { uint64x2_t swap; vec ratio, scale; } divisor;

// Use the larger denominator component in each lane, as in the Fortran
// complex division. All three coordinates and derivatives share this divisor.
static inline divisor prepare_divisor(complex_pair z)
{
    uint64x2_t swap = vcgtq_f64(vabsq_f64(z.im), vabsq_f64(z.re));
    vec lo = vbslq_f64(swap, z.re, z.im);
    vec hi = vbslq_f64(swap, z.im, z.re);
    vec ratio = lo / hi;
    return (divisor){swap, ratio, lo * ratio + hi};
}

static inline complex_pair divide(complex_pair z, divisor d)
{
    vec a = vbslq_f64(d.swap, z.im, z.re);
    vec b = vbslq_f64(d.swap, z.re, z.im);
    vec re = a + b * d.ratio;
    vec im = b - a * d.ratio;
    return (complex_pair){re / d.scale, vbslq_f64(d.swap, -im, im) / d.scale};
}

// Each lane carries a target and its own edge. Reduce in GL node order.
static void polish_two(int64_t n, const double *tx0, const double *sx0,
                       const double *tx1, const double *sx1, const double *gl,
                       const double *lambda, double complex z[2])
{
    vec relative[24][3];
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < 3; ++j)
            relative[k][j] = (vec){sx0[3*k+j] - tx0[j], sx1[3*k+j] - tx1[j]};

    vec zr = {creal(z[0]), creal(z[1])}, zi = {cimag(z[0]), cimag(z[1])};
    int active[2] = {1, 1};
    for (int it = 0; it < 5; ++it) {
        complex_pair x[3] = {0}, dx[3] = {0}, sum = {0}, q2[24];
        for (int k = 0; k < n; ++k) {
            vec r = zr - gl[k], den = r*r + zi*zi;
            vec ar = r / den, ai = -zi / den;
            vec qr = ar * lambda[k], qi = ai * lambda[k];
            sum.re += qr;
            sum.im += qi;
            for (int j = 0; j < 3; ++j) {
                x[j].re += qr * relative[k][j];
                x[j].im += qi * relative[k][j];
            }
            q2[k] = (complex_pair){qr*ar - qi*ai, qr*ai + qi*ar};
        }
        divisor s0 = prepare_divisor(sum);
        for (int j = 0; j < 3; ++j) x[j] = divide(x[j], s0);
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < 3; ++j) {
                vec diff = x[j].re - relative[k][j];
                dx[j].re += q2[k].re * diff - q2[k].im * x[j].im;
                dx[j].im += q2[k].re * x[j].im + q2[k].im * diff;
            }
        }

        // Analytic squared distance x.x, without complex conjugation.
        complex_pair value = {0}, slope = {0};
        for (int j = 0; j < 3; ++j) {
            complex_pair p = x[j], d = divide(dx[j], s0);
            value.re += p.re*p.re - p.im*p.im;
            value.im += 2*(p.re*p.im);
            slope.re += p.re*d.re - p.im*d.im;
            slope.im += p.re*d.im + p.im*d.re;
        }
        complex_pair step = divide(value, prepare_divisor((complex_pair){2*slope.re, 2*slope.im}));

        // Freeze a converged root even if its partner needs all five steps.
        for (int lane = 0; lane < 2; ++lane) {
            if (!active[lane]) continue;
            zr[lane] -= step.re[lane];
            zi[lane] -= step.im[lane];
            if (hypot(step.re[lane], step.im[lane]) <= 1e-8 * fabs(zi[lane]))
                active[lane] = 0;
        }
        if (!active[0] && !active[1]) break;
    }
    z[0] = CMPLX(zr[0], zi[0]);
    z[1] = CMPLX(zr[1], zi[1]);
}

// Two roots at a time. A last one alone fills both lanes.
int linepot16_polish_r64(int64_t n, int64_t count, const double *tx, const double *sx, const int64_t (*ids)[2],
                         const double *gl, const double *lambda, double complex *z)
{
    if (n != 16 && n != 24) return 1;
    for (int64_t j = 0; j < count; j += 2) {
        const int64_t k = j+1 < count ? j+1 : j;
        double complex pair[2] = {z[j], z[k]};
        polish_two(n, tx+3*(ids[j][1]-1), sx+3*n*(ids[j][0]-1), tx+3*(ids[k][1]-1), sx+3*n*(ids[k][0]-1),
                   gl, lambda, pair);
        z[k] = pair[1];
        z[j] = pair[0];
    }
    return 0;
}

// Declined: the loop in line3_weights.f90 runs. Only roots that ssqmoments16 takes one by one come here.
int linepot16_ssq_scale_r64(int64_t n, const double *tx, const double *sx,
                            const double *w1, const double *w3, const double *w5, double *e1, double *e3,
                            double *e5, const double *w7, double *e7)
{
    (void)n; (void)tx; (void)sx; (void)w1; (void)w3; (void)w5; (void)e1; (void)e3; (void)e5; (void)w7; (void)e7;
    return 1;
}
