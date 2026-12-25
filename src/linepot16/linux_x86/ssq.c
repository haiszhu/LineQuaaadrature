#include <complex.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int use_avx2(void)
{
    const char *b=getenv("LP16_LAPLACE_BACKEND");
    return b && !strcmp(b,"avx2") && __builtin_cpu_supports("avx2");
}

#pragma GCC push_options
#pragma GCC target("avx2")
typedef __m256d vec;

typedef struct { vec re, im; } complex4;
typedef struct { vec swap, ratio, scale; } divisor;

/* Scale by the larger component independently in each complex division.
 * The three coordinates and their derivatives share the same divisor. */
static inline divisor prepare_divisor(complex4 z)
{
    vec sign = _mm256_set1_pd(-0.0);
    vec swap = _mm256_cmp_pd(_mm256_andnot_pd(sign,z.im),_mm256_andnot_pd(sign,z.re),_CMP_GT_OQ);
    vec lo = _mm256_blendv_pd(z.im,z.re,swap), hi = _mm256_blendv_pd(z.re,z.im,swap);
    vec ratio = lo/hi;
    return (divisor){swap,ratio,lo*ratio+hi};
}

static inline complex4 divide(complex4 z, divisor d)
{
    vec a = _mm256_blendv_pd(z.re,z.im,d.swap), b = _mm256_blendv_pd(z.im,z.re,d.swap);
    vec im = b-a*d.ratio;
    return (complex4){(a+b*d.ratio)/d.scale, _mm256_blendv_pd(im,-im,d.swap)/d.scale};
}

/* Each lane owns an (edge, target) pair, indexed from one by Fortran.
 * Subtract the target before interpolation and reduce in GL node order. */
static void polish_four(int64_t n, const double *tx, const double *sx, const int64_t ids[4][2],
                        const double *gl, const double *lambda, double complex z[4])
{
    vec relative[24][3], zr, zi, target[3];
    const double *s[4];
    for (int j = 0; j < 4; ++j) {
        s[j] = sx+3*n*(ids[j][0]-1);
        for (int c = 0; c < 3; ++c) target[c][j] = tx[3*(ids[j][1]-1)+c];
        zr[j] = creal(z[j]);
        zi[j] = cimag(z[j]);
    }
    for (int k = 0; k < n; ++k)
        for (int c = 0; c < 3; ++c) {
            int p = 3*k+c;
            relative[k][c] = _mm256_setr_pd(s[0][p],s[1][p],s[2][p],s[3][p])-target[c];
        }
    int active = 15;
    for (int it = 0; it < 5; ++it) {
        complex4 x[3] = {0}, dx[3] = {0}, sum = {0}, q2[24];
        for (int k = 0; k < n; ++k) {
            vec delta = zr-gl[k], den = delta*delta+zi*zi;
            vec ar = delta/den, ai = -zi/den;
            vec qr = ar*lambda[k], qi = ai*lambda[k];
            sum.re += qr;
            sum.im += qi;
            for (int c = 0; c < 3; ++c) {
                x[c].re += qr*relative[k][c];
                x[c].im += qi*relative[k][c];
            }
            q2[k] = (complex4){qr*ar-qi*ai, qr*ai+qi*ar};
        }
        divisor s0 = prepare_divisor(sum);
        for (int c = 0; c < 3; ++c) x[c] = divide(x[c],s0);
        for (int k = 0; k < n; ++k) {
            for (int c = 0; c < 3; ++c) {
                vec diff = x[c].re-relative[k][c];
                dx[c].re += q2[k].re*diff-q2[k].im*x[c].im;
                dx[c].im += q2[k].re*x[c].im+q2[k].im*diff;
            }
        }
        complex4 value = {0}, slope = {0};
        for (int c = 0; c < 3; ++c) {
            complex4 p = x[c], d = divide(dx[c],s0);
            value.re += p.re*p.re-p.im*p.im;
            value.im += 2*(p.re*p.im);
            slope.re += p.re*d.re-p.im*d.im;
            slope.im += p.re*d.im+p.im*d.re;
        }
        complex4 step = divide(value,prepare_divisor((complex4){2*slope.re,2*slope.im}));
        /* A nearly real exterior root may need more steps than its neighbors. */
        for (int j = 0; j < 4; ++j) {
            if (!(active & (1<<j))) continue;
            zr[j] -= step.re[j];
            zi[j] -= step.im[j];
            if (step.re[j]*step.re[j]+step.im[j]*step.im[j] <= 1e-16*zi[j]*zi[j]) active &= ~(1<<j);
        }
        if (!active) break;
    }
    for (int j = 0; j < 4; ++j) z[j] = CMPLX(zr[j],zi[j]);
}

/* GL16/24 are complete groups of four nodes. Unrequested powers retain
 * their NaNs. The extra seventh power is optional in the Fortran API. */
static void scale(int64_t n,const double *tx,const double *sx,
       const double *w1,const double *w3,const double *w5,double *e1,double *e3,
       double *e5,const double *w7,double *e7)
{
    for(int k=0;k<n;k+=4){
        const double *s=sx+3*k;
        vec x=_mm256_setr_pd(s[0],s[3],s[6],s[9])-tx[0];
        vec y=_mm256_setr_pd(s[1],s[4],s[7],s[10])-tx[1];
        vec z=_mm256_setr_pd(s[2],s[5],s[8],s[11])-tx[2];
        vec d=x*x+y*y+z*z,r=_mm256_sqrt_pd(d);
        _mm256_storeu_pd(e1+k,_mm256_loadu_pd(w1+k)/r);
        _mm256_storeu_pd(e3+k,_mm256_loadu_pd(w3+k)/(r*d));
        _mm256_storeu_pd(e5+k,_mm256_loadu_pd(w5+k)/(r*d*d));
        if(w7 && e7)_mm256_storeu_pd(e7+k,_mm256_loadu_pd(w7+k)/(r*d*d*d));
    }
}
#pragma GCC pop_options

/* Four lanes. A short group repeats its last root in the lanes left over. */
int linepot16_polish_r64(int64_t n, int64_t count, const double *tx, const double *sx, const int64_t (*ids)[2],
                         const double *gl, const double *lambda, double complex *z)
{
    if ((n != 16 && n != 24) || !use_avx2()) return 1;
    int64_t pairs[4][2];
    double complex roots[4];
    for (int64_t j = 0; j < 4; ++j) {
        const int64_t k = j < count ? j : count-1;
        pairs[j][0] = ids[k][0];
        pairs[j][1] = ids[k][1];
        roots[j] = z[k];
    }
    polish_four(n, tx, sx, (const int64_t (*)[2])pairs, gl, lambda, roots);
    for (int64_t j = 0; j < count; ++j) z[j] = roots[j];
    return 0;
}

int linepot16_ssq_scale_r64(int64_t n, const double *tx, const double *sx,
                            const double *w1, const double *w3, const double *w5, double *e1, double *e3,
                            double *e5, const double *w7, double *e7)
{
    if ((n != 16 && n != 24) || !use_avx2()) return 1;
    scale(n, tx, sx, w1, w3, w5, e1, e3, e5, w7, e7);
    return 0;
}
