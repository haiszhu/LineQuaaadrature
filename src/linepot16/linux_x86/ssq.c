#include <complex.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int linepot16_use_ssq_avx2(void)
{
    const char *b=getenv("LP16_LAPLACE_BACKEND");
    return b && !strcmp(b,"avx2") && __builtin_cpu_supports("avx2");
}

#pragma GCC push_options
#pragma GCC target("avx2")
typedef __m256d vec;

/* Barycentric polishing for one SSQ edge. Three lanes form the target-
 * relative vector numerator and the fourth sums the denominator. Preserve
 * the GL order in both reductions, including the derivative correction. */
void linepot16_polish_avx2(int64_t n,const double *tx,const double *sx,
                           const double *gl,const double *lambda,double complex *root)
{
    vec relative[24];
    double qr[24],qi[24];
    for(int k=0;k<n;k++)
        relative[k]=_mm256_setr_pd(sx[3*k]-tx[0],sx[3*k+1]-tx[1],sx[3*k+2]-tx[2],1.0);
    double complex z=*root;
    for(int iter=0;iter<5;iter++){
        vec real={0},imag={0};
        for(int k=0;k<n;k+=4){
            vec a=creal(z)-_mm256_loadu_pd(gl+k), b=_mm256_set1_pd(-cimag(z));
            vec den=a*a+b*b, w=_mm256_loadu_pd(lambda+k);
            a/=den; b/=den;
            vec r=a*w, i=b*w;
            for(int j=0;j<4;j++){
                real+=relative[k+j]*r[j];
                imag+=relative[k+j]*i[j];
            }
            _mm256_storeu_pd(qr+k,r*a-i*b);
            _mm256_storeu_pd(qi+k,r*b+i*a);
        }
        double complex den=CMPLX(real[3],imag[3]), x[3];
        vec xr={0},xi={0};
        for(int j=0;j<3;j++){
            x[j]=CMPLX(real[j],imag[j])/den;
            xr[j]=creal(x[j]); xi[j]=cimag(x[j]);
        }
        vec dr={0},di={0};
        for(int k=0;k<n;k++){
            vec diff=xr-relative[k];
            dr+=qr[k]*diff-qi[k]*xi;
            di+=qr[k]*xi+qi[k]*diff;
        }
        double complex value=0,slope=0;
        for(int j=0;j<3;j++){
            double complex dx=CMPLX(dr[j],di[j])/den;
            value+=x[j]*x[j];
            slope+=x[j]*dx;
        }
        double complex step=value/(2*slope);
        z-=step;
        if(cabs(step)<=1e-8*fabs(cimag(z)))break;
    }
    *root=z;
}

/* GL16/24 are complete groups of four nodes. Unrequested powers retain
 * their NaNs. The extra seventh power is optional in the Fortran API. */
void linepot16_ssq_scale_avx2(int64_t n,const double *tx,const double *sx,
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
