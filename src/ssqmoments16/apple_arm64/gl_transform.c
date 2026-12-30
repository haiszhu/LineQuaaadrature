#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

/* Error-free two-sum and FMA product residual, with a separate accumulated
 * correction. Reassociation and fast-math would destroy the residuals. */
static inline void accumulate(float64x2_t coefficient_hi, float64x2_t coefficient_lo,
                              float64x2_t moment, float64x2_t *total, float64x2_t *correction)
{
    float64x2_t term = vmulq_f64(coefficient_hi,moment);
    float64x2_t next = vaddq_f64(*total,term);
    float64x2_t delta = vsubq_f64(next,*total);
    float64x2_t error = vaddq_f64(vsubq_f64(*total,vsubq_f64(next,delta)),vsubq_f64(term,delta));
    error = vaddq_f64(error,vfmaq_f64(vnegq_f64(term),coefficient_hi,moment));
    error = vaddq_f64(error,vmulq_f64(coefficient_lo,moment));
    *correction = vaddq_f64(*correction,error);
    *total = next;
}

/* The same compensated product without the low part. */
static inline void accumulate_hi(float64x2_t coefficient, float64x2_t moment,
                                 float64x2_t *total, float64x2_t *correction)
{
    float64x2_t term = vmulq_f64(coefficient,moment);
    float64x2_t next = vaddq_f64(*total,term);
    float64x2_t delta = vsubq_f64(next,*total);
    float64x2_t error = vaddq_f64(vsubq_f64(*total,vsubq_f64(next,delta)),vsubq_f64(term,delta));
    *correction = vaddq_f64(*correction,vsubq_f64(error,vfmsq_f64(term,coefficient,moment)));
    *total = next;
}

/* Lanes swapped: rows (r+1, r) of a loaded pair (r, r+1). */
static inline float64x2_t swap(float64x2_t x) { return vextq_f64(x,x,1); }

/* (even + sign*odd) + the corrections and low-part sum, with an exact
 * two-sum of the leading terms. */
static inline float64x2_t combine(float64x2_t even, float64x2_t even_correction,
                                  float64x2_t odd, float64x2_t odd_correction,
                                  float64x2_t low)
{
    float64x2_t sum = vaddq_f64(even,odd);
    float64x2_t back = vsubq_f64(sum,even);
    float64x2_t error = vaddq_f64(vsubq_f64(even,vsubq_f64(sum,back)),vsubq_f64(odd,back));
    error = vaddq_f64(vaddq_f64(error,vaddq_f64(even_correction,odd_correction)),low);
    return vaddq_f64(sum,error);
}

/* Gauss nodes are antisymmetric, so row n-1-i of the monomial-to-node
 * transform is row i with odd powers negated. The even- and odd-power
 * compensated sums of row i then give both rows, halving the products.
 * Low parts are summed per row and need no symmetry. Every mirrored high
 * coefficient is compared bit for bit; on any mismatch the routine returns
 * 0 and leaves the moments for the general kernel. n must be even. Two rows
 * per pass keep all accumulators in registers. */
static int apply_symmetric(int64_t n, const double *hi, const double *lo, double *moments)
{
    double result[48];
    const uint64x2_t sign = vdupq_n_u64(0x8000000000000000ULL);
    uint64x2_t mismatch = vdupq_n_u64(0);
    for (int64_t row=0; row<n/2; row+=2) {
        const int64_t mirror = n-2-row;
        /* e/o even/odd power, 0/1 moment column, t/c total/correction,
         * l/m low-part sums of rows (row,row+1) and of their mirrors. */
        const float64x2_t zero = vdupq_n_f64(0);
        float64x2_t e0t=zero, e0c=zero, e1t=zero, e1c=zero, o0t=zero, o0c=zero, o1t=zero, o1c=zero;
        float64x2_t l0=zero, l1=zero, m0=zero, m1=zero;
        for (int64_t column=0; column<n; column+=2) {
            const double *h=hi+column*n, *l=lo+column*n;
            /* Even power. */
            float64x2_t c=vld1q_f64(h+row), r=swap(vld1q_f64(h+mirror));
            mismatch=vorrq_u64(mismatch,veorq_u64(vreinterpretq_u64_f64(c),vreinterpretq_u64_f64(r)));
            float64x2_t x0=vdupq_n_f64(moments[column]), x1=vdupq_n_f64(moments[n+column]);
            accumulate_hi(c,x0,&e0t,&e0c);
            accumulate_hi(c,x1,&e1t,&e1c);
            float64x2_t a=vld1q_f64(l+row), b=swap(vld1q_f64(l+mirror));
            l0=vfmaq_f64(l0,a,x0); l1=vfmaq_f64(l1,a,x1);
            m0=vfmaq_f64(m0,b,x0); m1=vfmaq_f64(m1,b,x1);
            /* Odd power: the mirror coefficient has the opposite sign. */
            h+=n; l+=n;
            c=vld1q_f64(h+row); r=swap(vld1q_f64(h+mirror));
            mismatch=vorrq_u64(mismatch,veorq_u64(veorq_u64(vreinterpretq_u64_f64(c),vreinterpretq_u64_f64(r)),sign));
            x0=vdupq_n_f64(moments[column+1]); x1=vdupq_n_f64(moments[n+column+1]);
            accumulate_hi(c,x0,&o0t,&o0c);
            accumulate_hi(c,x1,&o1t,&o1c);
            a=vld1q_f64(l+row); b=swap(vld1q_f64(l+mirror));
            l0=vfmaq_f64(l0,a,x0); l1=vfmaq_f64(l1,a,x1);
            m0=vfmaq_f64(m0,b,x0); m1=vfmaq_f64(m1,b,x1);
        }
        vst1q_f64(result+row, combine(e0t,e0c,o0t,o0c,l0));
        vst1q_f64(result+n+row, combine(e1t,e1c,o1t,o1c,l1));
        /* Mirror lanes are swapped back to row order. */
        vst1q_f64(result+mirror, swap(combine(e0t,e0c,vnegq_f64(o0t),vnegq_f64(o0c),m0)));
        vst1q_f64(result+n+mirror, swap(combine(e1t,e1c,vnegq_f64(o1t),vnegq_f64(o1c),m1)));
    }
    if (vmaxvq_u32(vreinterpretq_u32_u64(mismatch))!=0) return 0;
    memcpy(moments,result,2*n*sizeof(double));
    return 1;
}

/* For a single moment vector use four rows and their mirrors at once.
 * The low parts of the mirrored rows are independent. As in apply_symmetric,
 * leave the input untouched if the high parts fail the symmetry check. */
int ssqmoments16_apply_gl_one_r64(int64_t n, const double *hi, const double *lo, double *moments)
{
    if (n != 16 && n != 24) return 1;
    double result[24];
    const uint64x2_t sign = vdupq_n_u64(0x8000000000000000ULL);
    uint64x2_t mismatch = vdupq_n_u64(0);
    for (int64_t row = 0; row < n/2; row += 4) {
        float64x2_t sum[2][2] = {0}, correction[2][2] = {0}, low[2] = {0}, mirror_low[2] = {0};
        #pragma clang loop unroll(disable)
        for (int64_t k = 0; k < n; k += 2) {
            #pragma clang loop unroll(full)
            for (int odd = 0; odd < 2; ++odd) {
                const double *h = hi+(k+odd)*n, *l = lo+(k+odd)*n;
                const float64x2_t x = vdupq_n_f64(moments[k+odd]);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 2; ++i) {
                    const int64_t r = row+2*i, mirror = n-2-r;
                    const float64x2_t c = vld1q_f64(h+r);
                    const float64x2_t other = swap(vld1q_f64(h+mirror));
                    uint64x2_t diff = veorq_u64(vreinterpretq_u64_f64(c),vreinterpretq_u64_f64(other));
                    mismatch = vorrq_u64(mismatch,odd ? veorq_u64(diff,sign) : diff);
                    accumulate_hi(c,x,&sum[odd][i],&correction[odd][i]);
                    low[i] = vfmaq_f64(low[i],vld1q_f64(l+r),x);
                    mirror_low[i] = vfmaq_f64(mirror_low[i],vld1q_f64(l+mirror),x);
                }
            }
        }
        for (int i = 0; i < 2; ++i) {
            const int64_t r = row+2*i;
            vst1q_f64(result+r,combine(sum[0][i],correction[0][i],sum[1][i],correction[1][i],low[i]));
            vst1q_f64(result+n-2-r,swap(combine(sum[0][i],correction[0][i],vnegq_f64(sum[1][i]),
                                               vnegq_f64(correction[1][i]),swap(mirror_low[i]))));
        }
    }
    if (vmaxvq_u32(vreinterpretq_u32_u64(mismatch)) != 0) return 1;
    memcpy(moments,result,n*sizeof(double));
    return 0;
}

/* Fortran column-major matrices.
 * Four independent vector accumulators hide the dependent sum latency and
 * reuse each matrix load for both moment columns. */
int ssqmoments16_apply_gl_r64(int64_t n, const double *hi, const double *lo, double *moments)
{
    if (n != 8 && n != 16 && n != 24) return 1;
    if (apply_symmetric(n,hi,lo,moments)) return 0;
    double result[48];
    for (int row=0; row<n; row+=4) {
        float64x2_t first0=vdupq_n_f64(0), first1=first0, second0=first0, second1=first0;
        float64x2_t correction00=first0, correction01=first0, correction10=first0, correction11=first0;
        for (int column=0; column<n; ++column) {
            float64x2_t hi0=vld1q_f64(hi+column*n+row), hi1=vld1q_f64(hi+column*n+row+2);
            float64x2_t lo0=vld1q_f64(lo+column*n+row), lo1=vld1q_f64(lo+column*n+row+2);
            float64x2_t moment0=vdupq_n_f64(moments[column]), moment1=vdupq_n_f64(moments[n+column]);
            accumulate(hi0,lo0,moment0,&first0,&correction00);
            accumulate(hi1,lo1,moment0,&first1,&correction01);
            accumulate(hi0,lo0,moment1,&second0,&correction10);
            accumulate(hi1,lo1,moment1,&second1,&correction11);
        }
        vst1q_f64(result+row,vaddq_f64(first0,correction00));
        vst1q_f64(result+row+2,vaddq_f64(first1,correction01));
        vst1q_f64(result+n+row,vaddq_f64(second0,correction10));
        vst1q_f64(result+n+row+2,vaddq_f64(second1,correction11));
    }
    memcpy(moments,result,2*n*sizeof(double));
    return 0;
}
