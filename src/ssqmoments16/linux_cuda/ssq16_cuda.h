#ifndef SSQ16_CUDA_H
#define SSQ16_CUDA_H
#ifdef __cplusplus
extern "C" {
#endif

/* GL16/GL24 scalar Laplace DLP. Device buffers in Fortran order.
   offsets(patches+1) is the zero-based target prefix sum, m=offsets[patches].
   levels(3,m) and complex FP64 roots(3,m) come from rf16_cuda_roots_ssq_r64.
   Supply separate outputs (order,3,m). Only level 4 is written.
   info(3,m) is 0 for successful or skipped pairs, 1 for a nonfinite root,
   2 for a real root in [-1,1], 3 for a numerical failure. Invalid level-4
   pairs give NaN outputs. Keep device offsets valid and levels in [0,4].
   Stream is a cudaStream_t or NULL. The return value is a CUDA error code. */
int ssq16_cuda_moments_r64(int patches, int order, const int *offsets, const int *levels,
                           const void *roots, double *i1, double *i3, int *info, void *stream);
/* DLPn also returns the fifth power with identical layout and routing. */
int ssq16_cuda_moments5_r64(int patches, int order, const int *offsets, const int *levels,
                           const void *roots, double *i1, double *i3, double *i5, int *info, void *stream);

/* Fused moments, compensated transform and rescaling. Use gl(order) and
   hi,lo(order,order) prepared once by rsqrt_pow_integrals_prepare_gl_transform_r64.
   w1 and w3 can share the output buffers of linepot16_cuda_uniform_r64. */
int ssq16_cuda_weights_r64(int patches, int order, const int *offsets, const int *levels,
                           const void *roots, const double *gl, const double *hi, const double *lo,
                           double *w1, double *w3, int *info, void *stream);
/* DLPn also returns the fifth power with identical layout and routing. */
int ssq16_cuda_weights5_r64(int patches, int order, const int *offsets, const int *levels,
                           const void *roots, const double *gl, const double *hi, const double *lo,
                           double *w1, double *w3, double *w5, int *info, void *stream);

/* Native FP32, same offsets, levels, outputs and status policy as FP64.
   Supply complex float roots from rf16_cuda_roots_ssq_r32. This first
   call returns ordinary monomial I1 and I3 moments. */
int ssq16_cuda_moments_r32(int patches, int order, const int *offsets, const int *levels,
                           const void *roots, float *i1, float *i3, int *info, void *stream);
/* DLPn also returns the fifth power with identical layout and routing. */
int ssq16_cuda_moments5_r32(int patches, int order, const int *offsets, const int *levels,
                           const void *roots, float *i1, float *i3, float *i5, int *info, void *stream);

/* Fused FP32 weights use Legendre moments directly. Supply the symmetric
   Gauss rule gl(n) and leg(n,n) in the same layout as sa16_cuda_angle_r32.
   leg(k+1,j)=(k+0.5)*wgl(j)*P_k(gl(j)). Use distinct w1,w3(n,3,m). */
int ssq16_cuda_weights_r32(int patches, int order, const int *offsets, const int *levels,
                           const void *roots, const float *gl, const float *leg,
                           float *w1, float *w3, int *info, void *stream);
/* DLPn also returns the fifth power with identical layout and routing. */
int ssq16_cuda_weights5_r32(int patches, int order, const int *offsets, const int *levels,
                           const void *roots, const float *gl, const float *leg,
                           float *w1, float *w3, float *w5, int *info, void *stream);

/* Fused affine remainder. A null w5 requests K3, otherwise K3 and K5.
   correction is interleaved complex (depth,3,m). Level 0-3 slots are
   untouched. Nonreal swaps write only w1 and correction. Real exterior
   roots write direct weights and zero correction. Check info before use. */
int ssq16_cuda_remainder_r64(int patches,int n,const int *offsets,const int *levels,
        const void *roots,const double *gl,const double *hi,const double *lo,
        double *w1,double *w3,double *w5,double *correction,int *info,void *stream);

int ssq16_cuda_remainder_r32(int patches,int n,const int *offsets,const int *levels,
        const void *roots,const float *gl,const float *leg,
        float *w1,float *w3,float *w5,float *correction,int *info,void *stream);

#ifdef __cplusplus
}
#endif
#endif
