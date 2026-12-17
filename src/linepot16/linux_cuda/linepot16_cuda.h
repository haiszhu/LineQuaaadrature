#ifndef LINEPOT16_CUDA_H
#define LINEPOT16_CUDA_H

#ifdef __cplusplus
extern "C" {
#endif

/* GL16 or GL24 scalar Laplace DLP weights on triangular source patches.
   All arrays are device pointers in Fortran order. offsets(patches+1) is
   the zero-based target prefix sum. With m=offsets[patches], n=order and
   q=29*n, use tx(3,m), sxbd(3,q,3,patches), wparam(q), p(q,n) and
   levels(3,m) from rootfinder16. Each edge stores the four consecutive
   rules of n, 4n, 8n and 16n nodes. Its first n nodes are the base rule.
   Write w1(n,3,m) and w3(n,3,m) at levels 0..3. Preserve level 4 (SSQ).
   Enqueues on cudaStream_t stream (NULL for default). Returns cudaError_t. */
int linepot16_cuda_uniform_r64(int patches, int order, const int *offsets, const double *tx,
                              const double *sxbd, const double *wparam, const double *p,
                              const int *levels, double *w1, double *w3, void *stream);
/* DLPn also returns the fifth power with identical layout and routing. */
int linepot16_cuda_uniform5_r64(int patches, int order, const int *offsets, const double *tx,
                              const double *sxbd, const double *wparam, const double *p,
                              const int *levels, double *w1, double *w3, double *w5, void *stream);

/* Native FP32. Supply the transposed table pt(n,q) in Fortran order.
   pt, w1 and w3 must be 16-byte aligned. Use the same patch-local origin
   as rf16_cuda_roots_ssq_r32 for tx and all four edge rules. Other shapes
   and the untouched SSQ slots follow the FP64 contract above. */
int linepot16_cuda_uniform_r32(int patches, int order, const int *offsets, const float *tx,
                              const float *sxbd, const float *wparam, const float *pt,
                              const int *levels, float *w1, float *w3, void *stream);
/* DLPn also returns the fifth power with identical layout and routing. */
int linepot16_cuda_uniform5_r32(int patches, int order, const int *offsets, const float *tx,
                              const float *sxbd, const float *wparam, const float *pt,
                              const int *levels, float *w1, float *w3, float *w5, void *stream);

#ifdef __cplusplus
}
#endif
#endif
