#ifndef SA16_CUDA_H
#define SA16_CUDA_H
#ifdef __cplusplus
extern "C" {
#endif

/* FP64 and FP32 Asvestas solid angles. Pass device arrays in Fortran order.
 * n = order (16 or 24), q = 29*n, p = patches, m = offsets[p].
 * offsets(p+1) is the zero-based target prefix sum. Geometry consists of
 * tx(3,m), sxbd(3,q,3,p), deriv(3,q,3,p), weights(q), ends(3,2,3,p) and
 * unit gauge(3,p). The four rules have lengths n,4n,8n,16n.
 * gl(n), wgl(n), leg(n,n) are the symmetric GL rule and Legendre transform.
 * The FP64 hi and lo arguments are retained for compatibility and may be null.
 * levels(3,m) and interleaved complex roots(3,m) match the precision
 * of rf16_cuda_roots_ssq_r64 or rf16_cuda_roots_ssq_r32.
 * Levels 0..3 use regular quadrature, 4 uses SSQ, other levels are skipped.
 * Add to ias(m) on success. A nonzero info(m) leaves that target unchanged.
 * Status 1 reports a bad root or Newton failure, 2 a moment failure,
 * 3 a nonfinite result. Use distinct buffers for inputs and outputs.
 * The caller adds the self jump separately. Enqueues on cudaStream_t stream. */
int sa16_cuda_angle_r64(int patches, int order, const int *offsets, const double *tx,
    const double *sxbd, const double *deriv, const double *weights, const double *ends,
    const double *gauge, const double *gl, const double *wgl, const double *leg,
    const double *hi, const double *lo, const int *levels, const void *roots,
    double *ias, int *info, void *stream);
int sa16_cuda_angle_r32(int patches, int order, const int *offsets, const float *tx,
    const float *sxbd, const float *deriv, const float *weights, const float *ends,
    const float *gauge, const float *gl, const float *wgl, const float *leg,
    const int *levels, const void *roots,
    float *ias, int *info, void *stream);

#ifdef __cplusplus
}
#endif
#endif
