#ifndef RF16_CUDA_H
#define RF16_CUDA_H
#ifdef __cplusplus
extern "C" {
#endif

/* Common roots for line quadrature on triangular patches, before SSQ polishing.
   Device arrays in Fortran order. offsets(patches+1) is a zero-based prefix
   sum of target counts. Inputs are tx(3,pairs), gl(order), sx(order,3,3,patches)
   and the first 16 Legendre coefficients coeff(16,3,3,patches).
   Outputs have shape (3,pairs). roots and optional seeds are complex doubles
   (interleaved real and imaginary parts). steps is 1..20 for Newton, 21..40
   for Muller, or 0 on failure (NaN root and level 3). levels is 0..4.
   Optional marked is 1 for chord seeds inside an L4 ellipse and 0 otherwise.
   Enqueues on cudaStream_t stream (NULL for default). Returns cudaError_t. */
int rf16_cuda_roots_r64(int patches, int order, const int *offsets, const double *tx, const double *gl,
                        const double *sx, const double *coeff, void *roots, int *steps, int *levels,
                        void *seeds, int *marked, void *stream);

/* Optional 5/8/16-term predictor. The other arguments match rf16_cuda_roots_r64.
   accepted(3,pairs) is optional. 1 means the predictor passed the full checks.
   0 means the original solver was used. Steps count the selected path only. */
int rf16_cuda_roots_progressive_r64(int patches, int order, const int *offsets, const double *tx,
                                    const double *gl, const double *sx, const double *coeff,
                                    void *roots, int *steps, int *levels, void *seeds, int *marked,
                                    int *accepted, void *stream);

/* Guarded progressive FP64 solve, then up to five barycentric Newton
   steps on level 4 only. Do not repeat this polish on the host. Steps
   and levels describe the common solve. Optional polish_steps(3,pairs)
   is zero for skipped roots and 1..5 for level 4. */
int rf16_cuda_roots_ssq_r64(int patches, int order, const int *offsets, const double *tx,
                            const double *gl, const double *sx, const double *coeff, void *roots,
                            int *steps, int *levels, void *seeds, int *marked, int *polish_steps,
                            void *stream);

/* Native FP32, same shapes and status codes as rf16_cuda_roots_r64.
   roots and seeds are interleaved pairs of floats. Use patch-local inputs.
   Rounding can reverse the chord sign. */
int rf16_cuda_roots_r32(int patches, int order, const int *offsets, const float *tx, const float *gl,
                        const float *sx, const float *coeff, void *roots, int *steps, int *levels,
                        void *seeds, int *marked, void *stream);

/* Same FP32 solve, followed in the same block by up to five FP32
   barycentric Newton steps on level 4 only. Levels and steps refer to
   the common solve. Optional int polish_steps(3,pairs) is 0 for skipped
   pairs, 1..5 otherwise. The returned SSQ roots are already polished. */
int rf16_cuda_roots_ssq_r32(int patches, int order, const int *offsets, const float *tx,
                            const float *gl, const float *sx, const float *coeff, void *roots,
                            int *steps, int *levels, void *seeds, int *marked, int *polish_steps,
                            void *stream);

#ifdef __cplusplus
}
#endif
#endif
