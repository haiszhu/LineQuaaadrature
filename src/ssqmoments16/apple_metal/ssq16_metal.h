#ifndef SSQ16_METAL_H
#define SSQ16_METAL_H

#import <Metal/Metal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The fused singularity-swap weights of src/linux_cuda/ssq16_cuda.h for Apple
 * GPUs. A device array is a shared-storage MTLBuffer and a stream is an
 * MTLCommandBuffer. Metal has no double: in the _r64 call every FP64 value x
 * is two floats, high = (float)x then low = (float)(x - high), about 48 bits.
 * The _r32 call has FP32 inputs and outputs, as on CUDA. Every call returns
 * 0, 1 for an invalid argument, 2 when the device cannot compile the
 * kernels, or 3 for orders 8 and 4, which are not written yet. */

/* The compiled kernels, bound to one device. Blocking. */
typedef struct ssq16_metal_kernels ssq16_metal_kernels;
int ssq16_metal_create(ssq16_metal_kernels **kernels, id<MTLDevice> device);

/* Finish outstanding uses before destroying the kernels. NULL is accepted. */
int ssq16_metal_destroy(ssq16_metal_kernels *kernels);

/* The 1/R and 1/R^3 swap weights of linepot_build_ssq_weights_r64 for the
 * level-4 target-edge pairs of triangular patches of one edge order (16 or
 * 24), one threadgroup per patch. Device arrays in Fortran order.
 * offsets(patches+1) is int, a zero-based nondecreasing prefix sum of target
 * counts. levels(3,pairs), int, and roots(4,3,pairs), complex pairs (real
 * high, real low, imaginary high, imaginary low), are as
 * rf16_metal_roots_ssq_r64 returns them. The weights are good to a pair for
 * level-4 roots, which lie beside [-1,1]. The recurrences lose bits as a
 * root moves away: beyond an end, 1/R^3 is off by 2e-13 of a pair's largest
 * weight at 1.5 + 0.1i for order 16, and by 1e-13 at 1.1 + 0.05i for order
 * 24.
 *
 * gl(order) and leg(order,order) are host arrays in FP64: the Gauss-Legendre
 * nodes rounded to FP64, in increasing order and symmetric about zero, and
 * leg(k+1,j) = (k+1/2) w_j P_k(gl(j)), the table sa16_cuda_angle_r32 takes.
 * The call carries both to the device in three floats, exactly, with each
 * node's distance from the exact one, which it finds itself; nodes further
 * than 1e-14 from the Gauss nodes are an invalid argument.
 *
 * w1 and w3 have shape (2,order,3,pairs), the buffers of
 * linepot16_metal_uniform_r64. Only level 4 is written. info(3,pairs), int,
 * is 0 for a pair that succeeded or was skipped, 1 for a nonfinite root, 2
 * for a real root in [-1,1], 3 for a numerical failure: a weight outside the
 * float range, or an imaginary part below about 2e-19, whose inverse square
 * leaves it. A failed level-4 pair gets NaN in both weights. Supply distinct
 * buffers. Encodes one compute pass into commands and returns. Commit and
 * wait before host reads. */
int ssq16_metal_weights_r64(const ssq16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                            id<MTLBuffer> levels, id<MTLBuffer> roots, const double *gl, const double *leg,
                            id<MTLBuffer> w1, id<MTLBuffer> w3, id<MTLBuffer> info, id<MTLCommandBuffer> commands);

/* The same in FP32, after ssq16_cuda_weights_r32,
 * with its argument list. roots(2,3,pairs) is complex float, as
 * rf16_metal_roots_ssq_r32 returns it; gl(order) and leg(order,order) are
 * device arrays of float here, each entry of the canonical rule rounded once,
 * the same as sa16_metal_angle_r32 takes; w1 and w3 (order,3,pairs) are the
 * float buffers of linepot16_metal_uniform_r32. Only the first half of leg's
 * columns is read; parity gives the rest. The seeds and recurrences keep
 * their rounding residual in a second float; the projection is plain FP32.
 * info is as above, with 3 also for a logarithm argument out of range. */
int ssq16_metal_weights_r32(const ssq16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                            id<MTLBuffer> levels, id<MTLBuffer> roots, id<MTLBuffer> gl, id<MTLBuffer> leg,
                            id<MTLBuffer> w1, id<MTLBuffer> w3, id<MTLBuffer> info, id<MTLCommandBuffer> commands);

/* ssq16_cuda_weights5_r64 and ssq16_cuda_weights5_r32: the DLP's target
 * gradient also takes the fifth power, w5, with the layout and the routing of
 * w1 and w3. The other arguments are those of the calls above. For a root
 * whose real part is within the edge's ends, a fifth weight is of the size
 * of the imaginary part's inverse fourth power, which leaves the float range
 * below about 3e-10: such a pair gets info 3 and NaN in all three weights,
 * though w1 and w3 alone would be finite. */
int ssq16_metal_weights5_r64(const ssq16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                             id<MTLBuffer> levels, id<MTLBuffer> roots, const double *gl, const double *leg,
                             id<MTLBuffer> w1, id<MTLBuffer> w3, id<MTLBuffer> w5, id<MTLBuffer> info,
                             id<MTLCommandBuffer> commands);

int ssq16_metal_weights5_r32(const ssq16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                             id<MTLBuffer> levels, id<MTLBuffer> roots, id<MTLBuffer> gl, id<MTLBuffer> leg,
                             id<MTLBuffer> w1, id<MTLBuffer> w3, id<MTLBuffer> w5, id<MTLBuffer> info,
                             id<MTLCommandBuffer> commands);

#ifdef __cplusplus
}
#endif
#endif
