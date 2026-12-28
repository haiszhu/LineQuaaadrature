#ifndef SA16_METAL_H
#define SA16_METAL_H

#import <Metal/Metal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The Asvestas solid angles of src/linux_cuda/sa16_cuda.h for Apple GPUs. A
 * device array is a shared-storage MTLBuffer and a stream is an
 * MTLCommandBuffer. Metal has no double: in the _r64 call an FP64 value x is
 * two floats, high = (float)x then low = (float)(x - high), about 48 bits. A
 * position has a third float, (float)(x - high - low), in an array of its
 * own: the three are the FP64 value exactly. The _r32 call has FP32 inputs
 * and outputs, as on CUDA. Every call returns 0, 1 for an invalid argument,
 * 2 when the device cannot compile or hold the kernels, or 3 for orders 8 and
 * 4, which are not written yet. */

/* The compiled kernels, bound to one device. Blocking. */
typedef struct sa16_metal_kernels sa16_metal_kernels;
int sa16_metal_create(sa16_metal_kernels **kernels, id<MTLDevice> device);

/* Finish outstanding uses before destroying the kernels. NULL is accepted. */
int sa16_metal_destroy(sa16_metal_kernels *kernels);

/* The solid angles of solidangle_evaluate_solid_angle_integral_fast_r64
 * for triangular patches of one edge order (16 or 24), one threadgroup per
 * patch. Device arrays in Fortran order, with n = order, q = 29 n, p =
 * patches and m = offsets(p+1). offsets(p+1) is int, a zero-based
 * nondecreasing prefix sum of target counts. The geometry is tx(2,3,m),
 * sxbd(2,3,q,3,p), deriv(2,3,q,3,p), weights(2,q), ends(2,3,2,3,p) and the
 * unit gauge(2,3,p), as float pairs; tx_low(3,m), sxbd_low(3,q,3,p) and
 * ends_low(3,2,3,p) hold the positions' third floats. The positions of a
 * patch and of its targets share one origin; any origin serves. The four
 * rules of an edge have n, 4n, 8n and 16n nodes, in that order.
 *
 * gl(order) is a host array in FP64: the Gauss-Legendre nodes rounded to
 * FP64, in increasing order and symmetric about zero, the first n nodes'
 * parameters. The call finds the exact nodes, the weights and the Legendre
 * transform beside them itself; nodes further than 1e-14 from the Gauss
 * nodes are an invalid argument.
 *
 * levels(3,m), int, and roots(4,3,m), complex pairs (real high, real low,
 * imaginary high, imaginary low), are as rf16_metal_roots_ssq_r64 returns
 * them. Levels 0 to 3 use the level's regular rule, 4 the singularity swap,
 * and any other level skips the edge.
 *
 * ias(2,m) receives the sum of its value and the target's three edges.
 * info(m), int, is 0 for a target that succeeded; otherwise its ias is left
 * as it was and info is 1 for a root that is not finite or a projected root
 * Newton's iteration does not reach, 2 for a level-4 root or projected root
 * within 1e-10 of [-1,1], 3 for an angle that is not finite. The caller adds
 * the self jump separately. Supply distinct buffers for ias and info.
 * Encodes one compute pass into commands and returns. Commit and wait before
 * host reads. */
int sa16_metal_angle_r64(const sa16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                         id<MTLBuffer> tx, id<MTLBuffer> tx_low, id<MTLBuffer> sxbd, id<MTLBuffer> sxbd_low,
                         id<MTLBuffer> deriv, id<MTLBuffer> weights, id<MTLBuffer> ends, id<MTLBuffer> ends_low,
                         id<MTLBuffer> gauge, const double *gl, id<MTLBuffer> levels, id<MTLBuffer> roots,
                         id<MTLBuffer> ias, id<MTLBuffer> info, id<MTLCommandBuffer> commands);

/* The same in FP32, after sa16_cuda_angle_r32, with its argument list:
 * every array is float, tx(3,m), sxbd(3,q,3,p), deriv(3,q,3,p), weights(q),
 * ends(3,2,3,p), gauge(3,p), and the base rule is on the device, gl(n),
 * wgl(n) and leg(n,n) with leg(k+1,j) = (k+1/2) wgl(j) P_k(gl(j)), each entry
 * rounded once. Express the positions of a patch, its ends, its targets and
 * the rootfinder's geometry in one frame of the patch's own before rounding
 * to float. levels(3,m) and roots(2,3,m), complex float, are as
 * rf16_metal_roots_ssq_r32 returns them. ias(m) is float; info(m) is as
 * above, with 2 for level-4 moments that fail. */
int sa16_metal_angle_r32(const sa16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                         id<MTLBuffer> tx, id<MTLBuffer> sxbd, id<MTLBuffer> deriv, id<MTLBuffer> weights,
                         id<MTLBuffer> ends, id<MTLBuffer> gauge, id<MTLBuffer> gl, id<MTLBuffer> wgl,
                         id<MTLBuffer> leg, id<MTLBuffer> levels, id<MTLBuffer> roots, id<MTLBuffer> ias,
                         id<MTLBuffer> info, id<MTLCommandBuffer> commands);

#ifdef __cplusplus
}
#endif
#endif
