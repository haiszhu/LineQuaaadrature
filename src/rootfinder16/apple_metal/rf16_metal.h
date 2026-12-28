#ifndef RF16_METAL_H
#define RF16_METAL_H

#import <Metal/Metal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* rf16_cuda_roots_ssq_r64 and rf16_cuda_roots_ssq_r32 of
 * src/linux_cuda/rf16_cuda.h for Apple GPUs. A device array is a
 * shared-storage MTLBuffer and a stream is an MTLCommandBuffer. Metal has no
 * double: in the _r64 call every FP64 value x is two floats,
 * high = (float)x then low = (float)(x - high), about 48 bits. The _r32 call
 * is FP32 throughout, as on CUDA. Every call returns 0, 1 for an invalid
 * argument, 2 when the device cannot compile the kernels, or 3 for orders 8
 * and 4, which are not written yet. */

/* The compiled kernels, bound to one device. Blocking. */
typedef struct rf16_metal_kernels rf16_metal_kernels;
int rf16_metal_create(rf16_metal_kernels **kernels, id<MTLDevice> device);

/* Finish outstanding uses before destroying the kernels. NULL is accepted. */
int rf16_metal_destroy(rf16_metal_kernels *kernels);

/* Roots, levels and level-4 SSQ roots for every target-edge pair of count
 * triangular patches of one edge order (16 or 24), one threadgroup per patch.
 * Device arrays in Fortran order. offsets(patches+1) is int, a zero-based
 * nondecreasing prefix sum of target counts. gl(order) is a host array of the
 * distinct FP64 Gauss nodes; the call forms their barycentric weights in FP64,
 * as linepot_build_ssq_weights_r64 does, since a pair product of 23
 * differences would lose about five bits. Device inputs are float pairs:
 * tx(2,3,pairs), sx(2,order,3,3,patches), the samples of the three edges,
 * and coeff(2,16,3,3,patches), their first 16 Legendre coefficients. Supply
 * samples, targets and constant coefficients in one frame centred on each
 * patch: a pair keeps 48 bits of an offset from the patch, not of its place
 * in the caller's frame. The higher coefficients and the Gauss nodes do not
 * move with the frame. tx_low(3,pairs), sx_low(order,3,3,patches) and
 * coeff_low(2,3,3,patches) hold third floats, (float)(x - high - low): of
 * the targets, of the samples and of each component's constant and linear
 * coefficients. Supply all three or nil for all three. With them a position
 * is its FP64 value exactly, and the level-4 polish below takes its residual
 * from that: a pair's rounding of a position moves a root by about 1e-15,
 * which the weights and the solid angle amplify by 1/Im z. Without them the
 * polish takes the pairs alone.
 *
 * Per pair and edge, as in linepot_build_ssq_weights_r64 on Apple ARM64:
 * the chord seed of line_quad_root_initial_guess_r64; Newton on the
 * coefficients, stopping as src/apple_arm64/refine_batch.c does when |dt| or
 * the predicted next step 4|C||dt|^2 is below 1e-15; the scalar Newton and
 * Muller solver of line_quad_root_refine_r64 from the seed when Newton has
 * not stopped after 20 steps; the level, 0-4, with rho = exp(20/order) and
 * 1, 4, 8 and 16 panels; and at level 4 up to five barycentric Newton steps
 * on all edge nodes, stopping at |step| <= 1e-8 |Im z|. Do not repeat that
 * polish on the host. Two differences in arithmetic, each exact apart from
 * rounding: Newton takes G = c.c' and the speed c'.c' in float, since only F
 * sets the root, and the polish interpolates each edge's samples less its
 * linear Legendre part and adds that line back, in three floats, which keeps
 * the rounding of the patch's size out of the sums. A nearly double root,
 * such as a root just off the real axis beyond an edge's end, can be below
 * what pairs resolve: the solve then fails, where FP64 may converge to a
 * lower level.
 *
 * Outputs have shape (3,pairs). roots(4,3,pairs) are complex pairs (real
 * high, real low, imaginary high, imaginary low). steps is int: 1-20 for
 * Newton, 1-20 or 21-40 for the scalar solver's Newton or Muller steps, or 0
 * for a failed solve, with a NaN root and level 3. levels is int. Optional,
 * or nil: seeds(4,3,pairs), the chord seeds; marked, 1 for a seed inside an
 * L4 ellipse; polish_steps, 0 below level 4 and 1-5 at level 4, where 5 can
 * mean the limit was reached. Supply distinct buffers. Encodes one compute
 * pass into commands and returns. Commit and wait before host reads. */
int rf16_metal_roots_ssq_r64(const rf16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                             id<MTLBuffer> tx, id<MTLBuffer> tx_low, const double *gl, id<MTLBuffer> sx,
                             id<MTLBuffer> sx_low, id<MTLBuffer> coeff, id<MTLBuffer> coeff_low,
                             id<MTLBuffer> roots, id<MTLBuffer> steps, id<MTLBuffer> levels, id<MTLBuffer> seeds,
                             id<MTLBuffer> marked, id<MTLBuffer> polish_steps, id<MTLCommandBuffer> commands);

/* The same in FP32, after rf16_cuda_roots_ssq_r32,
 * with its argument list. Inputs, arithmetic and outputs are FP32; there is
 * no retry in higher precision. tx(3,pairs), gl(order), a device array here,
 * sx(order,3,3,patches) and coeff(16,3,3,patches) are float; roots and seeds
 * (2,3,pairs) are complex float, real then imaginary. Supply samples, targets
 * and constant coefficients in patch-local coordinates.
 *
 * Per pair and edge: the chord seed; 20 Newton then 20 Muller steps on the
 * coefficients with a step tolerance of 5e-7; the level, fixed before the
 * polish; and at level 4 up to five barycentric Newton steps on all edge
 * nodes, with weights formed in FP32, stopping at |step| <= 1e-8 |Im z|, the
 * CPU's threshold. steps is 1-40, or 0 for a failed solve, with a NaN root
 * and level 3. The kernel rounds each operation as written, so a scalar FP32
 * program reproduces it. Optional, or nil: seeds, marked, polish_steps. */
int rf16_metal_roots_ssq_r32(const rf16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                             id<MTLBuffer> tx, id<MTLBuffer> gl, id<MTLBuffer> sx, id<MTLBuffer> coeff,
                             id<MTLBuffer> roots, id<MTLBuffer> steps, id<MTLBuffer> levels, id<MTLBuffer> seeds,
                             id<MTLBuffer> marked, id<MTLBuffer> polish_steps, id<MTLCommandBuffer> commands);

#ifdef __cplusplus
}
#endif
#endif
