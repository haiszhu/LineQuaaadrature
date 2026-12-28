#ifndef LINEPOT16_METAL_H
#define LINEPOT16_METAL_H

#import <Metal/Metal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* linepot16_cuda_uniform_r64 and linepot16_cuda_uniform_r32 of
 * src/linux_cuda/linepot16_cuda.h for Apple GPUs. A device array is a
 * shared-storage MTLBuffer and a stream is an MTLCommandBuffer. Metal has no
 * double: in the _r64 call every FP64 value x is two floats,
 * high = (float)x then low = (float)(x - high), about 48 bits. The _r32 call
 * is FP32 throughout, as on CUDA. Every call returns 0, 1 for an invalid
 * argument, 2 when the device cannot compile the kernels, or 3 for orders 8
 * and 4, which are not written yet. */

/* The compiled kernels, bound to one device. Blocking. */
typedef struct linepot16_metal_kernels linepot16_metal_kernels;
int linepot16_metal_create(linepot16_metal_kernels **kernels, id<MTLDevice> device);

/* Finish outstanding uses before destroying the kernels. NULL is accepted. */
int linepot16_metal_destroy(linepot16_metal_kernels *kernels);

/* The 1/R and 1/R^3 weights of linepot16_line3weights_uniform_refinement_r64
 * for the three edges of triangular patches of one edge order (16 or 24), one
 * threadgroup per patch. Device arrays in Fortran order. offsets(patches+1) is
 * int, a zero-based nondecreasing prefix sum of target counts. With
 * q = 29*order, the device inputs are float pairs: tx(2,3,pairs);
 * sxbd(2,3,q,3,patches), each edge's four consecutive rules of order, 4, 8
 * and 16 times order nodes, the first being the base nodes; wparam(2,q) and
 * p(2,q,order), the weights of those rules and the interpolation from the
 * base nodes to them. Supply nodes and targets in one frame centred on each
 * patch: a pair keeps 48 bits of an offset from the patch, not of its place
 * in the caller's frame. The weights do not change when a patch and its
 * targets are scaled together, so keep squared distances well inside the
 * float range. levels(3,pairs) is int, as rf16_metal_roots_ssq_r64 returns it.
 *
 * w1 and w3 have shape (2,order,3,pairs). Levels 0-3 are written. Level 4
 * belongs to the singularity swap and any other level is invalid: both are
 * left alone. When p's block of the base nodes is the identity, a level-0
 * pair gets wparam for both weights, as on the CPU. The effective weights,
 * the seventh power and the solid angles are not formed; the fifth power has
 * its own call below. Supply
 * distinct output buffers. Encodes one compute pass into commands and
 * returns. Commit and wait before host reads. */
int linepot16_metal_uniform_r64(const linepot16_metal_kernels *kernels, int patches, int order,
                                id<MTLBuffer> offsets, id<MTLBuffer> tx, id<MTLBuffer> sxbd, id<MTLBuffer> wparam,
                                id<MTLBuffer> p, id<MTLBuffer> levels, id<MTLBuffer> w1, id<MTLBuffer> w3,
                                id<MTLCommandBuffer> commands);

/* The same in FP32, after linepot16_cuda_uniform_r32,
 * with its argument list. Every floating-point
 * array is float: tx(3,pairs), sxbd(3,q,3,patches), wparam(q), w1 and w3
 * (order,3,pairs), and pt(order,q), the transposed table
 * pt = transpose(real(p,c_float)) of the CPU's p(q,order). Centre targets and
 * nodes on one patch-local origin before conversion to FP32. levels(3,pairs)
 * is int, as rf16_metal_roots_ssq_r32 returns it. The kernel uses FP32 FMA
 * and rsqrt with no higher-precision correction and adds a pair's terms in
 * node order. */
int linepot16_metal_uniform_r32(const linepot16_metal_kernels *kernels, int patches, int order,
                                id<MTLBuffer> offsets, id<MTLBuffer> tx, id<MTLBuffer> sxbd, id<MTLBuffer> wparam,
                                id<MTLBuffer> pt, id<MTLBuffer> levels, id<MTLBuffer> w1, id<MTLBuffer> w3,
                                id<MTLCommandBuffer> commands);

/* linepot16_cuda_uniform5_r64 and linepot16_cuda_uniform5_r32: the DLP's
 * target gradient also takes the fifth power, w5, with the layout and the
 * routing of w1 and w3. A level-0 pair of an identity p gets wparam for it
 * too. The other arguments are those of the calls above. */
int linepot16_metal_uniform5_r64(const linepot16_metal_kernels *kernels, int patches, int order,
                                 id<MTLBuffer> offsets, id<MTLBuffer> tx, id<MTLBuffer> sxbd, id<MTLBuffer> wparam,
                                 id<MTLBuffer> p, id<MTLBuffer> levels, id<MTLBuffer> w1, id<MTLBuffer> w3,
                                 id<MTLBuffer> w5, id<MTLCommandBuffer> commands);

int linepot16_metal_uniform5_r32(const linepot16_metal_kernels *kernels, int patches, int order,
                                 id<MTLBuffer> offsets, id<MTLBuffer> tx, id<MTLBuffer> sxbd, id<MTLBuffer> wparam,
                                 id<MTLBuffer> pt, id<MTLBuffer> levels, id<MTLBuffer> w1, id<MTLBuffer> w3,
                                 id<MTLBuffer> w5, id<MTLCommandBuffer> commands);

#ifdef __cplusplus
}
#endif
#endif
