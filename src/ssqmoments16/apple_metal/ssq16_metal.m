// Host side of the Metal singularity-swap weights, in float pairs and in
// FP32, after src/linux_cuda/ssq_fp32.cu.
#import "ssq16_metal.h"
#include <math.h>

// Threads in a threadgroup and targets per pass over the queue, which holds
// six bytes a target in threadgroup memory.
#ifndef SSQ16_METAL_WEIGHTS
#define SSQ16_METAL_WEIGHTS 64, 512
#endif
// The same for the FP32 kernels.
#ifndef SSQ16_METAL_WEIGHTS_R32
#define SSQ16_METAL_WEIGHTS_R32 64, 512
#endif

extern const char ssq16_metal_source[], ssq16_metal_source_r32[];

@interface Ssq16MetalKernels : NSObject {
@public
    // [precision][fifth][order]: float pairs then FP32, 1/R^5 or not, 16 then 24
    id<MTLComputePipelineState> weights[2][2][2];
}
@end
@implementation Ssq16MetalKernels
@end

int ssq16_metal_create(ssq16_metal_kernels **kernels, id<MTLDevice> device)
{
    static const int layouts[2][2] = {{SSQ16_METAL_WEIGHTS}, {SSQ16_METAL_WEIGHTS_R32}};
    if (!kernels) return 1;
    *kernels = NULL;
    if (!device) return 1;
    Ssq16MetalKernels *k = [Ssq16MetalKernels new];
    const char *source[] = {ssq16_metal_source, ssq16_metal_source_r32};
    NSString *name[] = {@"weights16", @"weights24", @"weights16_5", @"weights24_5"};
    // The float-pair library, then the FP32 one, with the same kernel names.
    for (int precision = 0; precision < 2; ++precision) {
        const int *layout = layouts[precision];
        // 32 KiB of threadgroup memory: the queue and its counter.
        if (layout[0] < 1 || layout[1] < 1 || 6 * layout[1] + 4 > 32768) return 2;
        MTLCompileOptions *options = [MTLCompileOptions new];
        // The float pairs and triples need every operation rounded as written.
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        options.preprocessorMacros = @{@"THREADS": @(layout[0]), @"BATCH": @(layout[1])};
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source[precision]) options:options error:&error];
        if (!library) {
            NSLog(@"ssqmoments16 Metal kernels: %@", error.localizedDescription);
            return 2;
        }
        for (int i = 0; i < 4; ++i) {
            id<MTLComputePipelineState> pipeline =
                [device newComputePipelineStateWithFunction:[library newFunctionWithName:name[i]] error:&error];
            if (!pipeline || (int)pipeline.maxTotalThreadsPerThreadgroup < layout[0]) {
                NSLog(@"ssqmoments16 Metal %@: %@", name[i],
                      error ? error.localizedDescription : @"unsupported threadgroup size");
                return 2;
            }
            k->weights[precision][i / 2][i % 2] = pipeline;
        }
    }
    *kernels = (ssq16_metal_kernels *)(__bridge_retained void *)k;
    return 0;
}

int ssq16_metal_destroy(ssq16_metal_kernels *kernels)
{
    if (kernels) (void)(__bridge_transfer Ssq16MetalKernels *)(void *)kernels;
    return 0;
}

// An FP64 value in three floats, exactly.
static void split(double x, float *f)
{
    f[0] = (float)x;
    f[1] = (float)(x - f[0]);
    f[2] = (float)(x - f[0] - f[1]);
}

// x less the root of P_n beside it, by one Newton step. At an FP64 node P_n
// is of the size of a rounding error, so Bonnet's recurrence runs in two
// doubles, high then low.
#pragma STDC FP_CONTRACT OFF
static double node_error(int n, double x)
{
    double ph = 1, pl = 0, qh = x, ql = 0; // P_{k-1} and P_k
    for (int k = 1; k < n; ++k) {
        const double c = 2 * k + 1, th = x * qh, tl = fma(x, qh, -th) + x * ql;
        const double uh = c * th, ul = fma(c, th, -uh) + c * tl, vh = k * ph, vl = fma(k, ph, -vh) + k * pl;
        const double sh = uh - vh, e = sh - uh, sl = (uh - (sh - e)) - (vh + e) + (ul - vl);
        const double rh = sh / (k + 1), rl = (fma(-rh, k + 1, sh) + sl) / (k + 1);
        ph = qh;
        pl = ql;
        qh = rh + rl;
        ql = rl - (qh - rh);
    }
    // P_n' = n (x P_n - P_{n-1})/(x^2 - 1)
    return (qh + ql) * (x * x - 1) / (n * (x * qh - ph));
}

// The float-pair pass; w5 is nil without the fifth power.
static int weights(const ssq16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                   id<MTLBuffer> levels, id<MTLBuffer> roots, const double *gl, const double *leg, id<MTLBuffer> w1,
                   id<MTLBuffer> w3, id<MTLBuffer> w5, bool fifth, id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    static const int layout[] = {SSQ16_METAL_WEIGHTS};
    if (patches == 0 && (order == 16 || order == 24)) return 0;
    if (order == 8 || order == 4) return 3;
    const size_t pair = 2 * sizeof(float);
    if (!kernels || patches < 0 || (order != 16 && order != 24) || !commands || !offsets || !levels || !roots ||
        !gl || !leg || !w1 || !w3 || !info || w1 == w3 || (fifth && (!w5 || w5 == w1 || w5 == w3)) ||
        offsets.length < ((size_t)patches + 1) * sizeof(int))
        return 1;
    const int n = order, half = n / 2;
    double shift[12];
    for (int j = 0; j < n; ++j) {
        if (!isfinite(gl[j]) || gl[j] != -gl[n - 1 - j] || (j && gl[j] <= gl[j - 1]) || fabs(gl[j]) >= 1) return 1;
        for (int k = 0; k < n; ++k)
            if (!isfinite(leg[k + n * j])) return 1;
    }
    for (int j = 0; j < half; ++j) {
        shift[j] = node_error(n, gl[j]);
        if (!(fabs(shift[j]) < 1e-14)) return 1;
    }
    // The pair count bounds the remaining arrays. Shared storage lets the
    // host read it; a private buffer is taken on trust.
    if (offsets.storageMode == MTLStorageModeShared) {
        const int *o = offsets.contents;
        if (o[0] != 0) return 1;
        for (int b = 0; b < patches; ++b)
            if (o[b + 1] < o[b]) return 1;
        const size_t pairs = (size_t)o[patches];
        if (levels.length < pairs * 3 * sizeof(int) || info.length < pairs * 3 * sizeof(int) ||
            roots.length < pairs * 3 * 2 * pair || w1.length < pairs * 3 * n * pair ||
            w3.length < pairs * 3 * n * pair || (fifth && w5.length < pairs * 3 * n * pair))
            return 1;
    }
    // For the first half of the nodes, which the kernel mirrors: the nodes,
    // each node less the exact one, the leading coefficient of P_n,
    // 1/P_n'(t_j) = n leg(n,j)/(2n-1), and leg.
    id<MTLBuffer> table = [commands.device newBufferWithLength:(3 * n + 2 * half + 3 + 3 * half + 3 * half * n) *
                                                               sizeof(float)
                                                       options:MTLResourceStorageModeShared];
    if (!table) return 2;
    float *t = table.contents, *e = t + 3 * n, *lead = e + 2 * half, *slope = lead + 3, *l = slope + 3 * half;
    double coefficient = 1;
    for (int k = 1; k <= n; ++k) coefficient *= (double)(2 * k - 1) / k;
    split(coefficient, lead);
    for (int j = 0; j < n; ++j) split(gl[j], t + 3 * j);
    for (int j = 0; j < half; ++j) {
        e[2 * j] = (float)shift[j];
        e[2 * j + 1] = (float)(shift[j] - e[2 * j]);
        split(n * leg[n - 1 + n * j] / (2 * n - 1), slope + 3 * j);
        for (int k = 0; k < n; ++k) split(leg[k + n * j], l + 3 * (j + half * k));
    }
    Ssq16MetalKernels *k = (__bridge Ssq16MetalKernels *)(void *)kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:k->weights[0][fifth][order == 24]];
    id<MTLBuffer> buffers[] = {offsets, levels, roots, table, w1, w3, fifth ? w5 : info, info};
    for (int i = 0; i < (fifth ? 8 : 7); ++i) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    [pass dispatchThreadgroups:MTLSizeMake(patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    [pass endEncoding];
    return 0;
}

int ssq16_metal_weights_r64(const ssq16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                            id<MTLBuffer> levels, id<MTLBuffer> roots, const double *gl, const double *leg,
                            id<MTLBuffer> w1, id<MTLBuffer> w3, id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    return weights(kernels, patches, order, offsets, levels, roots, gl, leg, w1, w3, nil, false, info, commands);
}

int ssq16_metal_weights5_r64(const ssq16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                             id<MTLBuffer> levels, id<MTLBuffer> roots, const double *gl, const double *leg,
                             id<MTLBuffer> w1, id<MTLBuffer> w3, id<MTLBuffer> w5, id<MTLBuffer> info,
                             id<MTLCommandBuffer> commands)
{
    return weights(kernels, patches, order, offsets, levels, roots, gl, leg, w1, w3, w5, true, info, commands);
}

// The FP32 pass; w5 is nil without the fifth power.
static int weights32(const ssq16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                     id<MTLBuffer> levels, id<MTLBuffer> roots, id<MTLBuffer> gl, id<MTLBuffer> leg, id<MTLBuffer> w1,
                     id<MTLBuffer> w3, id<MTLBuffer> w5, bool fifth, id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    static const int layout[] = {SSQ16_METAL_WEIGHTS_R32};
    if (patches == 0 && (order == 16 || order == 24)) return 0;
    if (order == 8 || order == 4) return 3;
    const size_t single = sizeof(float), n = (size_t)order;
    if (!kernels || patches < 0 || (order != 16 && order != 24) || !commands || !offsets || !levels || !roots ||
        !gl || !leg || !w1 || !w3 || !info || w1 == w3 || (fifth && (!w5 || w5 == w1 || w5 == w3)) ||
        offsets.length < ((size_t)patches + 1) * sizeof(int) || gl.length < n * single ||
        leg.length < n * n * single)
        return 1;
    // The pair count bounds the remaining arrays. Shared storage lets the
    // host read it; a private buffer is taken on trust.
    if (offsets.storageMode == MTLStorageModeShared) {
        const int *o = offsets.contents;
        if (o[0] != 0) return 1;
        for (int b = 0; b < patches; ++b)
            if (o[b + 1] < o[b]) return 1;
        const size_t pairs = (size_t)o[patches];
        if (levels.length < pairs * 3 * sizeof(int) || info.length < pairs * 3 * sizeof(int) ||
            roots.length < pairs * 3 * 2 * single || w1.length < pairs * 3 * n * single ||
            w3.length < pairs * 3 * n * single || (fifth && w5.length < pairs * 3 * n * single))
            return 1;
    }
    Ssq16MetalKernels *k = (__bridge Ssq16MetalKernels *)(void *)kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:k->weights[1][fifth][order == 24]];
    id<MTLBuffer> buffers[] = {offsets, levels, roots, gl, leg, w1, w3, fifth ? w5 : info, info};
    for (int i = 0; i < (fifth ? 9 : 8); ++i) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    [pass dispatchThreadgroups:MTLSizeMake(patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    [pass endEncoding];
    return 0;
}

int ssq16_metal_weights_r32(const ssq16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                            id<MTLBuffer> levels, id<MTLBuffer> roots, id<MTLBuffer> gl, id<MTLBuffer> leg,
                            id<MTLBuffer> w1, id<MTLBuffer> w3, id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    return weights32(kernels, patches, order, offsets, levels, roots, gl, leg, w1, w3, nil, false, info, commands);
}

int ssq16_metal_weights5_r32(const ssq16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                             id<MTLBuffer> levels, id<MTLBuffer> roots, id<MTLBuffer> gl, id<MTLBuffer> leg,
                             id<MTLBuffer> w1, id<MTLBuffer> w3, id<MTLBuffer> w5, id<MTLBuffer> info,
                             id<MTLCommandBuffer> commands)
{
    return weights32(kernels, patches, order, offsets, levels, roots, gl, leg, w1, w3, w5, true, info, commands);
}
