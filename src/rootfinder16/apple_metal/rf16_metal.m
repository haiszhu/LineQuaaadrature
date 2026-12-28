// Host side of the float-pair and FP32 Metal roots, after
// src/linux_cuda/roots.cu.
#import "rf16_metal.h"
#include <math.h>

// Threads in a threadgroup (a multiple of 32) and targets per pass over the
// level-4 queue, at most 21,845 so that a queue index fits 16 bits.
#ifndef RF16_METAL_ROOTS
#define RF16_METAL_ROOTS 128, 512
#endif
// The same for the FP32 kernels.
#ifndef RF16_METAL_ROOTS_R32
#define RF16_METAL_ROOTS_R32 128, 512
#endif

extern const char rf16_metal_source[], rf16_metal_source_r32[];

@interface RF16MetalKernels : NSObject {
@public
    id<MTLComputePipelineState> roots16, roots24, roots16_r32, roots24_r32;
}
@end
@implementation RF16MetalKernels
@end

int rf16_metal_create(rf16_metal_kernels **kernels, id<MTLDevice> device)
{
    static const int layouts[2][2] = {{RF16_METAL_ROOTS}, {RF16_METAL_ROOTS_R32}};
    if (!kernels) return 1;
    *kernels = NULL;
    if (!device) return 1;
    RF16MetalKernels *k = [RF16MetalKernels new];
    const char *source[] = {rf16_metal_source, rf16_metal_source_r32};
    id<MTLComputePipelineState> __strong *state[] = {&k->roots16, &k->roots24, &k->roots16_r32, &k->roots24_r32};
    NSString *name[] = {@"roots_ssq16", @"roots_ssq24"};
    // The float-pair library, then the FP32 one, with the same kernel names.
    for (int precision = 0; precision < 2; ++precision) {
        const int *layout = layouts[precision];
        if (layout[0] < 32 || layout[0] % 32 || layout[1] < 1 || layout[1] > 21845) return 2;
        MTLCompileOptions *options = [MTLCompileOptions new];
        // Every operation is rounded as written.
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        options.preprocessorMacros = @{@"THREADS": @(layout[0]), @"BATCH": @(layout[1])};
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source[precision]) options:options error:&error];
        if (!library) {
            NSLog(@"rootfinder16 Metal kernels: %@", error.localizedDescription);
            return 2;
        }
        for (int i = 0; i < 2; ++i) {
            id<MTLComputePipelineState> pipeline =
                [device newComputePipelineStateWithFunction:[library newFunctionWithName:name[i]] error:&error];
            if (!pipeline || (int)pipeline.maxTotalThreadsPerThreadgroup < layout[0]) {
                NSLog(@"rootfinder16 Metal %@: %@", name[i],
                      error ? error.localizedDescription : @"threadgroup too large");
                return 2;
            }
            *state[2 * precision + i] = pipeline;
        }
    }
    *kernels = (rf16_metal_kernels *)(__bridge_retained void *)k;
    return 0;
}

int rf16_metal_destroy(rf16_metal_kernels *kernels)
{
    if (kernels) (void)(__bridge_transfer RF16MetalKernels *)(void *)kernels;
    return 0;
}

int rf16_metal_roots_ssq_r64(const rf16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                             id<MTLBuffer> tx, id<MTLBuffer> tx_low, const double *gl, id<MTLBuffer> sx,
                             id<MTLBuffer> sx_low, id<MTLBuffer> coeff, id<MTLBuffer> coeff_low,
                             id<MTLBuffer> roots, id<MTLBuffer> steps, id<MTLBuffer> levels, id<MTLBuffer> seeds,
                             id<MTLBuffer> marked, id<MTLBuffer> polish_steps, id<MTLCommandBuffer> commands)
{
    static const int layout[] = {RF16_METAL_ROOTS};
    if (patches == 0 && (order == 16 || order == 24)) return 0;
    if (order == 8 || order == 4) return 3;
    if (!kernels || patches < 0 || (order != 16 && order != 24) || !commands || !offsets || !tx || !gl || !sx ||
        !coeff || !roots || !steps || !levels || offsets.length < ((size_t)patches + 1) * sizeof(int) ||
        sx.length < (size_t)patches * 18 * order * sizeof(float) ||
        coeff.length < (size_t)patches * 18 * 16 * sizeof(float))
        return 1;
    // The third floats come together or not at all.
    const bool low = tx_low && sx_low && coeff_low;
    if (!low && (tx_low || sx_low || coeff_low)) return 1;
    if (low && (sx_low.length < (size_t)patches * 9 * order * sizeof(float) ||
                coeff_low.length < (size_t)patches * 18 * sizeof(float)))
        return 1;
    for (int j = 0; j < order; ++j)
        for (int k = 0; k < j; ++k)
            if (!(gl[j] != gl[k])) return 1;
    // The pair count bounds the remaining arrays. Shared storage lets the
    // host read it; a private buffer is taken on trust.
    if (offsets.storageMode == MTLStorageModeShared) {
        const int *o = offsets.contents;
        if (o[0] != 0) return 1;
        for (int p = 0; p < patches; ++p)
            if (o[p + 1] < o[p]) return 1;
        const size_t pairs = (size_t)o[patches];
        if (tx.length < pairs * 6 * sizeof(float) || roots.length < pairs * 12 * sizeof(float) ||
            steps.length < pairs * 3 * sizeof(int) || levels.length < pairs * 3 * sizeof(int) ||
            (low && tx_low.length < pairs * 3 * sizeof(float)) ||
            (seeds && seeds.length < pairs * 12 * sizeof(float)) ||
            (marked && marked.length < pairs * 3 * sizeof(int)) ||
            (polish_steps && polish_steps.length < pairs * 3 * sizeof(int)))
            return 1;
    }
    RF16MetalKernels *k = (__bridge RF16MetalKernels *)(void *)kernels;
    // Route: 2/(rho+1/rho) and 2/(rho-1/rho) as pairs, the optional arrays,
    // then the Gauss nodes and the barycentric weights of
    // linepot_build_ssq_weights_r64 as pairs, and the nodes' third floats.
    struct {
        float major[2], minor[2];
        int optional, padding;
        float gl[24][2], lambda[24][2], gl_low[24];
    } arguments = {0};
    const double rho = exp(20.0 / order), major = 2 / (rho + 1 / rho), minor = 2 / (rho - 1 / rho);
    arguments.major[0] = (float)major;
    arguments.major[1] = (float)(major - arguments.major[0]);
    arguments.minor[0] = (float)minor;
    arguments.minor[1] = (float)(minor - arguments.minor[0]);
    arguments.optional = (seeds ? 1 : 0) | (marked ? 2 : 0) | (polish_steps ? 4 : 0) | (low ? 8 : 0);
    for (int j = 0; j < order; ++j) {
        double lambda = 1;
        for (int k = 0; k < order; ++k)
            if (k != j) lambda *= gl[j] - gl[k];
        lambda = 1 / lambda;
        arguments.gl[j][0] = (float)gl[j];
        arguments.gl[j][1] = (float)(gl[j] - arguments.gl[j][0]);
        arguments.gl_low[j] = (float)(gl[j] - arguments.gl[j][0] - arguments.gl[j][1]);
        arguments.lambda[j][0] = (float)lambda;
        arguments.lambda[j][1] = (float)(lambda - arguments.lambda[j][0]);
    }
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:order == 16 ? k->roots16 : k->roots24];
    id<MTLBuffer> buffers[] = {offsets, tx, sx, coeff, roots, steps, levels,
                               seeds ? seeds : roots, marked ? marked : steps, polish_steps ? polish_steps : steps};
    for (int i = 0; i < 10; ++i) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    [pass setBytes:&arguments length:sizeof arguments atIndex:10];
    // An absent third float is never read.
    id<MTLBuffer> lows[] = {low ? tx_low : tx, low ? sx_low : sx, low ? coeff_low : coeff};
    for (int i = 0; i < 3; ++i) [pass setBuffer:lows[i] offset:0 atIndex:11 + i];
    [pass dispatchThreadgroups:MTLSizeMake(patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    [pass endEncoding];
    return 0;
}

int rf16_metal_roots_ssq_r32(const rf16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                             id<MTLBuffer> tx, id<MTLBuffer> gl, id<MTLBuffer> sx, id<MTLBuffer> coeff,
                             id<MTLBuffer> roots, id<MTLBuffer> steps, id<MTLBuffer> levels, id<MTLBuffer> seeds,
                             id<MTLBuffer> marked, id<MTLBuffer> polish_steps, id<MTLCommandBuffer> commands)
{
    static const int layout[] = {RF16_METAL_ROOTS_R32};
    if (patches == 0 && (order == 16 || order == 24)) return 0;
    if (order == 8 || order == 4) return 3;
    if (!kernels || patches < 0 || (order != 16 && order != 24) || !commands || !offsets || !tx || !gl || !sx ||
        !coeff || !roots || !steps || !levels || offsets.length < ((size_t)patches + 1) * sizeof(int) ||
        gl.length < (size_t)order * sizeof(float) || sx.length < (size_t)patches * 9 * order * sizeof(float) ||
        coeff.length < (size_t)patches * 9 * 16 * sizeof(float))
        return 1;
    // Shared storage lets the host read the nodes and the pair count; a
    // private buffer is taken on trust.
    if (gl.storageMode == MTLStorageModeShared) {
        const float *g = gl.contents;
        for (int j = 0; j < order; ++j)
            for (int k = 0; k < j; ++k)
                if (!(g[j] != g[k])) return 1;
    }
    if (offsets.storageMode == MTLStorageModeShared) {
        const int *o = offsets.contents;
        if (o[0] != 0) return 1;
        for (int p = 0; p < patches; ++p)
            if (o[p + 1] < o[p]) return 1;
        const size_t pairs = (size_t)o[patches];
        if (tx.length < pairs * 3 * sizeof(float) || roots.length < pairs * 6 * sizeof(float) ||
            steps.length < pairs * 3 * sizeof(int) || levels.length < pairs * 3 * sizeof(int) ||
            (seeds && seeds.length < pairs * 6 * sizeof(float)) ||
            (marked && marked.length < pairs * 3 * sizeof(int)) ||
            (polish_steps && polish_steps.length < pairs * 3 * sizeof(int)))
            return 1;
    }
    RF16MetalKernels *k = (__bridge RF16MetalKernels *)(void *)kernels;
    // Route: 2/(rho+1/rho) and 2/(rho-1/rho) in FP32, then the optional arrays.
    struct {
        float major, minor;
        int optional;
    } arguments;
    const float rho = expf(20.0f / (float)order);
    arguments.major = 2.0f / (rho + 1.0f / rho);
    arguments.minor = 2.0f / (rho - 1.0f / rho);
    arguments.optional = (seeds ? 1 : 0) | (marked ? 2 : 0) | (polish_steps ? 4 : 0);
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:order == 16 ? k->roots16_r32 : k->roots24_r32];
    id<MTLBuffer> buffers[] = {offsets, tx, gl, sx, coeff, roots, steps, levels,
                               seeds ? seeds : roots, marked ? marked : steps, polish_steps ? polish_steps : steps};
    for (int i = 0; i < 11; ++i) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    [pass setBytes:&arguments length:sizeof arguments atIndex:11];
    [pass dispatchThreadgroups:MTLSizeMake(patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    [pass endEncoding];
    return 0;
}
